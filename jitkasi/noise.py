import warnings
from dataclasses import dataclass
from functools import partial
from typing import Callable

import jax.numpy as jnp
import numpy as np
from jax import Array, ShapeDtypeStruct, jit, pure_callback
from jax.scipy.special import erfinv
from jax.tree_util import register_pytree_node_class
from numpy.typing import NDArray
from typing_extensions import Protocol, Self, runtime_checkable

from . import math as jm


@runtime_checkable
class NoiseModel(Protocol):
    def apply_noise(self, dat: Array) -> Array: ...

    @classmethod
    def compute(cls, dat: Array, /) -> Self: ...


@runtime_checkable
class TODNoiseModel(NoiseModel, Protocol):
    """
    A noise model for TODs.
    On top of `NoiseModel` this has detector weights and a square root of the noise model:
    `apply_sqrt` applies an $L$ with `apply_noise` equal to $L^T L$,
    and `has_sqrt` says whether this instance has a real square root.

    The square root lets a chi-squared be computed as $|Ld - Lm|^2$ with $Ld$ computed once,
    which only applies $L$ to the model instead of the full noise model to the residual.
    """

    @property
    def det_weights(self) -> Array: ...

    def apply_sqrt(self, dat: Array) -> Array: ...

    @property
    def has_sqrt(self) -> Array: ...


@register_pytree_node_class
@dataclass
class NoiseI:
    """
    A dummy noise class that does nothing.
    This is the equivalent of having the noise covariance be the identity.
    """

    def apply_noise(self, dat: Array) -> Array:
        """
        Just returns `dat` back to you.

        Parameters
        ----------
        dat : Array
            The input data.

        Returns
        -------
        dat : Array
            The exact same thing as the input `dat`.
            This is not a copy.
        """
        return dat

    def apply_sqrt(self, dat: Array) -> Array:
        """
        Apply a square root of the noise model, see `TODNoiseModel`.
        For the identity this is the identity.

        Parameters
        ----------
        dat : Array
            The input data.

        Returns
        -------
        dat : Array
            The exact same thing as the input `dat`.
            This is not a copy.
        """
        return dat

    @property
    def has_sqrt(self) -> Array:
        """
        Whether this noise model has a real square root, see `TODNoiseModel`.

        Returns
        -------
        has_sqrt : Array
            Always True, as a 0-d boolean array.
        """
        return jnp.array(True)

    @property
    def det_weights(self) -> Array:
        """
        Computes the det weights.
        This is just all 1s.

        Returns
        -------
        det_weights : Array
            The detector weights.
        """
        return jnp.ones(1)

    @classmethod
    def compute(cls, dat: Array) -> Self:
        """
        Initialize an instance of this class.

        Parameters
        ----------
        dat : Array
            Unused, just here for API compatibility.
        """
        _ = dat
        return cls()

    # Functions for making this a pytree
    # Don't call this on your own
    def tree_flatten(self) -> tuple[tuple, tuple]:
        children = tuple()
        aux_data = tuple()

        return (children, aux_data)

    @classmethod
    def tree_unflatten(cls, aux_data, children) -> Self:
        _ = aux_data
        _ = children
        return cls()


@register_pytree_node_class
@dataclass
class NoiseWhite:
    """
    A simple noise model with only white noise.
    This is equivalent to a diagonal $N^{-1}$.
    This class is a registered pytree so it is JITable with JAX.

    Attributes
    ----------
    weights: Array
        The per-detector weights conputed from the white noise.
        This is a child of the pytree.
    """

    weights: Array

    @jit
    def apply_noise(self, dat: Array) -> Array:
        """
        Apply the noise model.
        In this case this is just rescaling each detector by its weight.

        Parameters
        ----------
        dat : Array
            The data to apply the noise model to.
            Should be 2d with `dat.shape[0] == len(self.weights)`.

        Returns
        -------
        dat_filt : Array
            The data with the noise model applied.
        """
        return dat * self.weights[..., None]

    @jit
    def apply_sqrt(self, dat: Array) -> Array:
        """
        Apply a square root of the noise model, see `TODNoiseModel`.
        This rescales each detector by the square root of its weight.

        Parameters
        ----------
        dat : Array
            The data to apply the square root to.
            Should be 2d with `dat.shape[0] == len(self.weights)`.

        Returns
        -------
        dat_sqrt : Array
            The data with the square root of the noise model applied.
        """
        return dat * jnp.sqrt(self.weights)[..., None]

    @property
    def has_sqrt(self) -> Array:
        """
        Whether this noise model has a real square root, see `TODNoiseModel`.
        This works inside `jit`, use `bool` on it outside of `jit` to get a python bool.

        Returns
        -------
        has_sqrt : Array
            True if all of the weights are non-negative, as a 0-d boolean array.
        """
        return jnp.all(self.weights >= 0)

    @property
    def det_weights(self) -> Array:
        """
        Computes the det weights.
        This is just self.weights.

        Returns
        -------
        det_weights : Array
            The detector weights.
        """
        return self.weights[..., None]

    @classmethod
    @partial(jit, static_argnums=(0,))
    def compute(cls, dat: Array) -> Self:
        """
        Compute this noise model based on some input data.
        Here we just estimate the variance of each detector in dat.

        Parameters
        ----------
        dat : Array
            The data to estimate the white noise levels from.
            Should be a 2d array.

        Returns
        -------
        noise_model : NoiseWhite
            An instance of NoiseWhite with the computed noise model.
        """
        weights = (
            2 * erfinv(0.5) / jnp.median(jnp.abs(jnp.diff(dat, axis=1)), axis=1)
        ) ** 2
        return cls(weights)

    # Functions for making this a pytree
    # Don't call this on your own
    def tree_flatten(self) -> tuple[tuple, None]:
        children = (self.weights,)
        aux_data = None

        return (children, aux_data)

    @classmethod
    def tree_unflatten(cls, aux_data, children) -> Self:
        del aux_data
        return cls(*children)


@register_pytree_node_class
@dataclass
class NoiseSmoothedSVD:
    """
    The standard "Jon style" noise model.
    Here we use the SVD to compute the noise spectrum.
    This is assuming that we are operating on noise dominated data.
    This class is a registered pytree so it is JITable with JAX.

    While this model is applied in fourier space it appears to be mathematically
    the same as if we computed $N^{-1}$ directly from the SVD and then dotted that
    into the data being filtered. Math showing this (if actually true) will exist
    in the docs one day...

    Attributes
    ----------
    v : Array
        The right singular vectors to of the modeled noise.
        This is used to rotate any input data into the space of the noise.
        This is a child of the pytree.
    filt_spectrum : Array
        The inverse of the smoothed sepctrum of the noise model.
        This is used as a filter to remove the modeled noise in fourier space.
    """

    v: Array
    filt_spectrum: Array

    @jit
    def apply_noise(self, dat: Array) -> Array:
        """
        Apply the noise model.
        The procedure here is to rotate the data into the space of the noise,
        then filter out the noise in fourier space, and then rotate back.

        Parameters
        ----------
        dat : Array
            The data to apply the noise model to.
            Should be 2d with `dat.shape[0] == len(self.weights)`.

        Returns
        -------
        dat_filt : Array
            The data with the noise model applied.
        """
        dat_rot = jnp.dot(self.v, dat)
        dat_rft = jm.dct_i(dat_rot)
        dat_filt = jm.dct_i(
            dat_rft.at[:].multiply(self.filt_spectrum[:, : dat_rft.shape[1]]), False
        )
        dat_filt = dat_filt.at[:].set(jnp.dot(self.v.T, dat_filt))
        dat_filt = dat_filt.at[:, 0].multiply(0.50)
        dat_filt = dat_filt.at[:, -1].multiply(0.50)
        return dat_filt

    @jit
    def apply_sqrt(self, dat: Array) -> Array:
        r"""
        Apply a square root of the noise model, see `TODNoiseModel`.

        Along time `apply_noise` is $\frac{1}{2} W V^T A W F A W V$,
        where `dct_i` is $A W$ with $A$ the symmetric cosine matrix,
        $W = \mathrm{diag}(1, 2, ..., 2, 1)$, and the final endpoint halving is $W/2$.
        So it is $L^T L$ with $L x = \sqrt{W F / 2}\, \mathrm{dct\_i}(V x)$,
        the first half of `apply_noise`.
        The noise model, with all of its detector and time correlations, is unchanged.

        Parameters
        ----------
        dat : Array
            The data to apply the square root to.
            Should be 2d with `dat.shape[0] == self.v.shape[1]`.

        Returns
        -------
        dat_sqrt : Array
            The data with the square root of the noise model applied.
            This is in the rotated and cosine transformed basis of the noise,
            so only sums over it (like $|L d|^2$) are meaningful.
        """
        n = dat.shape[-1]
        dtype = self.filt_spectrum.dtype
        w = jnp.full(n, 2.0, dtype=dtype).at[0].set(1.0).at[-1].set(1.0)
        scale = jnp.sqrt(w * self.filt_spectrum[:, :n] / 2)
        return scale * jm.dct_i(jnp.dot(self.v, dat))

    @property
    def has_sqrt(self) -> Array:
        """
        Whether this noise model has a real square root, see `TODNoiseModel`.
        The smoothing can make the filter slightly negative through rounding,
        and then the filter has no real square root.
        This works inside `jit`, use `bool` on it outside of `jit` to get a python bool.

        Returns
        -------
        has_sqrt : Array
            True if all of `filt_spectrum` is non-negative, as a 0-d boolean array.
        """
        return jnp.all(self.filt_spectrum >= 0)

    @property
    @jit
    def det_weights(self) -> Array:
        """
        Computes the det weights.
        This is just self.weights.

        Returns
        -------
        det_weights : Array
            The detector weights.
        """
        mode_wt = jnp.sum(self.filt_spectrum, axis=1)
        tmp = jnp.dot(self.v.T, jnp.dot(jnp.diag(mode_wt), self.v))
        dw = jnp.diag(tmp).copy() * 2.0
        return dw[..., None]

    @classmethod
    @partial(jit, static_argnums=(0,))
    def compute(cls, dat: Array, fwhm: float) -> Self:
        """
        Compute this noise model based on some input data.
        To do this we compute the SVD of the data, rotate into its sigular space,
        and then compute the spectrum of each rotated detector.
        These spectra are then smoothed and a filter a made by squaring and
        inverting the smoothed filter.

        Parameters
        ----------
        dat : Array
            The data to estimate the white noise levels from.
            Should be a 2d array.

        Returns
        -------
        noise_model : NoiseSmoothedSVD
            An instance of NoiseSmoothedSVD with the computed noise model.
        """
        u, *_ = jnp.linalg.svd(dat, True)
        v = u.T
        dat_rot = jnp.dot(v, dat)
        dat_ft = jm.dct_i(dat_rot)
        dat_ft = dat_ft.at[:].set(jm.gauss_smooth_1d(dat_ft**2, fwhm))
        dat_ft = dat_ft.at[:, 1:].set(1.0 / dat_ft[:, 1:])
        dat_ft = dat_ft.at[:, 0].set(0)
        return cls(v, dat_ft)

    # Functions for making this a pytree
    # Don't call this on your own
    def tree_flatten(self) -> tuple[tuple, None]:
        children = (self.v, self.filt_spectrum)
        aux_data = None

        return (children, aux_data)

    @classmethod
    def tree_unflatten(cls, aux_data, children) -> Self:
        del aux_data
        return cls(*children)


@register_pytree_node_class
@dataclass
class NoiseWrapper:
    """
    Wrapper to use external noise models in `jitkasi`.

    Be warned that while this is provided we cannot gaurentee that the external class
    will play nicely with the rest of the library.
    In particular while the wrapper for `apply_noise` is set up to be called from a jitted function,
    `compute` is not since it includes some non-pure actions.

    Attributes
    ----------
    ext_inst : Callable
        The instance of the external noise model class we are wrapping.
    apply_func : str
        The name of the function in `ext_inst` that applies noise.
        We expect this to take a single 2d array as an argument.
    jitted : bool
        Whether or not the external noise class JITs its functions.
        If this is False you should be very caruful about how you use this class.
    shape_dtypes : ShapeDtypeStruct
        The shape and dtype of the array that the `apply_func` expects.
        This is really only used so what we can call `apply_func` when we aren't jitted.
    """

    ext_inst: Callable
    apply_func: str
    jitted: bool
    shape_dtypes: ShapeDtypeStruct

    def __post_init__(self):
        if not self.jitted:
            warnings.warn(
                "Initialized a non-JIT noise class! This is not supported in all usecases, proceed with caution."
            )

    def apply_noise(self, dat: Array) -> Array:
        """
        Apply the external noise model.
        This should be safe to call from jitted functions.

        Parameters
        ----------
        dat : Array
            The data to apply the noise model to.
            Should have shape and dtype that matches the `shape_dtypes` attribute.

        Returns
        -------
        dat_filt : Array
            The data with the noise model applied.
        """
        if self.jitted:
            return getattr(self.ext_inst, self.apply_func)(dat)
        return pure_callback(
            getattr(self.ext_inst, self.apply_func), self.shape_dtypes, dat
        )

    @classmethod
    def compute(
        cls,
        dat: Array,
        ext_class: Callable,
        compute_func: str,
        apply_func: str,
        jitted: bool,
        *args,
        **kwargs,
    ) -> Self:
        """
        Make an instance of the external noise class and make an instance of this class to wrap it.

        Parameters
        ----------
        dat : Array
            The data to compute the noise model with.
        ext_class : Callable
            The external noise model class.
            Must have a class method (`__call__` is acceptable) that will create an instance
            and compute the noise model.
        compute_func : str
            The function that computes an instance of the external noise model.
            Should take `dat` as its first argument.
        apply_func : str
            The function that applies the noise model to some data.
        jitted : str
            Whether or not the external noise class JITs its own functions.
        *args
            Additional arguments to pass to `compute_func`.
        **kwargs
            Additional keyword arguments to pass to `compute_func`.

        Returns
        -------
        noise_model : NoiseWrapper
            An instance of `NoiseWrapper` that wraps an instance of `ext_class`.
        """
        shape_dtypes = ShapeDtypeStruct(dat.shape, dat.dtype)
        data: Array | NDArray = dat
        if not jitted:
            data = np.array(dat)
        inst = getattr(ext_class, compute_func)(data, *args, **kwargs)
        return cls(inst, apply_func, jitted, shape_dtypes)

    # Functions for making this a pytree
    # Don't call this on your own
    def tree_flatten(self) -> tuple[None, tuple]:
        children = None
        aux_data = (self.ext_inst, self.apply_func, self.jitted, self.shape_dtypes)

        return (children, aux_data)

    @classmethod
    def tree_unflatten(cls, aux_data, children) -> Self:
        del children
        return cls(*aux_data)
