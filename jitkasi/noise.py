"""
Noise models for groups of arrays.
"""

from dataclasses import dataclass
from functools import partial
from typing import Any, Protocol, runtime_checkable

import jax.numpy as jnp
from jax import jit
from jax.scipy.special import erfinv
from jax.tree_util import register_pytree_node_class
from jaxtyping import Array, Bool, Float
from typing_extensions import Self

from . import math as jm

DataArray = Float[Array, "..."]
DataTuple = tuple[DataArray, ...]
WeightsTuple = tuple[Float[Array, "..."], ...]


@runtime_checkable
class NoiseModel(Protocol):
    """
    Protocol defining the interface for a noise model on a group of arrays.
    """

    def apply_noise(self, dat: DataTuple) -> DataTuple:
        """
        Apply the inverse noise covariance to a group of arrays.

        Parameters
        ----------
        dat : tuple[Array, ...]
            The data to filter.

        Returns
        -------
        dat_filt : tuple[Array, ...]
            The filtered data.
        """
        ...

    @classmethod
    def compute(cls, dat: DataTuple, /, *args: Any, **kwargs: Any) -> Self:
        """
        Compute a noise model from a group of arrays.

        Parameters
        ----------
        dat : tuple[Array, ...]
            The data used to estimate the noise model.
        *args
            Additional positional arguments.
        **kwargs
            Additional keyword arguments.

        Returns
        -------
        noise_model : NoiseModel
            The computed noise model.
        """
        ...


@runtime_checkable
class TODNoiseModel(NoiseModel, Protocol):
    r"""
    Optional detector-weight and square-root interface for noise models.
    The square-root operator $L$ satisfies $N^{-1} = L^T L$.

    Attributes
    ----------
    det_weights : tuple[Array, ...]
        (Property) The detector weights for each member of the group.
    has_sqrt : Array
        (Property) Whether the model has a real square root.
    """

    @property
    def det_weights(self) -> WeightsTuple: ...

    def apply_sqrt(self, dat: DataTuple) -> DataTuple:
        r"""
        Apply a square root of the inverse noise covariance.

        Parameters
        ----------
        dat : tuple[Array, ...]
            The data to filter.

        Returns
        -------
        dat_sqrt : tuple[Array, ...]
            The data with $L$ applied.
        """
        ...

    @property
    def has_sqrt(self) -> Bool[Array, ""]: ...


@register_pytree_node_class
@dataclass
class NoiseI:
    """
    Identity noise model for an arbitrary group of arrays.
    This is equivalent to having the noise covariance be the identity.

    Attributes
    ----------
    has_sqrt : Array
        (Property) Always True.
    det_weights : tuple[Array, ...]
        (Property) A single unit weight that can be broadcast to each member.
    """

    def apply_noise(self, dat: DataTuple) -> DataTuple:
        """
        Apply the identity noise model.

        Parameters
        ----------
        dat : tuple[Array, ...]
            The input data.

        Returns
        -------
        dat_filt : tuple[Array, ...]
            The exact same arrays as the input.
        """
        return tuple(dat)

    def apply_sqrt(self, dat: DataTuple) -> DataTuple:
        """
        Apply the identity square-root noise model.

        Parameters
        ----------
        dat : tuple[Array, ...]
            The input data.

        Returns
        -------
        dat_sqrt : tuple[Array, ...]
            The exact same arrays as the input.
        """
        return tuple(dat)

    @property
    def has_sqrt(self) -> Bool[Array, ""]:
        return jnp.array(True)

    @property
    def det_weights(self) -> WeightsTuple:
        return (jnp.ones(1),)

    @classmethod
    def compute(cls, dat: DataTuple, *args: Any, **kwargs: Any) -> Self:
        """
        Initialize an identity noise model.

        Parameters
        ----------
        dat : tuple[Array, ...]
            Unused, just here for API compatibility.
        *args
            Unused additional positional arguments.
        **kwargs
            Unused additional keyword arguments.

        Returns
        -------
        noise_model : NoiseI
            An identity noise model.
        """
        _ = (dat, args, kwargs)
        return cls()

    # Functions for making this a pytree
    # Don't call this on your own
    def tree_flatten(self) -> tuple[tuple[()], None]:
        return (), None

    @classmethod
    def tree_unflatten(cls, aux_data: None, children: tuple[()]) -> Self:
        _ = (aux_data, children)
        return cls()


@register_pytree_node_class
@dataclass
class NoiseWhite:
    """
    Independent white noise weights for each member of a group.
    Data are interpreted as (..., nsamp), with the final axis representing
    samples. Weights have the leading dimensions of each data array.
    This class is a registered pytree so it is JITable with JAX.

    Attributes
    ----------
    weights : tuple[Array, ...]
        The per-member inverse-variance weights.
    has_sqrt : Array
        (Property) True if all weights are non-negative.
    det_weights : tuple[Array, ...]
        (Property) The weights with a trailing singleton dimension.
    """

    weights: WeightsTuple

    @jit
    def apply_noise(self, dat: DataTuple) -> DataTuple:
        """
        Apply the white noise model independently to each member.

        Parameters
        ----------
        dat : tuple[Array, ...]
            The data to filter.

        Returns
        -------
        dat_filt : tuple[Array, ...]
            The data scaled by the corresponding inverse-variance weights.
        """
        if len(dat) != len(self.weights):
            raise ValueError("Data and weights have different group sizes")
        return tuple(d * w[..., None] for d, w in zip(dat, self.weights))

    @jit
    def apply_sqrt(self, dat: DataTuple) -> DataTuple:
        r"""
        Apply the square root of the white noise model.

        Parameters
        ----------
        dat : tuple[Array, ...]
            The data to filter.

        Returns
        -------
        dat_sqrt : tuple[Array, ...]
            The data scaled by the square root of each inverse-variance weight.
        """
        if len(dat) != len(self.weights):
            raise ValueError("Data and weights have different group sizes")
        return tuple(d * jnp.sqrt(w)[..., None] for d, w in zip(dat, self.weights))

    @property
    def has_sqrt(self) -> Bool[Array, ""]:
        if not self.weights:
            return jnp.array(True)
        return jnp.all(jnp.stack(tuple(jnp.all(w >= 0) for w in self.weights)))

    @property
    def det_weights(self) -> WeightsTuple:
        return tuple(w[..., None] for w in self.weights)

    @classmethod
    @partial(jit, static_argnums=(0,))
    def compute(cls, dat: DataTuple) -> Self:
        r"""
        Compute independent white noise weights for each member.
        The variance is estimated from the median absolute difference of
        adjacent samples, using
        $w = [2\operatorname{erf}^{-1}(0.5)/\operatorname{median}(|\Delta d|)]^2$.

        Parameters
        ----------
        dat : tuple[Array, ...]
            Data used to estimate the white noise levels.

        Returns
        -------
        noise_model : NoiseWhite
            The computed white noise model.
        """
        weights = tuple(
            (2 * erfinv(0.5) / jnp.median(jnp.abs(jnp.diff(d, axis=-1)), axis=-1)) ** 2
            for d in dat
        )
        return cls(weights)

    # Functions for making this a pytree
    # Don't call this on your own
    def tree_flatten(self) -> tuple[WeightsTuple, None]:
        return self.weights, None

    @classmethod
    def tree_unflatten(cls, aux_data: None, children: WeightsTuple) -> Self:
        _ = aux_data
        return cls(tuple(children))


@register_pytree_node_class
@dataclass
class NoiseSmoothedSVD:
    r"""
    Independent smoothed SVD noise models for each member of a group.
    Each member must have shape (ndet, nsamp), but different members may
    have different numbers of detectors and samples. SVDs are fitted and
    applied independently, so correlations between members are not modeled.
    The detector rotation and smoothed spectrum define the inverse noise
    covariance in the cosine-transform basis.
    This class is a registered pytree so it is JITable with JAX.

    Attributes
    ----------
    v : tuple[Array, ...]
        Detector-space rotations for each member.
    filt_spectrum : tuple[Array, ...]
        Inverse smoothed spectra for each member.
    has_sqrt : Array
        (Property) True if all inverse spectra are non-negative.
    det_weights : tuple[Array, ...]
        (Property) The approximate detector weights for each member.
    """

    v: tuple[Float[Array, "det det"], ...]
    filt_spectrum: tuple[Float[Array, "det sample"], ...]

    def _check(self, dat: DataTuple) -> None:
        if len(dat) != len(self.v) or len(dat) != len(self.filt_spectrum):
            raise ValueError("Data and noise model have different group sizes")
        for d, v, spectrum in zip(dat, self.v, self.filt_spectrum):
            if d.ndim != 2 or v.shape != (d.shape[0], d.shape[0]):
                raise ValueError("Expected 2D data with fitted detector counts")
            if spectrum.shape[0] != d.shape[0] or spectrum.shape[1] < d.shape[1]:
                raise ValueError("Noise spectrum is incompatible with data shape")

    @jit
    def apply_noise(self, dat: DataTuple) -> DataTuple:
        r"""
        Apply the independently fitted inverse covariance to each member.
        The filtering rotates into the SVD basis, applies the smoothed
        inverse spectrum in cosine space, and rotates back.

        Parameters
        ----------
        dat : tuple[Array, ...]
            Data to filter, one array per member.

        Returns
        -------
        dat_filt : tuple[Array, ...]
            The data with $N^{-1}$ applied.
        """
        self._check(dat)
        out: list[DataArray] = []
        for d, v, spectrum in zip(dat, self.v, self.filt_spectrum):
            dat_rot = jnp.dot(v, d)
            dat_rft = jm.dct_i(dat_rot)
            dat_filt = jm.dct_i(dat_rft * spectrum[:, : dat_rft.shape[1]])
            dat_filt = jnp.dot(v.T, dat_filt)
            dat_filt = dat_filt.at[:, 0].multiply(0.5)
            dat_filt = dat_filt.at[:, -1].multiply(0.5)
            out.append(dat_filt)
        return tuple(out)

    @jit
    def apply_sqrt(self, dat: DataTuple) -> DataTuple:
        r"""
        Apply $L$ separately to each member, with $L^T L = N^{-1}$.
        The result is in the rotated cosine basis, so only sums over it,
        such as $|Ld|^2$, are meaningful.

        Parameters
        ----------
        dat : tuple[Array, ...]
            Data to filter, one array per member.

        Returns
        -------
        dat_sqrt : tuple[Array, ...]
            The data with the square root of the noise model applied.
        """
        self._check(dat)
        out: list[DataArray] = []
        for d, v, spectrum in zip(dat, self.v, self.filt_spectrum):
            n = d.shape[-1]
            w = jnp.full(n, 2.0, dtype=spectrum.dtype)
            w = w.at[0].set(1.0).at[-1].set(1.0)
            scale = jnp.sqrt(w * spectrum[:, :n] / 2)
            out.append(scale * jm.dct_i(jnp.dot(v, d)))
        return tuple(out)

    @property
    def has_sqrt(self) -> Bool[Array, ""]:
        if not self.filt_spectrum:
            return jnp.array(True)
        return jnp.all(
            jnp.stack(tuple(jnp.all(spectrum >= 0) for spectrum in self.filt_spectrum))
        )

    @property
    @jit
    def det_weights(self) -> WeightsTuple:
        return tuple(
            (
                2.0
                * jnp.sum(
                    v**2 * jnp.sum(spectrum, axis=1)[:, None],
                    axis=0,
                )
            )[..., None]
            for v, spectrum in zip(self.v, self.filt_spectrum)
        )

    @classmethod
    @partial(jit, static_argnums=(0,))
    def compute(cls, dat: DataTuple, fwhm: float) -> Self:
        """
        Fit one smoothed SVD model per member of the group.

        Parameters
        ----------
        dat : tuple[Array, ...]
            The data used to estimate the noise model.
            Each array must have shape (ndet, nsamp).
        fwhm : float
            The full width half max of the Gaussian spectral smoothing kernel.

        Returns
        -------
        noise_model : NoiseSmoothedSVD
            The computed noise model.
        """
        vs: list[Float[Array, "det det"]] = []
        spectra: list[Float[Array, "det sample"]] = []
        for d in dat:
            if d.ndim != 2:
                raise ValueError("NoiseSmoothedSVD requires 2D arrays")
            u, *_ = jnp.linalg.svd(d, full_matrices=True)
            v = u.T
            dat_rot = jnp.dot(v, d)
            dat_ft = jm.dct_i(dat_rot)
            dat_ft = dat_ft.at[:].set(jm.gauss_smooth_1d(dat_ft**2, fwhm))
            dat_ft = dat_ft.at[:, 1:].set(1.0 / dat_ft[:, 1:])
            dat_ft = dat_ft.at[:, 0].set(0)
            vs.append(v)
            spectra.append(dat_ft)
        return cls(tuple(vs), tuple(spectra))

    # Functions for making this a pytree
    # Don't call this on your own
    def tree_flatten(
        self,
    ) -> tuple[
        tuple[
            tuple[Float[Array, "det det"], ...], tuple[Float[Array, "det sample"], ...]
        ],
        None,
    ]:
        return (self.v, self.filt_spectrum), None

    @classmethod
    def tree_unflatten(
        cls,
        aux_data: None,
        children: tuple[
            tuple[Float[Array, "det det"], ...], tuple[Float[Array, "det sample"], ...]
        ],
    ) -> Self:
        _ = aux_data
        return cls(tuple(children[0]), tuple(children[1]))
