"""
Generically useful JITted math functions.
"""

from functools import partial

import jax.numpy as jnp
from jax import jit
from jaxtyping import Array, Float


@partial(jit, static_argnames=("inv", "axis"))
def dct_i(
    dat: Float[Array, "*batch n"],
    inv: bool = False,
    axis: int = -1,
) -> Float[Array, "*batch n"]:
    r"""
    Compute the 1d discrete cosine transform (DCT) of the first kind.
    Note that since this uses `rfft` to compute the DCT this suffers from
    slightly lower accuracy than a proper DCT such as the `fftw` or `scipy` ones.
    Passing white noise back and forth through this function results in errors
    at the $1e-7$ level.

    The unnormalized transform is

    $$
    X_k = x_0 + (-1)^k x_{n-1}
        + 2\sum_{j=1}^{n-2} x_j \cos\left(\frac{\pi j k}{n-1}\right).
    $$

    Parameters
    ----------
    dat : Array
        The data to DCT.
        If this is multidimensional the DCT is computed along only `axis`.
    inv : bool, default: False
        If True apply the $\frac{1}{2(n-1)}$ normalization that turns this into
        the inverse DCT.
    axis : int, default: -1
        The axis to compute the DCT along.

    Returns
    -------
    dat_dct : Array
        The DCT of the first kind of `dat`.
        Has the same shape and dtype as `dat`.
    """
    n = dat.shape[axis]
    extended = jnp.concatenate(
        (dat, jnp.flip(jnp.take(dat, jnp.arange(1, n - 1), axis=axis), axis=axis)),
        axis=axis,
    )
    result = jnp.fft.rfft(extended, axis=axis).real
    if inv:
        result = result / (2 * (n - 1))
    return result


@jit
def gauss_smooth_1d(
    dat: Float[Array, "*batch n"],
    fwhm: float,
) -> Float[Array, "*batch n"]:
    r"""
    Smooth an array along its last axis with a gaussian.
    If you want to smooth along another axis consider using `roll` or `moveaxis`.
    The smoothing kernel is proportional to

    $$
    g(x) = \exp\left(-4\ln(2)\frac{x^2}{\mathrm{FWHM}^2}\right).
    $$

    Parameters
    ----------
    dat : Array
        The data to smooth.
    fwhm : float
        The full width half max of the gaussian used to smooth.

    Returns
    -------
    dat_smooth : Array
        The smoothed data.
        Has the same shape and dtype as `dat`.
    """
    n = dat.shape[-1]
    x = jnp.arange(n)
    smooth_kern = jnp.exp(-0.5 * (x * jnp.sqrt(8 * jnp.log(2)) / fwhm) ** 2)
    tot = smooth_kern[0] + smooth_kern[-1] + 2 * jnp.sum(smooth_kern[1:-1])
    smooth_kern = smooth_kern / tot
    return dct_i(dct_i(dat) * dct_i(smooth_kern), inv=True)
