"""
Projection operations.
Note that here we do things with just simple arrays rather than the
container classes to keep things generic. The container classes in
`solutions` have the container specific wrappers.
"""

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from .tod import TODVec
from .wcs import JAXWCS


@jax.jit
def tod2map_pix(
    map_data: Float[Array, "nx ny"],
    tod_data: Float[Array, "*samples"],
    xpix: Float[Array, "*samples"],
    ypix: Float[Array, "*samples"],
) -> Float[Array, "nx ny"]:
    r"""
    Accumulate TOD samples into a map using precomputed pixel coordinates.
    Uses the same bilinear weights as `tod2map`. Nonfinite pointing is
    ignored and contributions outside the map are dropped.

    Parameters
    ----------
    map_data : Float[Array, "nx ny"]
        Initial map.
    tod_data : Float[Array, "*samples"]
        Samples to accumulate.
    xpix : Float[Array, "*samples"]
        Zero-based pixel coordinates along the first map axis.
    ypix : Float[Array, "*samples"]
        Zero-based pixel coordinates along the second map axis.

    Returns
    -------
    map_out : Float[Array, "nx ny"]
        Map with the bilinearly weighted samples added.
    """
    nx, ny = map_data.shape
    x = jnp.ravel(xpix)
    y = jnp.ravel(ypix)
    data = jnp.ravel(tod_data)
    valid = jnp.isfinite(x) & jnp.isfinite(y)
    x = jnp.where(valid, x, -1e6)
    y = jnp.where(valid, y, -1e6)
    data = jnp.where(valid, data, 0.0)

    x0 = jnp.floor(x).astype(jnp.int32)
    y0 = jnp.floor(y).astype(jnp.int32)
    x1 = x0 + 1
    y1 = y0 + 1
    dx = x - x0
    dy = y - y0

    indices_x = jnp.concatenate((x0, x1, x0, x1))
    indices_y = jnp.concatenate((y0, y0, y1, y1))
    values = jnp.concatenate(
        (
            data * (1.0 - dx) * (1.0 - dy),
            data * dx * (1.0 - dy),
            data * (1.0 - dx) * dy,
            data * dx * dy,
        )
    )

    # Flattening indices without this mask would wrap out-of-bounds x
    # coordinates into otherwise valid pixels on another map row.
    inside = (indices_x >= 0) & (indices_x < nx) & (indices_y >= 0) & (indices_y < ny)
    flat_indices = jnp.where(inside, indices_x * ny + indices_y, nx * ny)
    values = values.astype(map_data.dtype)
    out = map_data.ravel().at[flat_indices].add(values, mode="drop")
    return out.reshape(map_data.shape)


@jax.jit
def map2tod_pix(
    map_data: Float[Array, "nx ny"],
    xpix: Float[Array, "*samples"],
    ypix: Float[Array, "*samples"],
) -> Float[Array, "*samples"]:
    r"""
    Project a map into samples using precomputed pixel coordinates.
    The interpolation is $d_i = \sum_{a,b} w_{ab,i}m_{ab,i}$.

    Parameters
    ----------
    map_data : Float[Array, "nx ny"]
        Input map.
    xpix : Float[Array, "*samples"]
        Zero-based pixel coordinates along the first map axis.
    ypix : Float[Array, "*samples"]
        Zero-based pixel coordinates along the second map axis.

    Returns
    -------
    tod : Float[Array, "*samples"]
        Interpolated map values.
    """
    # Sanitize nonfinite coordinates before converting to integer indices.
    valid = jnp.isfinite(xpix) & jnp.isfinite(ypix)
    x = jnp.where(valid, xpix, -1e6)
    y = jnp.where(valid, ypix, -1e6)
    x0 = jnp.floor(x).astype(jnp.int32)
    y0 = jnp.floor(y).astype(jnp.int32)
    x1 = x0 + 1
    y1 = y0 + 1
    dx = x - x0
    dy = y - y0
    w00 = (1.0 - dx) * (1.0 - dy)
    w10 = dx * (1.0 - dy)
    w01 = (1.0 - dx) * dy
    w11 = dx * dy
    nx, ny = map_data.shape
    inside00 = (x0 >= 0) * (x0 < nx) * (y0 >= 0) * (y0 < ny)
    inside10 = (x1 >= 0) * (x1 < nx) * (y0 >= 0) * (y0 < ny)
    inside01 = (x0 >= 0) * (x0 < nx) * (y1 >= 0) * (y1 < ny)
    inside11 = (x1 >= 0) * (x1 < nx) * (y1 >= 0) * (y1 < ny)
    p00 = jnp.where(inside00, map_data.at[x0, y0].get(mode="fill", fill_value=0.0), 0.0)
    p10 = jnp.where(inside10, map_data.at[x1, y0].get(mode="fill", fill_value=0.0), 0.0)
    p01 = jnp.where(inside01, map_data.at[x0, y1].get(mode="fill", fill_value=0.0), 0.0)
    p11 = jnp.where(inside11, map_data.at[x1, y1].get(mode="fill", fill_value=0.0), 0.0)
    tod = w00 * p00 + w10 * p10 + w01 * p01 + w11 * p11
    return jnp.where(valid, tod, 0.0)


@jax.jit
def tod2map(
    map_data: Float[Array, "nx ny"],
    tod_data: Float[Array, "*samples"],
    ra_rad: Float[Array, "*samples"],
    dec_rad: Float[Array, "*samples"],
    wcs: JAXWCS,
) -> Float[Array, "nx ny"]:
    r"""
    Accumulate TOD samples into an existing map using bilinear weights.

    Parameters
    ----------
    map_data : Float[Array, "nx ny"]
        Initial map to which TOD contributions are added.
    tod_data : Float[Array, "*samples"]
        TOD samples to accumulate.
    ra_rad : Float[Array, "*samples"]
        Right ascension in radians.
    dec_rad : Float[Array, "*samples"]
        Declination in radians.
    wcs : JAXWCS
        WCS projector.

    Returns
    -------
    map_out : Float[Array, "nx ny"]
        Updated map.
    """
    xpix, ypix = wcs.world_to_pixel(ra_rad, dec_rad)
    return tod2map_pix(map_data, tod_data, xpix, ypix)


@jax.jit
def map2tod(
    map_data: Float[Array, "nx ny"],
    ra_rad: Float[Array, "*samples"],
    dec_rad: Float[Array, "*samples"],
    wcs: JAXWCS,
) -> Float[Array, "*samples"]:
    r"""
    Project a map into TOD samples using bilinear interpolation.

    Parameters
    ----------
    map_data : Float[Array, "nx ny"]
        Input map.
    ra_rad : Float[Array, "*samples"]
        Right ascension in radians.
    dec_rad : Float[Array, "*samples"]
        Declination in radians.
    wcs : JAXWCS
        WCS projector.

    Returns
    -------
    tod : Float[Array, "*samples"]
        Interpolated map values.
    """
    xpix, ypix = wcs.world_to_pixel(ra_rad, dec_rad)
    return map2tod_pix(map_data, xpix, ypix)


def prepare_pointing(todvec: "TODVec", wcs: JAXWCS) -> "TODVec":
    """
    Precompute pixel coordinates for a TODVec and one WCS.
    The returned TODVec shares data and noise models with the original,
    but contains new TOD objects with pixel coordinates as pytree children.
    Only use the returned TODVec with maps having this same WCS.

    Parameters
    ----------
    todvec : TODVec
        TODs containing sky coordinates.
    wcs : JAXWCS
        WCS used for all subsequent projections.

    Returns
    -------
    result : TODVec
        TODs with precomputed pixel coordinates.
    """
    result = todvec.copy()
    for group in result:
        for tod in group:
            tod.xpix, tod.ypix = wcs.world_to_pixel(tod.x, tod.y)
    return result
