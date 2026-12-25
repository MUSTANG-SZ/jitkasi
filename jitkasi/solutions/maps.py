"""
Class for solving for a map.
Only supports T for now.
"""

from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import jax.numpy as jnp
import mpi4jax
import numpy as np
from astropy.wcs import WCS
from jax import jit
from jax.tree_util import register_pytree_node_class
from jaxtyping import Array, Bool, Float
from mpi4py import MPI
from typing_extensions import Self

from ..noise import TODNoiseModel
from ..proj import map2tod, map2tod_pix, tod2map, tod2map_pix
from ..tod import TODVec
from ..wcs import JAXWCS
from .core import Solution

MapArray = Float[Array, "nx ny"]
MapMask = Bool[Array, "nx ny"]
TODArray = Float[Array, "det sample"]
MapData = tuple[MapArray, ...]


@jit
def _map_to_tod(
    data: MapArray,
    x: TODArray,
    y: TODArray,
    wcs: JAXWCS,
) -> TODArray:
    return map2tod(data, x, y, wcs)


@jit
def _tod_to_map(
    data_out: MapArray,
    data: TODArray,
    x: TODArray,
    y: TODArray,
    wcs: JAXWCS,
) -> MapArray:
    return tod2map(data_out, data, x, y, wcs)


@register_pytree_node_class
@dataclass
class WCSMap(Solution):
    """
    Map solution using a WCS pixelization.
    Noise models and filtered data belong to the containing Group.
    See `Solution` for inherited attributes.

    Attributes
    ----------
    wcs : JAXWCS
        JAX-compatible map pixelization.
    ivar : Array
        Inverse-variance map, initially ones.
    hits : Array
        Coverage map, initially zeros.
    mask : Array
        Boolean mask of pixels included in the solve, initially True everywhere.
    xy : tuple[Array, Array]
        (Cached Property) Right ascension and declination at every map pixel,
        in radians, with the same shape as `data`.
    x : Array
        (Property) Right ascension at every map pixel in radians.
    y : Array
        (Property) Declination at every map pixel in radians.
    """

    wcs: JAXWCS
    ivar: MapArray = field(default_factory=lambda: jnp.ones(1))
    hits: MapArray = field(default_factory=lambda: jnp.zeros(1))
    mask: MapMask = field(default_factory=lambda: jnp.ones(1, dtype=bool))

    def __post_init__(self) -> None:
        if self.ivar.shape != self.data.shape:
            self.ivar = jnp.ones_like(self.data)
        if self.hits.shape != self.data.shape:
            self.hits = jnp.zeros_like(self.data)
        if self.mask.shape != self.data.shape:
            self.mask = jnp.ones_like(self.data, dtype=bool)

    def _combine_mask(self, other: Any) -> MapMask:
        if isinstance(other, WCSMap):
            return self.mask * other.mask
        return self.mask

    def __add__(self, other: Any) -> Self:
        result = super().__add__(other)
        result.mask = self._combine_mask(other)
        result.data = jnp.where(result.mask, result.data, 0.0)
        return result

    def __sub__(self, other: Any) -> Self:
        result = super().__sub__(other)
        result.mask = self._combine_mask(other)
        result.data = jnp.where(result.mask, result.data, 0.0)
        return result

    def __mul__(self, other: Any) -> Self:
        result = super().__mul__(other)
        result.mask = self._combine_mask(other)
        result.data = jnp.where(result.mask, result.data, 0.0)
        return result

    @cached_property
    def xy(self) -> tuple[MapArray, MapArray]:
        xx, yy = jnp.meshgrid(
            jnp.arange(self.data.shape[0], dtype=jnp.float32),
            jnp.arange(self.data.shape[1], dtype=jnp.float32),
            indexing="ij",
        )
        return self.wcs.pixel_to_world(xx, yy)

    @property
    def x(self) -> MapArray:
        return self.xy[0]

    @property
    def y(self) -> MapArray:
        return self.xy[1]

    def to_tods(self, todvec: TODVec) -> TODVec:
        """
        Project the map into all TOD groups without modifying the input.

        Parameters
        ----------
        todvec : TODVec
            TODs containing pointing information.

        Returns
        -------
        todvec_out : TODVec
            TODs with the map projected into their data.
        """
        result = todvec.copy()
        map_data = jnp.where(self.mask, self.data, 0.0)
        for group in result:
            for tod in group:
                if tod.xpix is not None and tod.ypix is not None:
                    tod.data = map2tod_pix(map_data, tod.xpix, tod.ypix)
                else:
                    tod.data = _map_to_tod(map_data, tod.x, tod.y, self.wcs)
            group.invalidate_cache()
        return result

    def from_tods(self, todvec: TODVec, use_filt: bool = True) -> Self:
        r"""
        Backproject all TOD groups into a map using bilinear weights.
        If `use_filt` is True use the cached $N^{-1}d$ from each group.

        Parameters
        ----------
        todvec : TODVec
            TODs to project from.
        use_filt : bool, default: True
            If True use the noise-filtered data.

        Returns
        -------
        wcsmap_out : WCSMap
            A copy of this map with the projected TODs in its data.
        """
        data_out = jnp.zeros_like(self.data)
        for group in todvec:
            arrays = group.data_filt if use_filt else group.data
            for tod, data in zip(group, arrays):
                if tod.xpix is not None and tod.ypix is not None:
                    data_out = tod2map_pix(data_out, data, tod.xpix, tod.ypix)
                else:
                    data_out = _tod_to_map(data_out, data, tod.x, tod.y, self.wcs)
        result = self.copy()
        result.data = jnp.where(self.mask, data_out, 0.0)
        return result

    def make_hits(self, todvec: TODVec, make_ivar: bool = True) -> Self:
        r"""
        Accumulate coverage or approximate inverse-variance weights.
        The inverse-variance approximation uses each group's `det_weights`.
        For correlated noise it is not the full diagonal of $P^T N^{-1}P$.

        Parameters
        ----------
        todvec : TODVec
            TODs containing the pointing information.
        make_ivar : bool, default: True
            If True accumulate detector weights into `ivar`.
            Otherwise accumulate unit weights into `hits`.

        Returns
        -------
        wcsmap_out : WCSMap
            A copy of this map with the accumulated coverage in
            `ivar` or `hits`.
        """
        out = jnp.zeros_like(self.data)
        for group in todvec:
            if make_ivar:
                noise = group.noise
                if not isinstance(noise, TODNoiseModel):
                    raise TypeError("The noise model does not provide detector weights")
                weights = noise.det_weights
                if len(weights) == 1 and len(group) > 1:
                    weights = weights * len(group)
                if len(weights) != len(group):
                    raise ValueError("Noise weights do not match the group")
            else:
                weights = (1,) * len(group)
            for tod, weight in zip(group, weights):
                dat = jnp.ones_like(tod.data) * weight
                if tod.xpix is not None and tod.ypix is not None:
                    out = tod2map_pix(out, dat, tod.xpix, tod.ypix)
                else:
                    out = _tod_to_map(out, dat, tod.x, tod.y, self.wcs)
        result = self.copy()
        if make_ivar:
            result.ivar = out
        else:
            result.hits = out
        return result

    def make_ivar(self, todvec: TODVec) -> Self:
        """
        Accumulate the approximate inverse-variance map.

        Parameters
        ----------
        todvec : TODVec
            TODs containing the pointing and noise information.

        Returns
        -------
        wcsmap_out : WCSMap
            A copy of this map with the accumulated weights in `ivar`.
        """
        return self.make_hits(todvec, make_ivar=True)

    @jit
    def reduce(self) -> Self:
        """
        MPI sum the map, inverse variance, and hits without mutation.

        Returns
        -------
        wcsmap_out : WCSMap
            A copy of this map with globally summed data, `ivar`, and `hits`.
        """
        result = self.copy()
        result.data = mpi4jax.allreduce(self.data, op=MPI.SUM, comm=self.comm)
        result.ivar = mpi4jax.allreduce(self.ivar, op=MPI.SUM, comm=self.comm)
        result.hits = mpi4jax.allreduce(self.hits, op=MPI.SUM, comm=self.comm)
        return result

    @classmethod
    def empty(
        cls,
        *,
        name: str,
        comm: MPI.Intracomm,
        wcs: WCS,
        lims: tuple[float, float, float, float],
        pad: int = 0,
        square: bool = False,
        **kwargs: Any,
    ) -> Self:
        """
        Construct an empty map covering sky-coordinate limits in radians.

        Parameters
        ----------
        name : str
            Name of the map.
        comm : MPI.Intracomm
            MPI communicator associated with the map.
        wcs : WCS
            Astropy WCS describing the map pixelization.
        lims : tuple[float, float, float, float]
            Sky bounds in radians, ordered as
            (RA low, RA high, Dec low, Dec high).
        pad : int, default: 0
            Number of extra pixels to add to each map dimension.
        square : bool, default: False
            If True make both map dimensions equal.
        **kwargs
            Unused additional arguments for API compatibility.

        Returns
        -------
        wcsmap : WCSMap
            An empty map using a JAX-compatible WCS projector.
        """
        _ = kwargs
        corners = np.array(
            [
                [lims[0], lims[2]],
                [lims[0], lims[3]],
                [lims[1], lims[2]],
                [lims[1], lims[3]],
            ]
        ) * (180.0 / np.pi)
        pix_corners = np.asarray(wcs.wcs_world2pix(corners, 0))
        if not np.all(np.isfinite(pix_corners)):
            raise ValueError("Map corners project to invalid pixel coordinates")
        lower = np.floor(pix_corners.min(axis=0)).astype(int)
        upper = np.ceil(pix_corners.max(axis=0)).astype(int)
        nx, ny = (upper - lower + 1 + 2 * pad).tolist()
        if nx <= 0 or ny <= 0:
            raise ValueError(f"Invalid map dimensions: {(nx, ny)}")
        if square:
            nx = ny = max(nx, ny)
        data = jnp.zeros((nx, ny))
        return cls(name, data, comm, JAXWCS.from_astropy(wcs))

    # Functions for making this a pytree
    # Don't call this on your own
    def tree_flatten(
        self,
    ) -> tuple[
        tuple[MapArray, MapArray, MapArray, JAXWCS, MapMask], tuple[str, MPI.Intracomm]
    ]:
        return (self.data, self.ivar, self.hits, self.wcs, self.mask), (
            self.name,
            self.comm,
        )

    @classmethod
    def tree_unflatten(
        cls,
        aux_data: tuple[str, MPI.Intracomm],
        children: tuple[MapArray, MapArray, MapArray, JAXWCS, MapMask],
    ) -> Self:
        name, comm = aux_data
        data, ivar, hits, wcs, mask = children
        return cls(name, data, comm, wcs, ivar, hits, mask)


@register_pytree_node_class
@dataclass
class NoiseWhite:
    r"""
    Independent pixel weights for each member of a solution group.
    Unlike detector white noise, weights have the same shape as each map.
    The inverse noise covariance is diagonal, $N^{-1}=\mathrm{diag}(w)$.
    This class is a registered pytree so it is JITable with JAX.

    Attributes
    ----------
    weights : tuple[Array, ...]
        The per-pixel inverse-variance weights for each member.
    has_sqrt : Array
        (Property) True if all weights are non-negative.
    det_weights : tuple[Array, ...]
        (Property) The per-pixel weights for each member.
    """

    weights: MapData

    def apply_noise(self, dat: MapData) -> MapData:
        r"""
        Apply the white noise model to each map.

        Parameters
        ----------
        dat : tuple[Array, ...]
            The maps to filter.

        Returns
        -------
        dat_filt : tuple[Array, ...]
            The maps with $N^{-1}$ applied.
        """
        if len(dat) != len(self.weights):
            raise ValueError("Noise weights do not match group size")
        return tuple(d * w for d, w in zip(dat, self.weights))

    def apply_sqrt(self, dat: MapData) -> MapData:
        r"""
        Apply the square root of the white noise model to each map.

        Parameters
        ----------
        dat : tuple[Array, ...]
            The maps to filter.

        Returns
        -------
        dat_sqrt : tuple[Array, ...]
            The maps with $L$ applied, where $N^{-1}=L^T L$.
        """
        if len(dat) != len(self.weights):
            raise ValueError("Noise weights do not match group size")
        return tuple(d * jnp.sqrt(w) for d, w in zip(dat, self.weights))

    @property
    def has_sqrt(self) -> Bool[Array, ""]:
        if not self.weights:
            return jnp.array(True)
        return jnp.all(jnp.stack([jnp.all(w >= 0) for w in self.weights]))

    @property
    def det_weights(self) -> MapData:
        return self.weights

    @classmethod
    def compute(cls, dat: MapData, ivar: MapData) -> Self:
        """
        Use a supplied inverse-variance array for each group member.

        Parameters
        ----------
        dat : tuple[Array, ...]
            The map data, used to check the shapes of the weights.
        ivar : tuple[Array, ...]
            The inverse-variance map for each member.

        Returns
        -------
        noise_model : NoiseWhite
            The computed white noise model.
        """
        if len(dat) != len(ivar):
            raise ValueError("Expected one ivar array per group member")
        if any(d.shape != w.shape for d, w in zip(dat, ivar)):
            raise ValueError("Each ivar must have the shape of its data")
        return cls(tuple(ivar))

    # Functions for making this a pytree
    # Don't call this on your own
    def tree_flatten(self) -> tuple[MapData, None]:
        return self.weights, None

    @classmethod
    def tree_unflatten(cls, aux_data: None, children: MapData) -> Self:
        _ = aux_data
        return cls(tuple(children))
