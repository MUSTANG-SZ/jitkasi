"""
Solution for piecewise-constant offsets following marked TOD jumps.
"""

from dataclasses import dataclass
from typing import Self, TypeAlias

import jax.numpy as jnp
import numpy as np
from jax.tree_util import register_pytree_node_class
from jaxtyping import Array, Float, Int
from mpi4py import MPI

from ..tod import TODVec
from .core import Solution

JumpInputIndices: TypeAlias = tuple[
    tuple[Int[Array, "njump_tod"] | Int[np.ndarray, "njump_tod"], ...], ...
]
JumpIndices: TypeAlias = tuple[tuple[Int[Array, "njump_tod"], ...], ...]
JumpShapes: TypeAlias = tuple[tuple[tuple[int, ...], ...], ...]
JumpOffsets: TypeAlias = tuple[tuple[int, ...], ...]


@register_pytree_node_class
@dataclass
class Jumps(Solution):
    r"""
    Piecewise-constant additive offsets beginning at marked sample indices.
    Each jump parameter is the offset **change** at its marked time, so
    successive jumps add. For detector $d$ and sample $t$,
    $(P_j a)_{d,t}=\sum_{k:t_k\le t}a_{d,k}.$
    Jump times are sorted within each detector. The group and TOD ordering
    must match the TODVec used to initialize the solution.

    Attributes
    ----------
    name : str
        Name of this solution.
    data : Float[Array, "njump"]
        Jump amplitudes, flattened in group, TOD, detector, time order.
    comm : MPI.Intracomm
        MPI communicator.
    indices : JumpIndices
        Flattened jump-start indices nested by group and TOD.
    shapes : JumpShapes
        TOD shapes, stored as static pytree data.
    offsets : JumpOffsets
        Starting position of each TOD's parameters in `data`.
    """

    indices: JumpIndices
    shapes: JumpShapes
    offsets: JumpOffsets

    @classmethod
    def from_indices(
        cls,
        name: str,
        todvec: TODVec,
        indices: JumpInputIndices,
        comm: MPI.Intracomm | None = None,
    ) -> Self:
        """
        Construct a zero-valued jump solution from flattened jump indices.

        Parameters
        ----------
        name : str
            Solution name.
        todvec : TODVec
            TODs defining shapes and ordering.
        indices : JumpInputIndices
            Flat indices into each (ndet, nsamp) TOD, nested by group.
        comm : MPI.Intracomm or None, default: None
            Communicator, defaulting to that of `todvec`.

        Returns
        -------
        solution : Jumps
            Zero-valued jump solution.
        """
        if len(indices) != len(todvec):
            raise ValueError("Expected jump indices for every TOD group")
        nested, shapes, offsets = [], [], []
        total = 0
        for group, group_indices in zip(todvec, indices):
            if len(group) != len(group_indices):
                raise ValueError("Expected jump indices for every TOD")
            gi, gs, go = [], [], []
            for tod, raw in zip(group, group_indices):
                if tod.data.ndim != 2:
                    raise ValueError("Jumps requires (ndet, nsamp) TODs")
                idx = np.asarray(raw)
                if idx.ndim != 1 or (
                    idx.size > 0 and not np.issubdtype(idx.dtype, np.integer)
                ):
                    raise TypeError("Jump indices must be a 1D integer array")
                idx = idx.astype(np.int64)
                if (
                    np.any(idx < 0)
                    or np.any(idx >= tod.data.size)
                    or np.any(np.diff(idx) <= 0)
                ):
                    raise ValueError(
                        "Jump indices must be unique, sorted and in bounds"
                    )
                go.append(total)
                gs.append(tuple(tod.data.shape))
                gi.append(jnp.asarray(idx, dtype=jnp.int32))
                total += len(idx)
            nested.append(tuple(gi))
            shapes.append(tuple(gs))
            offsets.append(tuple(go))
        return cls(
            name,
            jnp.zeros(total),
            todvec.comm if comm is None else comm,
            tuple(nested),
            tuple(shapes),
            tuple(offsets),
        )

    @classmethod
    def empty(cls, **kwargs) -> Self:
        """
        Construct an empty jump solution using `from_indices` arguments.

        Parameters
        ----------
        **kwargs
            Arguments passed to `from_indices`.

        Returns
        -------
        solution : Jumps
            A zero-valued jump solution.
        """
        return cls.from_indices(**kwargs)

    def _check_todvec(self, todvec: TODVec) -> None:
        if len(todvec) != len(self.indices):
            raise ValueError("TOD group count differs from jump layout")
        for group, indices, shapes in zip(todvec, self.indices, self.shapes):
            if len(group) != len(indices):
                raise ValueError("TOD count differs from jump layout")
            for tod, shape in zip(group, shapes):
                if tod.data.shape != shape:
                    raise ValueError("TOD shape differs from jump layout")

    def to_tods(self, todvec: TODVec) -> TODVec:
        """
        Project cumulative jump offsets into the complete TODVec.

        Parameters
        ----------
        todvec : TODVec
            TODs to project into, in the original group and member order.

        Returns
        -------
        todvec_out : TODVec
            A copy with the cumulative jump offsets projected into its data.
        """
        self._check_todvec(todvec)
        result = todvec.copy()
        for group, indices, offsets in zip(result, self.indices, self.offsets):
            for tod, idx, offset in zip(group, indices, offsets):
                n = idx.shape[0]
                increments = jnp.zeros(tod.data.size, dtype=self.data.dtype)
                increments = increments.at[idx].set(self.data[offset : offset + n])
                # Cumsum is along time, never across detector boundaries.
                tod.data = jnp.cumsum(increments.reshape(tod.data.shape), axis=-1)
            group.invalidate_cache()
        return result

    def from_tods(self, todvec: TODVec, use_filt: bool = True) -> Self:
        """
        Apply the transpose jump projection, summing from each jump to
        the end of its detector's timeline.

        Parameters
        ----------
        todvec : TODVec
            TODs to project from, in the original group and member order.
        use_filt : bool, default: True
            If True use the groups' cached noise-filtered data.

        Returns
        -------
        solution_out : Jumps
            A solution containing the backprojected jump amplitudes.
        """
        self._check_todvec(todvec)
        out = jnp.zeros_like(self.data)
        for group, indices, offsets in zip(todvec, self.indices, self.offsets):
            arrays = group.data_filt if use_filt else group.data
            for arr, idx, offset in zip(arrays, indices, offsets):
                reverse_sum = jnp.flip(
                    jnp.cumsum(jnp.flip(arr, axis=-1), axis=-1), axis=-1
                )
                values = reverse_sum.reshape(-1)[idx]
                out = out.at[offset : offset + idx.shape[0]].set(values)
        result = self.copy()
        result.data = out
        return result

    def _self_check(self, other: Self) -> None:
        if self.shapes != other.shapes or self.offsets != other.offsets:
            raise ValueError("Jump solutions have different TOD layouts")

    def tree_flatten(self) -> tuple[tuple[Float[Array, "njump"], JumpIndices], tuple]:
        return (self.data, self.indices), (
            self.name,
            self.comm,
            self.shapes,
            self.offsets,
        )

    @classmethod
    def tree_unflatten(
        cls, aux_data: tuple, children: tuple[Float[Array, "njump"], JumpIndices]
    ) -> Self:
        name, comm, shapes, offsets = aux_data
        data, indices = children
        return cls(name, data, comm, indices, shapes, offsets)
