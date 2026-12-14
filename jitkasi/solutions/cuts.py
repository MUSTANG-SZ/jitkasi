"""
Solution for independent additive offsets at cut TOD samples.
"""

from dataclasses import dataclass
from typing import Self, TypeAlias

import jax.numpy as jnp
import numpy as np
from jax.tree_util import register_pytree_node_class
from jaxtyping import Array, Bool, Float, Int
from mpi4py import MPI

from ..group import Group
from ..tod import TOD, TODVec
from .core import Solution

CutIndices: TypeAlias = tuple[tuple[Int[Array, "ncut_tod"], ...], ...]
CutMasks: TypeAlias = tuple[
    tuple[Bool[Array, "det sample"] | Bool[np.ndarray, "det sample"], ...], ...
]
CutShapes: TypeAlias = tuple[tuple[tuple[int, ...], ...], ...]
CutOffsets: TypeAlias = tuple[tuple[int, ...], ...]
CutChildren: TypeAlias = tuple[Float[Array, "ncut"], CutIndices]
CutAux: TypeAlias = tuple[str, MPI.Intracomm, CutShapes, CutOffsets]


@register_pytree_node_class
@dataclass
class CutSolution(Solution):
    r"""
    Solution for an additive nuisance parameter at every cut TOD sample.
    Each cut sample has its own parameter. The cut projection $P_c$ places
    those parameters into the corresponding TOD samples, and $P_c^T$
    extracts the corresponding samples from the TODs.

    The ordering of the TOD groups and their members must be the same as
    when the solution was initialized. Cuts are fixed during fitting.

    Attributes
    ----------
    name : str
        An identifying string for this solution.
    data : Float[Array, "ncut"]
        The independent nuisance parameters for the cut samples.
    comm : MPI.Intracomm
        The MPI communicator to use.
    indices : tuple[tuple[Int[Array, "ncut_tod"], ...], ...]
        Flat sample indices for each TOD in each group, in parameter order.
        These are children of the pytree.
    shapes : tuple[tuple[tuple[int, ...], ...], ...]
        Original TOD shapes for validating the projection layout.
        This is static pytree data.
    offsets : tuple[tuple[int, ...], ...]
        Starting positions of each TOD's cut parameters in `data`.
        This is static pytree data.
    """

    indices: CutIndices
    shapes: CutShapes
    offsets: CutOffsets

    @classmethod
    def from_masks(
        cls,
        name: str,
        todvec: TODVec,
        masks: CutMasks,
        comm: MPI.Intracomm | None = None,
    ) -> Self:
        """
        Initialize an empty cut solution from boolean masks.

        Parameters
        ----------
        name : str
            Name of the cut solution.
        todvec : TODVec
            TODs defining the group ordering and sample shapes.
        masks : CutMasks
            One boolean mask per TOD, nested by group. True means cut.
            Masks must have the same shapes as their corresponding TODs.
        comm : MPI.Intracomm or None, default: None
            Communicator to use. If None use the TODVec communicator.

        Returns
        -------
        solution : CutSolution
            A solution with one zero-valued parameter per cut sample.
        """
        if len(masks) != len(todvec):
            raise ValueError("Expected one set of cut masks per TOD group")
        all_indices = []
        all_shapes = []
        all_offsets = []
        total = 0
        for group, group_masks in zip(todvec, masks):
            if len(group_masks) != len(group):
                raise ValueError("Expected one cut mask per TOD")
            group_indices = []
            group_shapes = []
            group_offsets = []
            for tod, mask in zip(group, group_masks):
                mask = np.asarray(mask)
                if mask.shape != tod.data.shape:
                    raise ValueError("Cut mask and TOD data shapes must agree")
                if mask.dtype != np.bool_:
                    raise TypeError("Cut masks must be boolean")
                idx = np.flatnonzero(mask.ravel()).astype(np.int32)
                group_offsets.append(total)
                group_shapes.append(tuple(tod.data.shape))
                group_indices.append(jnp.asarray(idx))
                total += len(idx)
            all_indices.append(tuple(group_indices))
            all_shapes.append(tuple(group_shapes))
            all_offsets.append(tuple(group_offsets))
        return cls(
            name,
            jnp.zeros(total),
            todvec.comm if comm is None else comm,
            tuple(all_indices),
            tuple(all_shapes),
            tuple(all_offsets),
        )

    @classmethod
    def empty(cls, **kwargs) -> Self:
        """
        Initialize an empty cut solution from `from_masks` arguments.

        Parameters
        ----------
        **kwargs
            Arguments forwarded to `from_masks`.

        Returns
        -------
        solution : CutSolution
            An empty cut solution.
        """
        return cls.from_masks(**kwargs)

    def _check_todvec(self, todvec: TODVec) -> None:
        if len(todvec) != len(self.indices):
            raise ValueError("Cut solution and TODVec have different group counts")
        for group, indices, shapes in zip(todvec, self.indices, self.shapes):
            if len(group) != len(indices):
                raise ValueError("Cut solution and TOD group have different sizes")
            for tod, shape in zip(group, shapes):
                if tod.data.shape != shape:
                    raise ValueError("TOD shape differs from cut solution layout")

    def to_tods(self, todvec: TODVec) -> TODVec:
        r"""
        Project cut parameters into the TODVec.
        Uncut samples are zero, and each cut sample receives its own
        parameter value: $(P_c c)_i = c_{k(i)}$ for cut samples.

        Parameters
        ----------
        todvec : TODVec
            TODs to project into, in the original group and member order.

        Returns
        -------
        todvec_out : TODVec
            A copy with the cut parameters projected into its data.
        """
        self._check_todvec(todvec)
        result = todvec.copy()
        for group, indices, offsets in zip(result, self.indices, self.offsets):
            for tod, idx, offset in zip(group, indices, offsets):
                n = idx.shape[0]
                flat = jnp.zeros(tod.data.size, dtype=self.data.dtype)
                tod.data = (
                    flat.at[idx]
                    .set(self.data[offset : offset + n])
                    .reshape(tod.data.shape)
                )
            group.invalidate_cache()
        return result

    def from_tods(self, todvec: TODVec, use_filt: bool = True) -> Self:
        r"""
        Project all TOD groups into the cut parameters.
        This applies $P_c^T$, extracting each cut sample. When `use_filt`
        is True, the groups' cached $N^{-1}d$ is used instead.

        Parameters
        ----------
        todvec : TODVec
            TODs to project from, in the original group and member order.
        use_filt : bool, default: True
            If True use the noise-filtered data.

        Returns
        -------
        solution_out : CutSolution
            A solution containing the projected cut samples.
        """
        self._check_todvec(todvec)
        out = jnp.zeros_like(self.data)
        for group, indices, offsets in zip(todvec, self.indices, self.offsets):
            arrays = group.data_filt if use_filt else group.data
            for arr, idx, offset in zip(arrays, indices, offsets):
                n = idx.shape[0]
                out = out.at[offset : offset + n].set(arr.ravel()[idx])
        result = self.copy()
        result.data = out
        return result

    def _self_check(self, other: Self) -> None:
        if self.shapes != other.shapes or self.offsets != other.offsets:
            raise ValueError("Cut solutions have different TOD layouts")
        # Indices are immutable layout information. Comparing their traced
        # values here would break arithmetic inside jit/PCG.

    def tree_flatten(self) -> tuple[CutChildren, CutAux]:
        children = (self.data, self.indices)
        aux_data = (self.name, self.comm, self.shapes, self.offsets)
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data: CutAux, children: CutChildren) -> Self:
        name, comm, shapes, offsets = aux_data
        data, indices = children
        return cls(name, data, comm, indices, shapes, offsets)
