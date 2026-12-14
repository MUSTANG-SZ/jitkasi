"""
Piecewise-constant baseline solution for TOD destriping.
"""

from dataclasses import dataclass
from typing import Self, TypeAlias

import jax.numpy as jnp
from jax.tree_util import register_pytree_node_class
from jaxtyping import Array, Float
from mpi4py import MPI

from ..tod import TODVec
from .core import Solution

BaselineShapes: TypeAlias = tuple[tuple[tuple[int, int], ...], ...]
BaselineOffsets: TypeAlias = tuple[tuple[int, ...], ...]
BaselineCounts: TypeAlias = tuple[tuple[int, ...], ...]


@register_pytree_node_class
@dataclass
class DestriperSolution(Solution):
    r"""
    Solve for piecewise-constant baselines independently for each detector.
    For baseline length $L$, sample $t$ belongs to baseline
    $b(t)=\lfloor t/L\rfloor$ and $(Fa)_{d,t}=a_{d,b(t)}$.
    Baselines replace one another rather than accumulate. Each TOD has
    its own baseline amplitudes, nested in the same order as the TODVec.

    Attributes
    ----------
    name : str
        Name of the solution.
    data : Float[Array, "nbase"]
        Flattened baseline amplitudes in group, TOD, detector, baseline order.
    comm : MPI.Intracomm
        MPI communicator.
    baseline_length : int
        Number of samples per baseline.
    shapes : BaselineShapes
        Original detector and sample counts for each TOD.
    offsets : BaselineOffsets
        Starting parameter index for each TOD.
    counts : BaselineCounts
        Number of baselines per detector in each TOD.
    """

    baseline_length: int
    shapes: BaselineShapes
    offsets: BaselineOffsets
    counts: BaselineCounts

    @classmethod
    def from_todvec(
        cls,
        name: str,
        todvec: TODVec,
        baseline_length: int,
        comm: MPI.Intracomm | None = None,
    ) -> Self:
        """
        Construct a zero-valued baseline solution for a TODVec.

        Parameters
        ----------
        name : str
            Solution name.
        todvec : TODVec
            TODs defining detector counts, lengths, and ordering.
        baseline_length : int
            Positive number of samples per baseline. The final baseline
            may be shorter.
        comm : MPI.Intracomm or None, default: None
            Communicator, defaulting to the TODVec communicator.

        Returns
        -------
        solution : DestriperSolution
            One baseline parameter per detector and time segment.
        """
        if not isinstance(baseline_length, int) or baseline_length < 1:
            raise ValueError("baseline_length must be a positive integer")
        shapes, offsets, counts = [], [], []
        total = 0
        for group in todvec:
            gs, go, gc = [], [], []
            for tod in group:
                if tod.data.ndim != 2:
                    raise ValueError("DestriperSolution requires (ndet, nsamp) TODs")
                ndet, nsamp = tod.data.shape
                nbase = (nsamp + baseline_length - 1) // baseline_length
                gs.append((ndet, nsamp))
                go.append(total)
                gc.append(nbase)
                total += ndet * nbase
            shapes.append(tuple(gs))
            offsets.append(tuple(go))
            counts.append(tuple(gc))
        return cls(
            name,
            jnp.zeros(total),
            todvec.comm if comm is None else comm,
            baseline_length,
            tuple(shapes),
            tuple(offsets),
            tuple(counts),
        )

    @classmethod
    def empty(cls, **kwargs) -> Self:
        """
        Construct an empty baseline solution.

        Parameters
        ----------
        **kwargs
            Arguments forwarded to `from_todvec`.

        Returns
        -------
        solution : DestriperSolution
            A zero-valued baseline solution.
        """
        return cls.from_todvec(**kwargs)

    def _check_todvec(self, todvec: TODVec) -> None:
        if len(todvec) != len(self.shapes):
            raise ValueError("TODVec and baseline solution have different group counts")
        for group, shapes in zip(todvec, self.shapes):
            if len(group) != len(shapes):
                raise ValueError("TOD group and baseline solution have different sizes")
            for tod, shape in zip(group, shapes):
                if tod.data.shape != shape:
                    raise ValueError("TOD shape differs from baseline solution layout")

    def to_tods(self, todvec: TODVec) -> TODVec:
        r"""
        Project baseline amplitudes into all TODs using $(Fa)_{d,t}=a_{d,b(t)}$.

        Parameters
        ----------
        todvec : TODVec
            TODs in the original group and member order.

        Returns
        -------
        todvec_out : TODVec
            A copy with piecewise-constant baselines in its data.
        """
        self._check_todvec(todvec)
        result = todvec.copy()
        for group, offsets, counts in zip(result, self.offsets, self.counts):
            for tod, offset, nbase in zip(group, offsets, counts):
                ndet, nsamp = tod.data.shape
                amps = self.data[offset : offset + ndet * nbase].reshape(ndet, nbase)
                tod.data = amps[:, jnp.arange(nsamp) // self.baseline_length]
            group.invalidate_cache()
        return result

    def from_tods(self, todvec: TODVec, use_filt: bool = True) -> Self:
        r"""
        Apply $F^T$, summing TOD samples into their corresponding baselines.

        Parameters
        ----------
        todvec : TODVec
            TODs in the original group and member order.
        use_filt : bool, default: True
            If True use the groups' noise-filtered data.

        Returns
        -------
        solution_out : DestriperSolution
            Baseline sums from the input TODs.
        """
        self._check_todvec(todvec)
        out = jnp.zeros_like(self.data)
        for group, offsets, counts in zip(todvec, self.offsets, self.counts):
            arrays = group.data_filt if use_filt else group.data
            for arr, offset, nbase in zip(arrays, offsets, counts):
                ndet, nsamp = arr.shape
                bins = jnp.arange(nsamp) // self.baseline_length
                flat_bins = (jnp.arange(ndet)[:, None] * nbase + bins[None, :]).ravel()
                values = (
                    jnp.zeros(ndet * nbase, dtype=arr.dtype)
                    .at[flat_bins]
                    .add(arr.ravel())
                )
                out = out.at[offset : offset + ndet * nbase].set(values)
        result = self.copy()
        result.data = out
        return result

    def _self_check(self, other: Self) -> None:
        if (
            self.baseline_length != other.baseline_length
            or self.shapes != other.shapes
            or self.offsets != other.offsets
            or self.counts != other.counts
        ):
            raise ValueError("Destriper solutions have different baseline layouts")

    def tree_flatten(self) -> tuple[tuple[Float[Array, "nbase"]], tuple]:
        return (self.data,), (
            self.name,
            self.comm,
            self.baseline_length,
            self.shapes,
            self.offsets,
            self.counts,
        )

    @classmethod
    def tree_unflatten(
        cls, aux_data: tuple, children: tuple[Float[Array, "nbase"]]
    ) -> Self:
        name, comm, baseline_length, shapes, offsets, counts = aux_data
        return cls(name, children[0], comm, baseline_length, shapes, offsets, counts)
