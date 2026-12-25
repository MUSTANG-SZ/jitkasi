from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Iterator, TypeAlias

import jax.numpy as jnp
import mpi4jax
from jax import jit
from jax.tree_util import register_pytree_node_class
from jaxtyping import Array, Float
from mpi4py import MPI
from typing_extensions import Self

from ..group import Group, NullParent
from ..tod import TODVec

SolutionData: TypeAlias = Float[Array, "..."]
Scalar: TypeAlias = Float[Array, ""]


@partial(jit, donate_argnames=("val1",))
def _iadd(val1: SolutionData, val2: SolutionData | float) -> SolutionData:
    return val1 + val2


@partial(jit, donate_argnames=("val1",))
def _isub(val1: SolutionData, val2: SolutionData | float) -> SolutionData:
    return val1 - val2


@partial(jit, donate_argnames=("val1",))
def _imul(val1: SolutionData, val2: SolutionData | float) -> SolutionData:
    return val1 * val2


@register_pytree_node_class
@dataclass
class Solution:
    """
    Base class defining the interface for a solution.
    Noise models belong to Group, not Solution. Subclasses implement
    projection to and from a single Group of TODs. Their projection methods
    must return new objects rather than modify their inputs.

    Attributes
    ----------
    name : str
        An identifying string for this solution.
    data : Array
        The model parameters.
    comm : MPI.Intracomm
        The MPI communicator to use.
    """

    name: str
    data: SolutionData
    comm: MPI.Intracomm
    _parent: Group | NullParent = field(
        default_factory=NullParent, repr=False, compare=False, kw_only=True
    )

    def __setattr__(self, name: str, value: Any):
        if name == "data" and "data" in self.__dict__:
            parent = self.__dict__.get("_parent")
            if parent is not None:
                parent.invalidate_cache()
        object.__setattr__(self, name, value)

    def to_tods(self, todvec: TODVec) -> TODVec:
        """
        Project this solution into a TODVec.
        Subclasses must implement this and return new objects.

        Parameters
        ----------
        todvec : TODVec
            TODs containing pointing and shape information.

        Returns
        -------
        todvec_out : TODVec
            The projected TODs.
        """
        _ = todvec
        raise NotImplementedError

    def from_tods(self, todvec: TODVec, use_filt: bool = True) -> Self:
        """
        Project a TODVec back into this solution.
        Subclasses must implement this and return a new solution.

        Parameters
        ----------
        todvec : TODVec
            TODs to project from.
        use_filt : bool, default: True
            If True use the groups' filtered data.

        Returns
        -------
        solution_out : Solution
            The projected solution.
        """
        _ = (todvec, use_filt)
        raise NotImplementedError

    @classmethod
    def empty(cls, **kwargs: Any) -> Self:
        """
        Initialize an empty solution.
        Subclasses must implement this.

        Parameters
        ----------
        **kwargs
            Parameters used to construct the solution.

        Returns
        -------
        solution : Solution
            An empty solution.
        """
        _ = kwargs
        raise NotImplementedError

    def copy(self, deep: bool = False) -> Self:
        """
        Return a copy of the solution.
        Shallow copies share other objects but copy the data array.

        Parameters
        ----------
        deep : bool, default: False
            If True also copy all contained objects.

        Returns
        -------
        copy : Solution
            A copy of this solution.
        """
        if deep:
            return deepcopy(self)
        new = copy(self)
        new.data = self.data.copy()
        return new

    def _self_check(self, other: Self) -> None:
        _ = other

    def _get_to_op(self, other: Any) -> Any:
        if isinstance(other, type(self)):
            self._self_check(other)
            return other.data
        return other

    def __iadd__(self, other: Any) -> Self:
        self.data = _iadd(self.data, self._get_to_op(other))
        return self

    def __add__(self, other: Any) -> Self:
        result = copy(self)
        result.data = self.data + self._get_to_op(other)
        return result

    def __radd__(self, other: Any) -> Self:
        return self + other

    def __isub__(self, other: Any) -> Self:
        self.data = _isub(self.data, self._get_to_op(other))
        return self

    def __sub__(self, other: Any) -> Self:
        result = copy(self)
        result.data = self.data - self._get_to_op(other)
        return result

    def __rsub__(self, other: Any) -> Self:
        result = copy(self)
        result.data = self._get_to_op(other) - self.data
        return result

    def __imul__(self, other: Any) -> Self:
        self.data = _imul(self.data, self._get_to_op(other))
        return self

    def __mul__(self, other: Any) -> Self:
        result = copy(self)
        result.data = self.data * self._get_to_op(other)
        return result

    def __rmul__(self, other: Any) -> Self:
        return self * other

    @jit
    def __matmul__(self, other: Self) -> Scalar:
        if not isinstance(other, type(self)):
            raise ValueError(f"Can't dot {type(other)} and {type(self)}")
        return jnp.sum(self.data * other.data)

    @jit
    def reduce(self) -> Self:
        """
        MPI sum the solution's data.

        Returns
        -------
        solution : Solution
            A copy with the data summed across MPI ranks.
        """
        result = self.copy()
        result.data = mpi4jax.allreduce(self.data, op=MPI.SUM, comm=self.comm)
        return result

    # Functions for making this a pytree
    # Don't call this on your own
    def tree_flatten(self) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
        return (self.data,), (self.name, self.comm)

    @classmethod
    def tree_unflatten(
        cls, aux_data: tuple[Any, ...], children: tuple[Any, ...]
    ) -> Self:
        name, comm = aux_data
        return cls(name, children[0], comm)


@register_pytree_node_class
@dataclass
class SolutionSet:
    """
    Collection of groups of solutions.
    Each solution group can have its own noise model. Projection sums every
    solution in every group into each TOD group. Arithmetic acts elementwise
    across corresponding groups and solutions, not by concatenation.

    Attributes
    ----------
    solutions : list[Group[Solution]]
        The groups of solutions in this set.
    comm : MPI.Intracomm
        The MPI communicator to use.
    """

    solutions: list[Group[Solution]] = field(default_factory=list)
    comm: MPI.Intracomm = field(default_factory=MPI.COMM_WORLD.Clone)

    def copy(self, deep: bool = False) -> Self:
        """
        Return a copy of the SolutionSet.
        Shallow copies contain new solution objects with copied data arrays.
        The communicator is preserved.

        Parameters
        ----------
        deep : bool, default: False
            If True also copy all contained objects.

        Returns
        -------
        copy : SolutionSet
            A copy of this SolutionSet.
        """
        groups: list[Group[Solution]] = []
        for group in self:
            new_group = group.copy(deep=deep)
            if not deep:
                new_group.items = [solution.copy() for solution in group]
            groups.append(new_group)
        return type(self)(groups, self.comm)

    @jit
    def to_tods(self, todvec: TODVec) -> TODVec:
        """
        Project and sum all solutions into each TOD group.
        The input TODVec is not modified. The output preserves its grouping,
        pointing and noise models, but clears filtered-data caches and ldata.

        Parameters
        ----------
        todvec : TODVec
            TODs containing pointing and shape information.

        Returns
        -------
        todvec_out : TODVec
            TODs with all solutions projected into their data.
        """
        result = todvec.copy()

        for group in result:
            for tod in group:
                tod.data = jnp.zeros_like(tod.data)
            group.invalidate_cache()

        for solution in self.iter_solutions():
            projected = solution.to_tods(todvec)

            if len(projected) != len(result):
                raise ValueError("Projection returned the wrong number of groups")

            for out_group, projected_group in zip(result, projected):
                if len(out_group) != len(projected_group):
                    raise ValueError("Projection returned the wrong number of TODs")

                for out_tod, projected_tod in zip(out_group, projected_group):
                    out_tod.data = out_tod.data + projected_tod.data

        return result

    @partial(jit, static_argnames=("use_filt",))
    def from_tods(self, todvec: TODVec, use_filt: bool = True) -> Self:
        """
        Project all TODs into each solution.
        Contributions from different TOD groups are added together.

        Parameters
        ----------
        todvec : TODVec
            TODs to project from.
        use_filt : bool, default: True
            If True use the noise-filtered data.

        Returns
        -------
        solutionset_out : SolutionSet
            Solutions with the TODs projected into their data.
        """
        result = self.copy()

        for out_group, in_group in zip(result, self):
            for i, sol in enumerate(in_group):
                out_group[i] = sol.from_tods(
                    todvec,
                    use_filt=use_filt,
                )

        return result

    def _binary(self, other: Any, op: str) -> Self:
        groups = []
        if isinstance(other, SolutionSet):
            if len(self) != len(other):
                raise ValueError("SolutionSets must contain the same number of groups")

            for left_group, right_group in zip(self, other):
                if len(left_group) != len(right_group):
                    raise ValueError("Corresponding groups must have the same length")

                items = [
                    getattr(left, op)(right)
                    for left, right in zip(left_group, right_group)
                ]
                groups.append(Group(items, left_group.noise))
        else:
            for group in self:
                items = [getattr(sol, op)(other) for sol in group]
                groups.append(Group(items, group.noise))

        return type(self)(groups, self.comm)

    def __add__(self, other: Any) -> Self:
        return self._binary(other, "__add__")

    def __radd__(self, other: Any) -> Self:
        return self + other

    def __sub__(self, other: Any) -> Self:
        return self._binary(other, "__sub__")

    def __rsub__(self, other: Any) -> SolutionSet:
        if isinstance(other, SolutionSet):
            return other - self
        return self._binary(other, "__rsub__")

    def __mul__(self, other: Any) -> Self:
        return self._binary(other, "__mul__")

    def __rmul__(self, other: Any) -> Self:
        return self * other

    @jit
    def __matmul__(self, other: Self) -> Scalar:
        if len(self) != len(other):
            raise ValueError("SolutionSets must contain the same number of groups")
        total = jnp.array(0.0)
        for left_group, right_group in zip(self, other):
            if len(left_group) != len(right_group):
                raise ValueError("Corresponding groups must have the same length")
            for left, right in zip(left_group, right_group):
                total = total + left @ right
        return total

    def __len__(self) -> int:
        return len(self.solutions)

    def __getitem__(self, key: int) -> Group[Solution]:
        if not isinstance(key, int):
            raise TypeError("SolutionSet is indexed by ints")
        return self.solutions[key]

    @staticmethod
    def _check_group(value: Group[Solution]) -> None:
        if not isinstance(value, Group) or not all(
            isinstance(sol, Solution) for sol in value
        ):
            raise TypeError("SolutionSet can only store Groups of Solutions")

    def __setitem__(self, key: int, value: Group[Solution]) -> None:
        if not isinstance(key, int):
            raise TypeError("SolutionSet is indexed by ints")
        self._check_group(value)
        self.solutions[key] = value

    def __delitem__(self, key: int) -> None:
        if not isinstance(key, int):
            raise TypeError("SolutionSet is indexed by ints")
        del self.solutions[key]

    def __iter__(self) -> Iterator[Group[Solution]]:
        return iter(self.solutions)

    def iter_solutions(self) -> Iterator[Solution]:
        """
        Iterate over individual solutions across all groups.

        Returns
        -------
        solutions : Iterator[Solution]
            An iterator over the solutions.
        """
        for group in self:
            yield from group

    def iter_data(self) -> Iterator[Solution]:
        return self.iter_solutions()

    def insert(self, key: int, value: Group[Solution]) -> None:
        """
        Insert a group into the SolutionSet.

        Parameters
        ----------
        key : int
            Index at which to insert the group.
        value : Group[Solution]
            The group to insert.
        """
        if not isinstance(key, int):
            raise TypeError("SolutionSet is indexed by ints")
        self._check_group(value)
        self.solutions.insert(key, value)

    def append(self, value: Group[Solution]) -> None:
        """
        Append a group to the SolutionSet.

        Parameters
        ----------
        value : Group[Solution]
            The group to append.
        """
        self._check_group(value)
        self.solutions.append(value)

    # Functions for making this a pytree
    # Don't call this on your own
    def tree_flatten(self) -> tuple[tuple[Group[Solution], ...], tuple[MPI.Intracomm]]:
        return tuple(self.solutions), (self.comm,)

    @classmethod
    def tree_unflatten(
        cls, aux_data: tuple[MPI.Intracomm], children: tuple[Group[Solution], ...]
    ) -> Self:
        return cls(list(children), *aux_data)
