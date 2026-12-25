"""
Time ordered data and collections of grouped TODs.
"""

from copy import copy, deepcopy
from dataclasses import dataclass, field
from typing import Any, Iterator

import jax.numpy as jnp
import mpi4jax
from jax.tree_util import register_pytree_node_class
from jaxtyping import Array, Float, Shaped
from mpi4py import MPI
from typing_extensions import Self

from .group import Group, NullParent


@register_pytree_node_class
@dataclass
class TOD:
    """
    Class for storing time ordered data.
    This class is a registered pytree so it is JITable with JAX.
    Noise models are owned by the containing Group, not individual TODs.

    Attributes
    ----------
    data : Array
        The detector data for this TOD.
    x : Array
        The x sky coordinates, nominally RA in radians.
    y : Array
        The y sky coordinates, nominally Dec in radians.
    meta : dict
        Additional user metadata. Not included in the pytree and should
        not be relied on by jitkasi library code.
    xpix : Array or None
        Cached pixel coordinates along the first map axis. These are valid
        only for the WCS used by `prepare_pointing`.
    ypix : Array or None
        Cached pixel coordinates along the second map axis.
    shape : tuple[int, ...]
        (Property) The shape of the TOD data.
    lims : Array
        (Property) The coordinate limits in the order
        (x min, x max, y min, y max).
    """

    data: Float[Array, "det sample"]
    x: Float[Array, "det sample"]
    y: Float[Array, "det sample"]
    meta: dict[str, Any] = field(default_factory=dict)
    xpix: Float[Array, "det sample"] | None = field(default=None, repr=False)
    ypix: Float[Array, "det sample"] | None = field(default=None, repr=False)
    _parent: Group | NullParent = field(
        default_factory=NullParent, repr=False, compare=False, kw_only=True
    )

    def __setattr__(self, name: str, value: Any):
        if name == "data" and "data" in self.__dict__:
            parent = self.__dict__.get("_parent")
            if parent is not None:
                parent.invalidate_cache()
        object.__setattr__(self, name, value)

    def __post_init__(self) -> None:
        shapes = [self.data.shape, self.x.shape, self.y.shape]
        if len(set(shapes)) != 1:
            raise ValueError(
                f"Expected 'data', 'x', and 'y' to have the same shape but got {shapes}."
            )
        self.data = jnp.asarray(self.data)
        self.x = jnp.asarray(self.x)
        self.y = jnp.asarray(self.y)
        if (self.xpix is None) != (self.ypix is None):
            raise ValueError("xpix and ypix must both be supplied or both be None")
        if self.xpix is not None and self.ypix is not None:
            if self.xpix.shape != self.data.shape or self.ypix.shape != self.data.shape:
                raise ValueError("Pixel coordinates must have the same shape as data")

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def lims(self) -> Float[Array, "4"]:
        return jnp.array(
            (jnp.min(self.x), jnp.max(self.x), jnp.min(self.y), jnp.max(self.y))
        )

    def copy(self, deep: bool = False) -> Self:
        """
        Return a copy of the TOD.

        Parameters
        ----------
        deep : bool, default: False
            If True also copy the contained data. Otherwise a shallow copy
            is made and the new TOD references the same arrays.

        Returns
        -------
        copy : TOD
            A copy of this TOD.
        """
        return deepcopy(self) if deep else copy(self)

    # Functions for making this a pytree
    # Don't call this on your own
    def tree_flatten(
        self,
    ) -> tuple[
        tuple[
            Float[Array, "det sample"],
            Float[Array, "det sample"],
            Float[Array, "det sample"],
            Float[Array, "det sample"] | None,
            Float[Array, "det sample"] | None,
        ],
        tuple[()],
    ]:
        children = (self.data, self.x, self.y, self.xpix, self.ypix)
        return children, ()

    @classmethod
    def tree_unflatten(
        cls,
        aux_data: tuple[()],
        children: tuple[
            Float[Array, "det sample"],
            Float[Array, "det sample"],
            Float[Array, "det sample"],
            Float[Array, "det sample"] | None,
            Float[Array, "det sample"] | None,
        ],
    ) -> Self:
        _ = aux_data
        data, x, y, xpix, ypix = children
        return cls(data, x, y, xpix=xpix, ypix=ypix)


@register_pytree_node_class
@dataclass
class TODVec:
    """
    Class for storing collections of groups of TODs.
    Iteration and indexing operate on groups. Noise computation and
    application are handled by each Group. MPI operations belong here.

    Attributes
    ----------
    tods : list[Group[TOD]]
        The groups belonging to this TODVec.
    comm : MPI.Intracomm
        The MPI communicator to use.
    nsamp : int
        (Property) The local number of detector samples across all groups.
    lims : Array
        (Property) The global coordinate limits across all groups and MPI
        ranks, in the order (x min, x max, y min, y max).
    """

    tods: list[Group[TOD]] = field(default_factory=list)
    comm: MPI.Intracomm = field(default_factory=MPI.COMM_WORLD.Clone)

    @property
    def nsamp(self) -> int:
        return sum(tod.data.size for group in self.tods for tod in group)

    @property
    def lims(self) -> Float[Array, "4"]:
        local_lims = [tod.lims for group in self.tods for tod in group]
        if local_lims:
            lims = jnp.stack(local_lims)
            local = jnp.array(
                (
                    jnp.min(lims[:, 0]),
                    jnp.max(lims[:, 1]),
                    jnp.min(lims[:, 2]),
                    jnp.max(lims[:, 3]),
                )
            )
        else:
            local = jnp.array((jnp.inf, -jnp.inf, jnp.inf, -jnp.inf))
        x0 = mpi4jax.allreduce(local[0], MPI.MIN, comm=self.comm)
        x1 = mpi4jax.allreduce(local[1], MPI.MAX, comm=self.comm)
        y0 = mpi4jax.allreduce(local[2], MPI.MIN, comm=self.comm)
        y1 = mpi4jax.allreduce(local[3], MPI.MAX, comm=self.comm)
        return jnp.array((x0, x1, y0, y1))

    def copy(self, deep: bool = False, copy_comm: bool = False) -> Self:
        """
        Return a copy of the TODVec.
        Shallow copies create new groups and TOD objects, sharing their JAX
        arrays and noise models. This allows projection to replace data in
        the copy without changing the original TODs. Filter caches are
        cleared on copied groups.

        Parameters
        ----------
        deep : bool, default: False
            If True also copy the contained TODs and noise models.
        copy_comm : bool, default: False
            If True clone the current MPI communicator.

        Returns
        -------
        copy : TODVec
            A copy of this TODVec.
        """
        comm = self.comm.Clone() if copy_comm else self.comm
        if deep:
            groups = [
                Group(
                    [tod.copy(deep=True) for tod in group],
                    deepcopy(group.noise),
                    deepcopy(group.ldata),
                )
                for group in self.tods
            ]
        else:
            groups = [
                Group([tod.copy() for tod in group], group.noise, group.ldata)
                for group in self.tods
            ]
        return type(self)(groups, comm)

    def iter_tods(self) -> Iterator[TOD]:
        """
        Iterate over individual TODs across all groups.

        Returns
        -------
        tods : Iterator[TOD]
            An iterator over the TODs.
        """
        for group in self.tods:
            yield from group

    def iter_data(self) -> Iterator[TOD]:
        return self.iter_tods()

    def __len__(self) -> int:
        return len(self.tods)

    def __getitem__(self, key: int) -> Group[TOD]:
        if not isinstance(key, int):
            raise TypeError("TODVec is indexed by ints")
        return self.tods[key]

    def __setitem__(self, key: int, value: Group[TOD]) -> None:
        if not isinstance(key, int):
            raise TypeError("TODVec is indexed by ints")
        self._check_group(value)
        self.tods[key] = value

    def __delitem__(self, key: int) -> None:
        if not isinstance(key, int):
            raise TypeError("TODVec is indexed by ints")
        del self.tods[key]

    def __iter__(self) -> Iterator[Group[TOD]]:
        return iter(self.tods)

    @staticmethod
    def _check_group(value: Group[TOD]) -> None:
        if not isinstance(value, Group) or not all(
            isinstance(tod, TOD) for tod in value
        ):
            raise TypeError("TODVec can only store Groups of TODs")

    def __add__(self, other: Self) -> Self:
        if not isinstance(other, TODVec):
            raise TypeError("Can only add other TODVecs to a TODVec")
        new = self.copy()
        new += other
        return new

    def __radd__(self, other: Self) -> Self:
        if not isinstance(other, TODVec):
            raise TypeError("Can only add other TODVecs to a TODVec")
        return other + self

    def __iadd__(self, other: Self) -> Self:
        if not isinstance(other, TODVec):
            raise TypeError("Can only add other TODVecs to a TODVec")
        self.tods.extend(other.tods)
        return self

    def insert(self, key: int, value: Group[TOD]) -> None:
        """
        Insert a group into the TODVec.

        Parameters
        ----------
        key : int
            Index at which to insert the group.
        value : Group[TOD]
            The group to insert.
        """
        if not isinstance(key, int):
            raise TypeError("TODVec is indexed by ints")
        self._check_group(value)
        self.tods.insert(key, value)

    def append(self, value: Group[TOD]) -> None:
        """
        Append a group to the TODVec.

        Parameters
        ----------
        value : Group[TOD]
            The group to append.
        """
        self._check_group(value)
        self.tods.append(value)

    # Functions for making this a pytree
    # Don't call this on your own
    def tree_flatten(
        self,
    ) -> tuple[tuple[Group[TOD], ...], tuple[MPI.Intracomm]]:
        return tuple(self.tods), (self.comm,)

    @classmethod
    def tree_unflatten(
        cls,
        aux_data: tuple[MPI.Intracomm],
        children: tuple[Group[TOD], ...],
    ) -> Self:
        return cls(list(children), *aux_data)
