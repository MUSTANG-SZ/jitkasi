"""
Generic collections with a shared noise model.
"""

from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Generic, Iterable, Iterator, Protocol, TypeVar

from jax import Array
from jax.tree_util import register_pytree_node_class
from jaxtyping import Shaped
from typing_extensions import Self

from . import noise as n

DataArray = Shaped[Array, "..."]
DataTuple = tuple[DataArray, ...]


class NullParent:
    def invalidate_cache(self):
        pass


class HasData(Protocol):
    """
    Protocol for objects that store data in a JAX array.

    Attributes
    ----------
    data : Array
        The data associated with the object.
    """

    data: DataArray
    _parent: Group | NullParent


T = TypeVar("T", bound=HasData)


@register_pytree_node_class
@dataclass
class Group(Generic[T]):
    """
    Generic class for storing objects with a shared noise model.
    The objects must have a `data` attribute. Noise models operate on
    tuples of arrays, one per object, and return tuples in the same order.
    This class is a registered pytree so it is JITable with JAX.

    Attributes
    ----------
    items : list[T]
        The objects belonging to this group.
    noise : NoiseModel
        The noise model shared by the group. If it implements
        `TODNoiseModel`, the square-root interface is also available.
    ldata : tuple[Array, ...] or None
        Data with the square root $L$ of the noise model applied, $Ld$.
        Computed by `compute_noise` or `compute_ldata`.
        Reset when the group changes through its methods.
        If an item's data is changed directly, call `invalidate_cache`.
    data : tuple[Array, ...]
        (Property) The data arrays of the objects in this group.
    data_filt : tuple[Array, ...]
        (Cached Property) The data with the noise model applied, $N^{-1}d$.
    """

    items: list[T] = field(default_factory=list)
    noise: n.NoiseModel = field(default_factory=n.NoiseI)
    ldata: DataTuple | None = field(default=None, repr=False)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("items", "noise") and name in self.__dict__:
            if name == "items":
                for item in value:
                    item._parent = self
            self.invalidate_cache()
        super().__setattr__(name, value)

    def __post_init__(self) -> None:
        for item in self.items:
            item._parent = self

    @property
    def data(self) -> DataTuple:
        return tuple(item.data for item in self.items)

    def invalidate_cache(self) -> None:
        """
        Reset the cached filtered data and square-root-filtered data.
        """
        self.__dict__.pop("data_filt", None)
        self.ldata = None

    @cached_property
    def data_filt(self) -> DataTuple:
        return tuple(self.noise.apply_noise(self.data))

    def apply_noise(self, data: DataTuple | None = None) -> DataTuple:
        r"""
        Apply the noise model to the supplied data or group data.

        Parameters
        ----------
        data : tuple[Array, ...] or None, default: None
            Data to filter. If None use the group data.

        Returns
        -------
        data_filt : tuple[Array, ...]
            Data with $N^{-1}$ applied.
        """
        if data is None:
            data = self.data
        return tuple(self.noise.apply_noise(data))

    def apply_sqrt(self, data: DataTuple | None = None) -> DataTuple:
        r"""
        Apply a square root of the noise model to the supplied data.

        Parameters
        ----------
        data : tuple[Array, ...] or None, default: None
            Data to filter. If None use the group data.

        Returns
        -------
        data_sqrt : tuple[Array, ...]
            Data with $L$ applied, where $N^{-1} = L^T L$.
        """
        noise = self.noise
        if not isinstance(noise, n.TODNoiseModel):
            raise TypeError("The noise model does not support square-root filtering")
        if data is None:
            data = self.data
        return tuple(noise.apply_sqrt(data))

    def compute_noise(
        self,
        noise_class: type[n.NoiseModel],
        data: DataTuple | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """
        Compute and set the noise model for this group.

        Parameters
        ----------
        noise_class : type[NoiseModel]
            The noise model class to use.
        data : tuple[Array, ...] or None, default: None
            Data used to estimate the noise model. If None use group data.
        *args
            Additional arguments passed to `noise_class.compute`.
        **kwargs
            Additional keyword arguments passed to `noise_class.compute`.
        """
        if data is None:
            data = self.data
        self.noise = noise_class.compute(data, *args, **kwargs)
        self.compute_ldata()

    def recompute_noise(
        self, data: DataTuple | None = None, *args: Any, **kwargs: Any
    ) -> None:
        """
        Recompute the noise model using its current class.

        Parameters
        ----------
        data : tuple[Array, ...] or None, default: None
            Data used to estimate the noise model. If None use group data.
        *args
            Additional arguments passed to `compute_noise`.
        **kwargs
            Additional keyword arguments passed to `compute_noise`.
        """
        self.compute_noise(type(self.noise), data, *args, **kwargs)

    def compute_ldata(self) -> None:
        r"""
        Compute and store the square-root-filtered data when available.
        If the model has no valid square root, set `ldata` to None.
        Call outside of `jit`, since the validity check needs concrete arrays.
        """
        self.ldata = None
        noise = self.noise
        if isinstance(noise, n.TODNoiseModel) and bool(noise.has_sqrt):
            self.ldata = tuple(noise.apply_sqrt(self.data))

    def copy(self, deep: bool = False) -> Self:
        """
        Return a copy of the group with its filtered-data cache cleared.
        A shallow copy shares noise, ldata arrays, and member data arrays,
        but creates new member objects with independent parent references.

        Parameters
        ----------
        deep : bool, default: False
            If True also deep-copy the contained objects.

        Returns
        -------
        copy : Group
            A copy of this group.
        """
        if deep:
            items = [deepcopy(item) for item in self.items]
            noise = deepcopy(self.noise)
            ldata = deepcopy(self.ldata)
        else:
            items = [copy(item) for item in self.items]
            noise = self.noise
            ldata = self.ldata

        cp = type(self)(items, noise, ldata)
        cp.__dict__.pop("data_filt", None)
        return cp

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, key: int) -> T:
        return self.items[key]

    def __setitem__(self, key: int, value: T) -> None:
        self.items[key] = value
        self.invalidate_cache()

    def __delitem__(self, key: int) -> None:
        del self.items[key]
        self.invalidate_cache()

    def __iter__(self) -> Iterator[T]:
        return iter(self.items)

    def insert(self, key: int, value: T) -> None:
        """
        Insert an object into the group.

        Parameters
        ----------
        key : int
            Index at which to insert the object.
        value : T
            The object to insert.
        """
        self.items.insert(key, value)
        value._parent = self
        self.invalidate_cache()

    def append(self, value: T) -> None:
        """
        Append an object to the group.

        Parameters
        ----------
        value : T
            The object to append.
        """
        self.items.append(value)
        value._parent = self
        self.invalidate_cache()

    def extend(self, values: Iterable[T]) -> None:
        """
        Extend the group with additional objects.

        Parameters
        ----------
        values : Iterable[T]
            The objects to append.
        """
        self.items.extend(values)
        for value in values:
            value._parent = self
        self.invalidate_cache()

    # Functions for making this a pytree
    # Don't call this on your own
    def tree_flatten(
        self,
    ) -> tuple[tuple[tuple[T, ...], n.NoiseModel, DataTuple | None], None]:
        children = (tuple(self.items), self.noise, self.ldata)
        return children, None

    @classmethod
    def tree_unflatten(
        cls,
        aux_data: None,
        children: tuple[tuple[T, ...], n.NoiseModel, DataTuple | None],
    ) -> Self:
        _ = aux_data
        items, noise, ldata = children
        return cls(list(items), noise, ldata)
