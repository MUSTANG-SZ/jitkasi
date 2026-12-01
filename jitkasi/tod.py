from copy import copy, deepcopy
from dataclasses import dataclass, field
from functools import cached_property
from typing import Iterator, Optional

import jax.numpy as jnp
import mpi4jax
from jax import Array
from jax.tree_util import register_pytree_node_class
from mpi4py import MPI
from typing_extensions import Self

from . import noise as n


@register_pytree_node_class
@dataclass
class TOD:
    """
    Class for storing time ordered data.
    This class is a registered pytree so it is JITable with JAX.

    Attributes
    ----------
    data : Array
        The detector data for this TOD.
        This is a child of the pytree.
    x : Array
        The x sky coordinates for this TOD.
        Nominally this should be RA in radians.
        Note that eventually this may become a cached property
        to enable on the fly pointing reconstruction for large expiriments.
        This is a child of the pytree.
    y : Array
        The y sky coordinates for this TOD.
        Nominally this should be Dec in radians.
        Note that eventually this may become a cached property
        to enable on the fly pointing reconstruction for large expiriments.
        This is a child of the pytree.
    noise : TODNoiseModel
        The noise model for this TOD.
        Will be the identity model when no model is initialized.
    meta : dict
        Additional metadata associated with the TOD.
        This is supplied **only** for user convenience and
        should **not** be relied on in any `jitkasi` library code.
        It is intended to be used in user made scripts only.
        This is aux data for the pytree
    ldata : Optional[Array]
        The data with a square root $L$ of the noise model applied, $L d$ with
        `noise.apply_noise` equal to $L^T L$ (see `jitkasi.noise.TODNoiseModel`).
        With it a chi-squared is $|L d - L m|^2$, so only $L$ has to be applied to the model.
        Set by `compute_noise` (or `compute_ldata`) when the noise model has a square root,
        otherwise None.
        Assigning `data` or `noise` resets it to None, so it never goes stale.
        This is a child of the pytree.
    """

    data: Array
    x: Array
    y: Array
    noise: n.TODNoiseModel = field(default_factory=n.NoiseI)
    meta: dict = field(default_factory=dict)
    ldata: Optional[Array] = field(default=None, repr=False)

    def __post_init__(self):
        # Check that all sizes are the same
        shapes = [self.data.shape, self.x.shape, self.y.shape]
        if not (
            all(s[0] == shapes[0][0] for s in shapes)
            and all(s[1] == shapes[0][1] for s in shapes)
        ):
            raise ValueError(
                f"Expected 'data', 'x', and 'y' to have the same shape but got {shapes}."
            )

        # Now make everything jax arrays in case we were given numpy arrays.
        # This is the same data, so don't reset `ldata` like assigning `data` would.
        object.__setattr__(self, "data", jnp.array(self.data))
        self.x = jnp.array(self.x)
        self.y = jnp.array(self.y)

    def __setattr__(self, name: str, value):
        # `data_filt` and `ldata` are only valid for the data and noise they were computed from
        if name in ("data", "noise") and name in self.__dict__:
            self.__dict__.pop("data_filt", None)
            self.__dict__["ldata"] = None
        super().__setattr__(name, value)

    @property
    def shape(self) -> tuple[int, ...]:
        """
        Get the shape of the TOD's data.

        Returns
        -------
        shape : tuple[int, ....]
            The shape of the TOD.
        """
        return self.data.shape

    @property
    def lims(self) -> Array:
        """
        Get the limits of the TODs coordinates.

        Returns
        -------
        lims : Array
            The limits in the order:
            (x min, x max, y min, y max).
        """
        return jnp.array(
            (jnp.min(self.x), jnp.max(self.x), jnp.min(self.y), jnp.max(self.y))
        )

    @cached_property
    def data_filt(self) -> Array:
        """
        Get a copy of the data with the noise model applied.
        This is essentially $N^{-1}d$

        Returns
        -------
        data_filt : Array
            The filtered data.
            If `self.noise` is None then this is just a copy of `self.data`.
        """
        if self.noise is None:
            return jnp.copy(self.data)
        return self.noise.apply_noise(self.data)

    def copy(self, deep: bool = False) -> Self:
        """
        Return of copy of the TOD.
        This will also reset the cache on the copy.

        Parameters
        ----------
        deep : bool, default: False
            If True do a deepcopy so that all contained
            data is also copied. Otherwise a shallow copy is
            made and the new TOD will reference the same arrays.

        Returns
        -------
        copy : TOD
            A copy of this TOD.
        """
        if deep:
            cp = deepcopy(self)
        cp = copy(self)
        cp.__dict__.pop("data_filt", None)
        return cp

    def compute_noise(
        self, noise_class: type[n.TODNoiseModel], data: Optional[Array], *args, **kwargs
    ):
        """
        Compute and set the noise model for this TOD.
        This uses `noise_class.compute(dat=self.data...` to compute the noise.
        Also resets the cache on `data_filt` and computes `ldata`, see `compute_ldata`.

        Parameters
        ----------
        noise_class : type[n.TODNoiseModel]
            The class to use as the noise model.
            Nominally a class from `jitkasi.noise`.
        data : Optional[Array], default: None
            Data to compute the noise model with.
            If None we use `self.data`.
        *args
            Additional arguments to pass to `noise_class.compute`.
            Note that any argunment that is a string that starts with `self` will be evaled.
        *kwargs
            Additional keyword arguments to pass to `noise_class.compute`.
            Note that any argument value that is a string that starts with `self` will be evaled.
        """
        args = [
            eval(arg) if (isinstance(arg, str) and arg[:4] == "self") else arg
            for arg in args
        ]
        kwargs = {
            k: (eval(v) if (isinstance(v, str) and v[:4] == "self") else v)
            for k, v in kwargs.items()
        }
        self.__dict__.pop("data_filt", None)
        if data is None:
            data = self.data
        self.noise = noise_class.compute(data, *args, **kwargs)
        self.compute_ldata()

    def compute_ldata(self):
        """
        Compute and set `ldata`, the data with a square root of the noise model applied.
        It is set to None if the noise model has no square root,
        either because it is not a `jitkasi.noise.TODNoiseModel` (ie: a `NoiseWrapper`)
        or because its `has_sqrt` is False.
        `compute_noise` calls this, so only call it yourself after assigning `data` or `noise`
        directly, which resets `ldata`.
        This needs concrete arrays, so call it outside of `jit`.
        """
        ldata = None
        if isinstance(self.noise, n.TODNoiseModel) and bool(self.noise.has_sqrt):
            ldata = self.noise.apply_sqrt(self.data)
        self.ldata = ldata

    def recompute_noise(self, data: Optional[Array], *args, **kwargs):
        """
        Helper function that wraps `compute_noise` but uses the same class
        as the current instance of `self.noise`.

        Parameters
        ----------
        data : Optional[Array], default: None
            Data to compute the noise model with.
            If None we use `self.data`.
        *args
            Additional arguments to pass to `noise_class.compute`.
        *kwargs
            Additional keyword arguments to pass to `noise_class.compute`.
        """
        noise_class = self.noise.__class__
        self.compute_noise(noise_class, data, *args, **kwargs)

    # Functions for making this a pytree
    # Don't call this on your own
    def tree_flatten(self) -> tuple[tuple, tuple]:
        children = (self.data, self.x, self.y, self.noise, self.ldata)
        aux_data = tuple()

        return (children, aux_data)

    @classmethod
    def tree_unflatten(cls, aux_data, children) -> Self:
        _ = aux_data
        data, x, y, noise, ldata = children
        return cls(data, x, y, noise, ldata=ldata)


@register_pytree_node_class
@dataclass
class TODVec:
    """
    Class to store collections of TODs.
    Eventually this will be responsible for handling most
    collective (and MPI aware) operations on TODs.

    Attributes
    ----------
    tods : list[TOD]
        The TODs that belong to this TODVec.
        Indexing and interating the TODVec operates on this.
    comm : MPI.Intracomm
        The MPI communicator to use.
    """

    tods: list[TOD] = field(default_factory=list)
    comm: MPI.Intracomm = field(default_factory=MPI.COMM_WORLD.Clone)

    @property
    def nsamp(self) -> int:
        nsamp = 0
        for tod in self.tods:
            nsamp += int(jnp.prod(jnp.array(tod.shape), axis=None))
        return nsamp

    @property
    def lims(self) -> Array:
        """
        Get the global limits of all the TODs coordinates.
        Will eventually be MPI aware.

        Returns
        -------
        lims : Array
            The limits in the order:
            (x min, x max, y min, y max).
        """
        all_lims = [tod.lims for tod in self.tods]
        all_lims = jnp.array(all_lims).reshape(-1, 4)
        # Order not important here, no need for tokens
        x0 = mpi4jax.allreduce(jnp.min(all_lims[:, 0]), MPI.MIN, comm=self.comm)
        x1 = mpi4jax.allreduce(jnp.max(all_lims[:, 1]), MPI.MAX, comm=self.comm)
        y0 = mpi4jax.allreduce(jnp.min(all_lims[:, 2]), MPI.MIN, comm=self.comm)
        y1 = mpi4jax.allreduce(jnp.max(all_lims[:, 3]), MPI.MAX, comm=self.comm)
        lims = jnp.array((x0, x1, y0, y1))
        return jnp.ravel(lims)

    def copy(self, deep: bool = False, copy_comm=False) -> Self:
        """
        Return of copy of the TODVec.

        Parameters
        ----------
        deep : bool, default: False
            If True do a deepcopy so that all contained
            TODs are also copied. Otherwise a shallow copy is
            made and the new TODVec will reference the same TODs.

        Returns
        -------
        copy : TODVec
            A copy of this TODVec.
        """
        comm = self.comm
        if copy_comm:
            comm = MPI.COMM_WORLD.Clone()
        if deep:
            tods = deepcopy(self.tods)
        else:
            tods = copy(self.tods)
        return self.__class__(tods, comm)

    # Functions to make this list like
    def __len__(self):
        return len(self.tods)

    def __getitem__(self, key: int) -> TOD:
        if not isinstance(key, int):
            raise TypeError("TODVec is indexed by ints")
        return self.tods[key]

    def __setitem__(self, key: int, value: TOD):
        if not isinstance(key, int):
            raise TypeError("TODVec is indexed by ints")
        if not isinstance(value, TOD):
            raise TypeError("TODVec can only store instances of TOD")

        self.tods[key] = value

    def __delitem__(self, key: int):
        if not isinstance(key, int):
            raise TypeError("TODVec is indexed by ints")
        del self.tods[key]

    def __iter__(self) -> Iterator[TOD]:
        return self.tods.__iter__()

    def __add__(self, other: Self) -> Self:
        if not isinstance(other, TODVec):
            raise TypeError("Can only add other TODVecs to a TODVec")
        new = self.copy()
        new += other
        return new

    def __radd__(self, other: Self) -> Self:
        if not isinstance(other, TODVec):
            raise TypeError("Can only add other TODVecs to a TODVec")
        new = other.copy()
        new += self
        return new

    def __iadd__(self, other: Self):
        if not isinstance(other, TODVec):
            raise TypeError("Can only add other TODVecs to a TODVec")
        self.tods += other.tods
        return self

    def insert(self, key: int, value: TOD):
        if not isinstance(key, int):
            raise TypeError("TODVec is indexed by ints")
        if not isinstance(value, TOD):
            raise TypeError("TODVec can only store instances of TOD")

        self.tods.insert(key, value)

    def append(self, value):
        if not isinstance(value, TOD):
            raise TypeError("TODVec can only store instances of TOD")

        self.tods.append(value)

    # Functions for making this a pytree
    # Don't call this on your own
    def tree_flatten(self) -> tuple[tuple, tuple]:
        children = tuple(self.tods)
        aux_data = (self.comm,)

        return (children, aux_data)

    @classmethod
    def tree_unflatten(cls, aux_data, children) -> Self:
        return cls(list(children), *aux_data)
