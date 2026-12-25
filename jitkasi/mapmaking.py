"""
Core mapmaking functions for TODs and solutions.
"""

from functools import partial
from typing import Optional, TypeAlias

import jax.numpy as jnp
from jax import jit, lax
from jaxtyping import Array, Float

from .solutions import SolutionSet
from .tod import TODVec

Scalar: TypeAlias = Float[Array, ""]
TODData: TypeAlias = tuple[tuple[Array, ...], ...]
PCGState: TypeAlias = tuple[
    TODVec, SolutionSet, SolutionSet, SolutionSet, SolutionSet, SolutionSet, Scalar
]


@jit
def make_lhs(solutionset: SolutionSet, todvec: TODVec) -> SolutionSet:
    r"""
    Make the left-hand side of the mapmaker equation: $P^T N^{-1} P m$.
    Projection, noise filtering, and backprojection are performed
    one group at a time to avoid storing intermediate TODVecs.

    Parameters
    ----------
    solutionset : SolutionSet
        Current mapmaking vector. Not modified in place.
    todvec : TODVec
        TODs providing pointing and noise information.

    Returns
    -------
    lhs : SolutionSet
        The result of applying $P^T N^{-1} P$ to `solutionset`.
    """
    projected = solutionset.to_tods(todvec)
    return solutionset.from_tods(projected, use_filt=True)


@jit
def make_rhs(solutionset: SolutionSet, todvec: TODVec) -> SolutionSet:
    r"""
    Make the right-hand side of the mapmaker equation: $P^T N^{-1} d$.

    Parameters
    ----------
    solutionset : SolutionSet
        Solution templates defining the unknowns.
    todvec : TODVec
        TODs containing the observed data and noise models.

    Returns
    -------
    rhs : SolutionSet
        The noise-weighted data projected into solution space.
    """
    result = todvec.copy()
    for source, target in zip(todvec, result):
        filtered = source.data_filt
        for tod, values in zip(target, filtered):
            tod.data = values
        target.invalidate_cache()
    return solutionset.from_tods(result, use_filt=False)


def _pcg_step(step: int, pars: PCGState) -> PCGState:
    r"""
    Perform one preconditioned conjugate-gradient iteration.
    The system solved is $Ax=b$, where $A=P^T N^{-1}P$ is assumed to be
    symmetric positive definite. The preconditioner approximates $A^{-1}$.

    Parameters
    ----------
    step : int
        Iteration index. Unused, required by `lax.fori_loop`.
    pars : PCGState
        TODs, preconditioner, search direction, solution, residual,
        preconditioned residual, and their inner product.

    Returns
    -------
    pars : PCGState
        The updated PCG state.
    """
    _ = step
    todvec, precon, p, x, r, z, rz = pars
    Ap = make_lhs(p, todvec)
    pAp = p @ Ap
    alpha = rz / pAp
    x = x + alpha * p
    r = r - alpha * Ap
    z = precon * r
    rz_new = r @ z
    beta = rz_new / rz
    p = z + beta * p
    return todvec, precon, p, x, r, z, rz_new


def cast_inputs(
    ssets: tuple[SolutionSet, ...], dtype: Optional[jnp.dtype] = None
) -> tuple[SolutionSet, ...]:
    """
    Cast SolutionSet data to a common floating point dtype.

    Parameters
    ----------
    ssets : tuple[SolutionSet, ...]
        Solution sets to cast.
    dtype : jnp.dtype, Optional, default: None
        Target dtype.
        If None, use the highest precision among all solution data arrays.

    Returns
    -------
    result : tuple[SolutionSet, ...]
        Copies with all solution data cast to the common dtype.
    """
    if dtype is None:
        dtype = jnp.result_type(
            *(sol.data for sset in ssets for group in sset for sol in group)
        )

    result = []
    for sset in ssets:
        out = sset.copy()
        for group in out:
            for sol in group:
                sol.data = sol.data.astype(dtype)
        result.append(out)

    return tuple(result)


@partial(jit, static_argnames=("maxiter",))
def run_pcg(
    rhs: SolutionSet,
    todvec: TODVec,
    x0: SolutionSet,
    precon: SolutionSet,
    maxiter: int = 100,
) -> SolutionSet:
    r"""
    Solve the mapmaking system using preconditioned conjugate gradients.
    The system we are solving is:

    $$
    P^T N^{-1} P m = P^T N^{-1} d
    $$

    Parameters
    ----------
    rhs : SolutionSet
        Right-hand side, $P^T N^{-1}d$.
    todvec : TODVec
        TODs providing pointing, data, and noise information.
    x0 : SolutionSet
        Initial solution estimate.
    precon : SolutionSet
        Approximation to the inverse system operator. Applied as
        `precon * residual`.
    maxiter : int, default: 100
        Maximum number of iterations.

    Returns
    -------
    x : SolutionSet
        Approximate solution after `maxiter` iterations.
    """
    if maxiter < 0:
        raise ValueError("maxiter must be non-negative.")
    lhs = make_lhs(x0, todvec)
    r = rhs - lhs
    z = precon * r
    p = z.copy()
    rz = r @ z
    x = x0.copy()
    carry: PCGState = (todvec, precon, p, x, r, z, rz)
    carry = lax.fori_loop(0, maxiter, _pcg_step, carry)
    _, _, _, x, _, _, _ = carry
    return x
