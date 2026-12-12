"""
Core mapmaking functions for TODs and solutions.
"""

from functools import partial
from typing import TypeAlias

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
    lhs = solutionset.copy()
    for group in lhs:
        for solution in group:
            solution.data = jnp.zeros_like(solution.data)
    for tod_group in todvec:
        projected = tuple(jnp.zeros_like(tod.data) for tod in tod_group)
        for sol_group in solutionset:
            for solution in sol_group:
                tmp = solution.to_tods(tod_group)
                projected = tuple(dat + tod.data for dat, tod in zip(projected, tmp))
        filtered = tod_group.apply_noise(projected)
        filtered_group = tod_group.copy()
        filtered_group.items = [tod.copy() for tod in tod_group]
        for tod, data in zip(filtered_group, filtered):
            tod.data = data
        filtered_group.invalidate_cache()
        for out_group, sol_group in zip(lhs, solutionset):
            for out_sol, solution in zip(out_group, sol_group):
                tmp = solution.from_tods(filtered_group, use_filt=False)
                out_sol.data = out_sol.data + tmp.data
    return lhs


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
