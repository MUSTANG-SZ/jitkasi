"""
Tests for the square-root noise filters (`apply_sqrt`, `has_sqrt`) and the cached `TOD.ldata`.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jitkasi.noise as jn
from jitkasi.tod import TOD

NDET = 8
NSAMP = 257


def _data(seed: int = 0) -> jax.Array:
    """
    Fake detector data: white noise plus a common mode and a red drift, so the SVD noise model
    has detector and time correlations to factor.
    """
    rng = np.random.default_rng(seed)
    common = np.cumsum(rng.normal(size=NSAMP)) * 0.1
    dat = rng.normal(size=(NDET, NSAMP)) + rng.normal(size=(NDET, 1)) * common[None, :]
    return jnp.array(dat)


def _noise_models() -> dict[str, jn.TODNoiseModel]:
    dat = _data()
    return {
        "identity": jn.NoiseI(),
        "white": jn.NoiseWhite.compute(dat),
        "svd": jn.NoiseSmoothedSVD.compute(dat, 10.0),
    }


def _tod(seed: int = 0) -> TOD:
    dat = _data(seed)
    x, y = jnp.meshgrid(jnp.arange(NSAMP) * 1.0, jnp.arange(NDET) * 1.0)
    return TOD(dat, x, y)


@pytest.mark.parametrize("name", ["identity", "white", "svd"])
def test_sqrt_chisq(name):
    # |L r|² is the chi-squared of the full noise model
    noise = _noise_models()[name]
    assert isinstance(noise, jn.TODNoiseModel)
    assert bool(noise.has_sqrt)
    r = _data(1)
    chisq_full = jnp.sum(r * noise.apply_noise(r))
    chisq_sqrt = jnp.sum(noise.apply_sqrt(r) ** 2)
    assert float(chisq_sqrt) == pytest.approx(float(chisq_full), rel=1e-10)


@pytest.mark.parametrize("name", ["identity", "white", "svd"])
def test_sqrt_factors_noise(name):
    # LᵀL is the noise model itself, not just on the diagonal of the chi-squared
    noise = _noise_models()[name]
    r = _data(1)
    lr, vjp = jax.vjp(noise.apply_sqrt, r)
    (ltlr,) = vjp(lr)
    np.testing.assert_allclose(
        ltlr, noise.apply_noise(r), rtol=1e-9, atol=1e-9 * jnp.max(jnp.abs(ltlr))
    )


def test_has_sqrt_negative_weights():
    # A filter with negative weights has no real square root
    noise = jn.NoiseWhite(jnp.array([1.0, -1.0]))
    assert not bool(noise.has_sqrt)


@pytest.mark.parametrize("name", ["identity", "white", "svd"])
def test_has_sqrt_jit(name):
    # `has_sqrt` is a traceable 0-d boolean, like the rest of the noise model
    noise = _noise_models()[name]
    has_sqrt = jax.jit(lambda nm: nm.has_sqrt)(noise)
    assert has_sqrt.shape == ()
    assert has_sqrt.dtype == jnp.bool_
    assert bool(has_sqrt)

    bad = jax.tree_util.tree_map(lambda x: -jnp.abs(x) - 1.0, noise)
    if name != "identity":
        assert not bool(jax.jit(lambda nm: nm.has_sqrt)(bad))


def test_tod_ldata_not_tod_noise():
    # Noise models that are not `TODNoiseModel`s (ie: `NoiseWrapper`) get no `ldata`
    class NoiseNoSqrt:
        def apply_noise(self, dat):
            return dat

    assert not isinstance(NoiseNoSqrt(), jn.TODNoiseModel)
    tod = _tod()
    tod.noise = NoiseNoSqrt()
    tod.compute_ldata()
    assert tod.ldata is None


def test_tod_ldata_from_compute_noise():
    tod = _tod()
    assert tod.ldata is None
    tod.compute_noise(jn.NoiseSmoothedSVD, None, 10.0)
    np.testing.assert_allclose(tod.ldata, tod.noise.apply_sqrt(tod.data))


def test_tod_ldata_reset_on_data():
    tod = _tod()
    tod.compute_noise(jn.NoiseSmoothedSVD, None, 10.0)
    _ = tod.data_filt
    tod.data = tod.data + 1.0
    assert tod.ldata is None
    assert "data_filt" not in tod.__dict__
    tod.compute_ldata()
    np.testing.assert_allclose(tod.ldata, tod.noise.apply_sqrt(tod.data))


def test_tod_ldata_reset_on_noise():
    tod = _tod()
    tod.compute_noise(jn.NoiseSmoothedSVD, None, 10.0)
    tod.noise = jn.NoiseWhite.compute(tod.data)
    assert tod.ldata is None


def test_tod_ldata_without_sqrt():
    # No square root, no `ldata`
    tod = _tod()
    tod.noise = jn.NoiseWhite(-jnp.ones(NDET))
    tod.compute_ldata()
    assert tod.ldata is None


def test_tod_ldata_pytree():
    # `ldata` survives flattening and is usable inside `jit`
    tod = _tod()
    tod.compute_noise(jn.NoiseSmoothedSVD, None, 10.0)
    leaves, treedef = jax.tree_util.tree_flatten(tod)
    tod2 = jax.tree_util.tree_unflatten(treedef, leaves)
    np.testing.assert_array_equal(tod2.ldata, tod.ldata)

    @jax.jit
    def chisq(tod, model):
        return jnp.sum((tod.ldata - tod.noise.apply_sqrt(model)) ** 2)

    model = 0.5 * tod.data
    resid = tod.data - model
    expected = jnp.sum(resid * tod.noise.apply_noise(resid))
    assert float(chisq(tod, model)) == pytest.approx(float(expected), rel=1e-10)
