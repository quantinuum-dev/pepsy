"""Independent references for the dense per-configuration JAX boundary path."""

from dataclasses import replace

import numpy as np
import pytest
import quimb.tensor as qtn

from pepsy.vmc import ContractionConfig, make_peps_batched_amplitude_function, pack_peps_ansatz


def _build(ansatz, *, output="amplitude", **kwargs):
    return make_peps_batched_amplitude_function(
        ansatz,
        contraction=ContractionConfig(method="boundary", chi=4, cutoff=0.,
                                      options={"method": "dm-jacobi"}),
        output=output, **kwargs,
    )


@pytest.mark.parametrize("shape", [(4, 4), (6, 4), (6, 5), (6, 7)])
def test_amplitudes_match_individual_quimb_contractions(shape):
    jax = pytest.importorskip("jax")
    with jax.enable_x64():
        peps = qtn.PEPS.rand(*shape, bond_dim=2, dtype="complex128", seed=27)
        peps.exponent = 1.75
        # Exercise a nontrivial ordering of both site labels and tensor legs.
        peps[1, 2].transpose_(*reversed(peps[1, 2].inds))
        ansatz = pack_peps_ansatz(peps, config_sites=tuple(reversed(tuple(peps.sites))))
        x = np.random.default_rng(7).choice([-1, 1], size=(3, ansatz.n_sites))
        x[2] = x[0]
        reference = make_peps_batched_amplitude_function(
            ansatz, contraction="boundary", chi=4, cutoff=0., jit=False, output="amplitude",
            contraction_opts={"method": "mps", "sequence": ("xmin", "xmax")},
        )
        actual = _build(ansatz)(x)
        np.testing.assert_allclose(actual, reference(x), rtol=1e-9, atol=0)
        np.testing.assert_allclose(actual[0], actual[2], rtol=1e-12)
        if shape == (4, 4):
            mantissa, exponent = _build(ansatz, output="mantissa_exponent")(x)
            np.testing.assert_allclose(mantissa * 10**exponent, actual, rtol=1e-11)
            exact = make_peps_batched_amplitude_function(ansatz, output="amplitude", jit=False)
            np.testing.assert_allclose(actual, exact(x), rtol=1e-10)


def test_compressed_real_and_imaginary_log_derivatives():
    jax = pytest.importorskip("jax")
    with jax.enable_x64():
        ansatz = pack_peps_ansatz(qtn.PEPS.rand(6, 6, bond_dim=2, dtype="complex128", seed=13))
        x = np.random.default_rng(83).choice([-1, 1], size=(2, ansatz.n_sites))
        logpsi = _build(ansatz, output="log")
        reference = make_peps_batched_amplitude_function(
            ansatz, contraction="boundary", chi=4, cutoff=0., jit=False, output="amplitude",
            contraction_opts={"method": "mps", "sequence": ("xmin", "xmax")},
        )
        rng = np.random.default_rng(300)
        direction = jax.tree.map(lambda z: rng.normal(size=z.shape) + 1j*rng.normal(size=z.shape),
                                 ansatz.params)

        def shifted(t):
            return jax.tree.map(lambda z, d: z + t*d, ansatz.params, direction)

        def components(t):
            y = logpsi(x, shifted(t))
            return jax.numpy.stack([y.real, y.imag])

        actual = jax.jit(jax.jacrev(components))(0.)
        h = 1.e-6
        numerical = np.log(reference(x, shifted(h)) / reference(x, shifted(-h))) / (2*h)
        np.testing.assert_allclose(actual, [numerical.real, numerical.imag], rtol=3e-6, atol=2e-7)


def test_tiny_scales_survive_log_output_and_inactive_bonds():
    jax = pytest.importorskip("jax")
    with jax.enable_x64():
        peps = qtn.PEPS.rand(6, 6, bond_dim=2, dtype="complex128", seed=83)
        for neighbor in [(1, 0), (0, 1)]:
            peps.isel_({peps.bond((0, 0), neighbor): slice(0, 1)})
        a = pack_peps_ansatz(peps)
        x = np.ones((1, a.n_sites))
        logpsi = _build(a, output="log")
        y = logpsi(x, jax.tree.map(lambda z: z * 1.e-12, a.params))
        ref = make_peps_batched_amplitude_function(
            a, contraction="boundary", chi=4, jit=False, output="log",
            contraction_opts={"method": "mps", "sequence": ("xmin", "xmax")},
        )
        np.testing.assert_allclose(y, ref(x) + a.n_sites*np.log(1.e-12), atol=1.e-9, rtol=0)


def test_rejects_unsupported_layouts_and_ignored_options():
    jax = pytest.importorskip("jax")
    with jax.enable_x64():
        a = pack_peps_ansatz(qtn.PEPS.rand(6, 6, bond_dim=2, seed=15))
        with pytest.raises(ValueError, match="even height"):
            _build(pack_peps_ansatz(qtn.PEPS.rand(5, 5, bond_dim=2)))
        with pytest.raises(ValueError, match="dense spin"):
            _build(replace(a, uses_flat_symmray=True))
        with pytest.raises(ValueError, match="open nearest-neighbor"):
            _build(pack_peps_ansatz(qtn.PEPS.rand(6, 6, bond_dim=2, cyclic=True)))
        with pytest.raises(ValueError, match="full rectangle"):
            _build(pack_peps_ansatz(qtn.PEPS.rand(6, 6, bond_dim=2), config_sites=a.sites[:-1]))
        with pytest.raises(ValueError, match="jit=True"):
            _build(a, jit=False)
        for change, msg in [({"chi": 3}, "chi=D"), ({"cutoff": .1}, "cutoff=0.0"),
                            ({"sequence": ("ymin",)}, "sequence"), ({"tol": .01}, "options")]:
            with pytest.raises(ValueError, match=msg):
                make_peps_batched_amplitude_function(
                    a, contraction="boundary", chi=change.pop("chi", 4),
                    cutoff=change.pop("cutoff", 0.),
                    contraction_opts={"method": "dm-jacobi", **change},
                )
