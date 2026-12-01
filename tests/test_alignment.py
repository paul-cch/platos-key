"""Unit tests for Procrustes alignment and identifiable-subspace decomposition."""
import numpy as np

from platos_key.alignment import fit, fit_analyzed
from platos_key.valence_stimuli import verify_disjoint


def test_fit_analyzed_recovers_supported_subspace_and_orthogonal_split():
    rng = np.random.default_rng(7)
    n, d_src, d_tgt = 24, 64, 80  # n < d_src < d_tgt (underdetermined regime)
    # Build an orthonormal ground-truth partial isometry Q (d_src x d_tgt) and scale.
    q, _ = np.linalg.qr(rng.normal(size=(d_tgt, d_src)))
    q_true = q.T  # (d_src, d_tgt), q_true @ q_true.T == I_d_src
    scale_true = 2.5

    x = rng.normal(size=(n, d_src)) + 3.0
    y = (x - x.mean(0)) @ (scale_true * q_true) - 1.5

    res = fit_analyzed(x, y)
    base = fit(x, y)

    # Identifiable rank is at most n - 1 after centering.
    assert res.rank == n - 1
    assert np.allclose(res.full.rotation, base.rotation, atol=1e-10)
    assert np.isclose(res.full.scale, scale_true, rtol=1e-10)
    assert np.allclose(res.full.rotation, res.supported.rotation + res.nullspace.rotation, atol=1e-12)

    # Check exact orthogonality of supported and nullspace images for an arbitrary donor vector.
    d = rng.normal(size=d_src)
    v_full = res.full.displacement(d)
    v_supp = res.supported.displacement(d)
    v_null = res.nullspace.displacement(d)
    assert np.allclose(v_full, v_supp + v_null, atol=1e-10)
    assert np.isclose(v_supp @ v_null, 0.0, atol=1e-9)

    diag = res.vector_diagnostics(d, native_target_vec=scale_true * (d @ q_true))
    assert np.isclose(diag["pinned_energy_fraction"] + diag["nullspace_energy_fraction"], 1.0, atol=1e-12)
    assert np.isclose(diag["pinned_energy_fraction"], diag["source_span_energy_fraction"], atol=1e-9)

    # For a donor vector strictly inside the centered anchor span, supported recovery is exact.
    d_in = x[0] - x[1]
    diag_in = res.vector_diagnostics(d_in, native_target_vec=scale_true * (d_in @ q_true))
    assert diag_in["pinned_energy_fraction"] > 0.999999
    assert diag_in["cosine_supported"] > 0.999999
    assert diag_in["cosine_full"] > 0.999999

    # For a donor vector strictly orthogonal to the centered anchor span, pinned energy is 0.
    _, _, vt_x = np.linalg.svd(x - x.mean(0), full_matrices=True)
    d_orth = vt_x[-1]
    diag_orth = res.vector_diagnostics(d_orth, native_target_vec=scale_true * (d_orth @ q_true))
    assert diag_orth["pinned_energy_fraction"] < 1e-12
    assert diag_orth["nullspace_energy_fraction"] > 1.0 - 1e-12


def test_stimuli_disjoint():
    counts = verify_disjoint()
    assert counts == {"cal_tune": 16, "cal_gate": 24, "val": 40, "test": 240}
