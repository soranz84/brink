"""Rapid drawdown: undrained strengths and staged analyses (30 Nov 2026)."""
import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest

from slidevibes import drawdown as dd

MODELS = Path(__file__).resolve().parents[2] / "Slope Stability Verification"


def test_ace_composite_envelope():
    s = np.array([0.0, 1000.0, 5000.0, 10000.0])
    got = dd.ace_strength(s, 0.0, 30.0, 1200.0, 16.0)
    want = np.minimum(1200 + s * math.tan(math.radians(16)), s * math.tan(math.radians(30)))
    np.testing.assert_allclose(got, want)


def test_isotropic_envelope_from_mohr_circle():
    """d and psi of the K_c = 1 envelope: the strength on the failure plane of
    the circle with sigma_3 = sigma'_3c tangent to the R envelope."""
    c, phi, cR, phiR = 100.0, 32.0, 650.0, 13.0
    for s3 in (200.0, 1500.0, 6000.0):
        sR = math.sin(math.radians(phiR))
        r = (cR * math.cos(math.radians(phiR)) + s3 * sR) / (1 - sR)   # radius
        tau_ff = r * math.cos(math.radians(phi))
        # K_c = 1: tau_fc = 0, so the interpolation returns tau_1 exactly
        got = dd.dww_strength(s3, 0.0, c, phi, cR, phiR)[0]
        assert got == pytest.approx(tau_ff, rel=1e-12)


def test_dww_at_kf_is_effective_envelope():
    c, phi = 100.0, 32.0
    s = np.array([800.0, 3000.0])
    tau_f = c + s * math.tan(math.radians(phi))
    got = dd.dww_strength(s, tau_f, c, phi, 650.0, 13.0)        # consolidated at failure
    np.testing.assert_allclose(got, tau_f, rtol=1e-12)


def _run(n):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verification"))
    import run_slim_batch as rb
    p = MODELS / f"slope stability #{n}.slim"
    if not p.exists():
        pytest.skip("verification models not available")
    return rb.analyse(str(p))


def test_096_dww_three_stage_against_slide():
    """#096 (USACE benchmark, circle (169.5, 210), R 209.9): Bishop with the
    Duncan-Wright-Wong 3-stage procedure, Slide 1.443 (manual Table 96.2)."""
    o = _run("096")
    assert o["status"] == "ok"
    assert o["best"]["values"]["bishop"] == pytest.approx(1.443, rel=0.005)


def test_095_corps_two_stage():
    """#095: Corps 2-stage with Corps of Engineers #1 and the interslice angle
    given in the model (corpeng_check: 1, corpeng_val: 19.4 deg; Slide's
    solved file applies X/E = tan 19.4 on every boundary).  Slide 1.347."""
    o = _run("095")
    assert o["best"]["values"]["corps1"] == pytest.approx(1.347, rel=0.005)


def test_bbar_pore_pressure_rule():
    """B-bar (Slide2 help as transcribed): u = u_pre - B gamma_w * depth of
    water removed above the slice; B = 1 under the slope face above the final
    level gives u = gamma_w (y_top - y_base)."""
    from types import SimpleNamespace
    from slidevibes.geometry import Ground, Material, Region
    P = np.array([[0, 0], [60, 0], [60, 30], [0, 30]], float)
    S = np.array([[0.0, 0.0], [30.0, 15.0], [60.0, 30.0]])
    gb = Ground(surface=S, regions=[Region(Material("clay", 18.0, 5.0, 30.0), P)], base_y=0.0,
                phreatic=np.array([[0.0, 30.0], [60.0, 30.0]]))
    ga = Ground(surface=S, regions=[Region(Material("clay", 18.0, 5.0, 30.0), P)], base_y=0.0,
                phreatic=np.array([[0.0, 10.0], [60.0, 10.0]]))
    spec = dd.DrawdownSpec("bbar", 0, [1, 2], {"clay": dd.DrawdownMaterial(True, 5.0, 30.0, bbar=1.0)})
    sl = SimpleNamespace(x_mid=np.array([10.0, 40.0]), y_base=np.array([1.0, 12.0]),
                         y_top=np.array([5.0, 20.0]), n_slices=2,
                         pore=np.array([9.81 * 9.0, 0.0]))
    u_pre = 9.81 * (30.0 - sl.y_base)
    u = dd.bbar_pore_pressure(spec, gb, ga, sl, u_pre)
    # slice 1: top 5 below the final level 10: removed 30 - 10 -> hydrostatic from 10
    # slice 2: top 20 above the final level: removed 30 - 20 -> gamma_w (20 - 12)
    np.testing.assert_allclose(u, [9.81 * (10.0 - 1.0), 9.81 * (20.0 - 12.0)])


def test_101_bbar_against_slide():
    """#101 (Morgenstern 1963, drawdown 100 -> 50 ft, B = 1): Slide 1.417."""
    o = _run("101")
    assert o["best"]["values"]["bishop"] == pytest.approx(1.417, rel=0.005)
