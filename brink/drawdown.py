"""Rapid drawdown: multi-stage undrained strengths (30 Nov 2026).

Sources (public)
----------------
* Duncan, J.M., Wright, S.G. and Wong, K.S. (1990). Slope stability during
  rapid drawdown.  Proc. H. Bolton Seed Memorial Symposium, Vol. 2.
* GEO-SLOPE / Seequent, "Stability Modeling with SLOPE/W" (Oct 2022), sec.
  3.15.3 "The Staged Undrained Strength Method" (the stage synopsis and the
  isotropic-consolidation envelope d_{Kc=1}, psi_{Kc=1} below), and the
  GeoStudio example "Rapid Drawdown - Multi-Stage Method".
* Rocscience Slide2 help, "Rapid Drawdown Analysis" and Tutorial 13 (the list
  of methods; materials not marked undrained keep their drained strength).

Stages
------
1. Before drawdown: an ordinary effective-stress analysis with the pore
   pressures and ponded water of the high water level.  On every slice base it
   gives the effective normal stress sigma'_fc = N'/l and the shear stress
   tau_fc = (c' + sigma'_fc tan phi')/F_1: the consolidation stresses.
2. After drawdown: pore pressures and ponded water of the low water level.
   Free-draining materials keep (c', phi').  A base in an undrained material
   gets an undrained strength s_u computed from its consolidation stresses
   and enters as a cohesion with phi = 0 (a total-stress strength):

   * ``ace`` (US Army Corps of Engineers 1970, two stages): the composite of
     the R and effective envelopes, both read at sigma'_fc,
     s_u = min(c_R + sigma'_fc tan phi_R, c' + sigma'_fc tan phi').
   * ``dww`` / ``lk`` (Duncan, Wright & Wong 1990; Lowe & Karafiath 1960):
     interpolation in the consolidation stress ratio K_c between the
     isotropic-consolidation envelope (K_c = 1) and the effective envelope
     (K_c = K_f), see :func:`dww_strength`.
3. ``dww`` only: on every undrained base the drained strength at the stage-2
   effective normal stress, c' + sigma'_2 tan phi', is compared with s_u; where
   it is lower, the base takes its drained strength and the analysis is run
   again.  Its F is the result.  (``lk`` stops after stage 2.)

Each limit-equilibrium method runs its own stages: the consolidation stresses
of a method's result are its own base normals.

Assumptions (made visible, not from the sources above)
------------------------------------------------------
* sigma'_fc < 0 (a tensile stage-1 base) is taken as 0.
* DWW/LK: K_c is limited to [1, K_f]; where K_f is not defined (sigma'_fc <=
  c' cos phi', or phi' = 0), the lower of the two envelope strengths is used.
  Where the isotropic envelope lies above the effective one the interpolation
  is still used (stage 3 then applies the drained limit).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

#: Slide file key ``advanced_options_rdd_method`` (section of the model
#: settings).  The codes agree with every drawdown model in the verification
#: set and its manual chapter (#95 and #97_1/#98_1/#99_1: Army Corps 2-stage;
#: #96 and #97_3: Duncan-Wright-Wong; #97_2: Lowe-Karafiath; #100: B-bar).
RDD_METHODS = {0: "dww", 1: "ace", 2: "lk", 3: "bbar"}
RDD_NAMES = {"dww": "Duncan, Wright and Wong (1990) 3-stage",
             "ace": "Army Corps of Engineers (1970) 2-stage",
             "lk": "Lowe and Karafiath (1960)",
             "bbar": "B-bar (effective stress)"}


@dataclass
class DrawdownMaterial:
    undrained: bool
    c: float
    phi: float
    cR: float = 0.0
    phiR: float = 0.0
    envelope_type: int = 0      # rd_type 0: Total Stress R (cR, phiR)
    bbar: float = 0.0


@dataclass
class DrawdownSpec:
    method: str                          # ace | dww | lk | bbar
    interpolation: int                   # 0: Duncan, Wright, Wong (1990)
    line: list[int]                      # drawdown line vertex ids
    materials: dict[str, DrawdownMaterial]


def _setting(model, key: str) -> str | None:
    for sec in model.raw_sections.values():
        for ln in sec:
            m = re.match(rf"\s*{key}:\s*(\S+)", ln)
            if m:
                return m.group(1)
    return None


def read_drawdown(model) -> DrawdownSpec | None:
    """The model's rapid-drawdown definition, or None if no material is marked
    undrained for drawdown."""
    mats = {}
    for name, m in model.materials.items():
        d = m.raw
        mats[name] = DrawdownMaterial(
            undrained=float(d.get("rd_undrained", 0) or 0) > 0,
            c=m.c, phi=m.phi,
            cR=float(d.get("rd_cr", 0) or 0), phiR=float(d.get("rd_phir", 0) or 0),
            envelope_type=int(float(d.get("rd_type", 0) or 0)),
            bbar=float(d.get("bbar", 0) or 0))
    if not any(v.undrained for v in mats.values()):
        return None
    code = _setting(model, "advanced_options_rdd_method")
    method = RDD_METHODS.get(int(code), "unknown") if code is not None else "unknown"
    interp = _setting(model, "rdd_interpolation_method")
    line: list[int] = []
    for ln in model.raw_sections.get("drawdown line", []):
        m = re.search(r"vertices:\s*\[([^\]]+)\]", ln)
        if m:
            line = [int(v) for v in m.group(1).split(",")]
            break
    return DrawdownSpec(method, int(interp) if interp is not None else 0, line, mats)


def ace_strength(sig_fc, c, phi, cR, phiR) -> np.ndarray:
    """Army Corps of Engineers (1970): composite of the R and the effective
    envelopes at the effective consolidation normal stress sigma'_fc."""
    s = np.maximum(np.asarray(sig_fc, dtype=float), 0.0)
    r = cR + s * math.tan(math.radians(phiR))
    e = c + s * math.tan(math.radians(phi))
    return np.minimum(r, e)


def dww_strength(sig_fc, tau_fc, c, phi, cR, phiR) -> np.ndarray:
    """Undrained strength by interpolation in K_c (Duncan, Wright & Wong 1990).

    Isotropic consolidation (K_c = 1), from the R envelope (SLOPE/W sec.
    3.15.3; also from the Mohr circle with sigma_3 = sigma'_3c tangent to the
    R envelope, the strength on the failure plane being cos(phi') times the
    circle's radius)::

        tau_1 = d + sigma'_fc tan(psi),
        d = c_R cos(phi_R) cos(phi') / (1 - sin(phi_R)),
        tan(psi) = sin(phi_R) cos(phi') / (1 - sin(phi_R)).

    Anisotropic consolidation at failure (K_c = K_f): the effective envelope,
    tau_f = c' + sigma'_fc tan(phi').  The consolidation stress ratio from the
    stresses on the failure plane (Mohr circle tangent at the failure angle)::

        K_c = (s + t (1 + sin phi')/cos phi') / (s - t (1 - sin phi')/cos phi'),
        K_f = (s + c' cos phi')(1 + sin phi') / ((s - c' cos phi')(1 - sin phi')),

    with s = sigma'_fc, t = tau_fc;  then
    tau_ff = ((K_f - K_c) tau_1 + (K_c - 1) tau_f) / (K_f - 1).
    """
    s = np.maximum(np.atleast_1d(np.asarray(sig_fc, dtype=float)), 0.0)
    t = np.atleast_1d(np.asarray(tau_fc, dtype=float))
    sp, cp = math.sin(math.radians(phi)), math.cos(math.radians(phi))
    sR, cRr = math.sin(math.radians(phiR)), math.cos(math.radians(phiR))
    tau1 = cR * cRr * cp / (1.0 - sR) + s * (sR * cp / (1.0 - sR))
    tauf = c + s * math.tan(math.radians(phi))
    lower = np.minimum(tau1, tauf)
    out = lower.copy()
    if sp <= 0.0:
        return out
    with np.errstate(divide="ignore", invalid="ignore"):
        kf_den = (s - c * cp) * (1.0 - sp)
        Kf = (s + c * cp) * (1.0 + sp) / kf_den
        kc_den = s - t * (1.0 - sp) / cp
        Kc = (s + t * (1.0 + sp) / cp) / kc_den
    # (Until 30 Nov 2026, the same day, the interpolation was also skipped
    # where the K_c = 1 envelope lies above the effective one, taking the
    # lower; with c' = 0 that is most of #096's slip surface and gave 1.256
    # against 1.443.  The drained limit is stage 3's job, not stage 2's.)
    ok = (kf_den > 0.0) & np.isfinite(Kf) & (Kf > 1.0)
    Kc = np.where((kc_den > 0.0) & np.isfinite(Kc), Kc, Kf)   # at/over failure: K_f
    Kc = np.clip(Kc, 1.0, np.where(ok, Kf, 1.0))
    interp = ((Kf - Kc) * tau1 + (Kc - 1.0) * tauf) / (Kf - 1.0)
    out[ok] = interp[ok]
    return out


def stage2_strengths(spec: DrawdownSpec, mat_names, sig_fc, tau_fc):
    """Undrained strength per slice (NaN where the base is in a free-draining
    material)."""
    su = np.full(len(mat_names), np.nan)
    for i, nm in enumerate(mat_names):
        m = spec.materials.get(nm)
        if m is None or not m.undrained:
            continue
        if spec.method == "ace":
            su[i] = ace_strength(sig_fc[i], m.c, m.phi, m.cR, m.phiR)
        elif spec.method in ("dww", "lk"):
            su[i] = dww_strength(sig_fc[i], tau_fc[i], m.c, m.phi, m.cR, m.phiR)[0]
        else:
            raise ValueError(f"drawdown method {spec.method!r} has no undrained stage")
    return su


def bbar_pore_pressure(spec: DrawdownSpec, ground_before, ground_after, sl,
                       u_before: np.ndarray) -> np.ndarray:
    """Pore pressure after drawdown by the B-bar method (Slide2 help, Rapid
    Drawdown Analysis, as transcribed by the project owner on 30 Nov 2026):

        delta_sigma_v = (weight of removed water) / (slice width)
        delta_u = B * delta_sigma_v
        u = u_predrawdown - delta_u

    on the bases in undrained materials with a B value; the removed water over
    a slice is the column between the initial water level and the higher of
    the final level and the slice top (at the slice centre), so
    delta_sigma_v = gamma_w * max(0, y_initial - max(y_final, y_top)).  With
    no drawdown line the drawdown is complete (y_final = -inf).  Other
    materials take the after-drawdown pore pressure."""
    idx = ground_before.material_at(sl.x_mid, sl.y_base)
    names = [ground_before.regions[k].material.name if k >= 0 else "" for k in idx]
    y0 = ground_before.y_water(sl.x_mid)
    yf = ground_after.y_water(sl.x_mid) if ground_after is not None else np.full(sl.n_slices, -np.inf)
    removed = np.maximum(0.0, y0 - np.maximum(yf, sl.y_top))
    u = np.asarray(sl.pore, dtype=float).copy()
    for i, nm in enumerate(names):
        m = spec.materials.get(nm)
        if m is not None and m.undrained and m.bbar > 0.0:
            u[i] = u_before[i] - m.bbar * ground_before.gamma_w * removed[i]
    return u


# ---------------------------------------------------------------------------
# stage driver
# ---------------------------------------------------------------------------
FORCE_METHODS = ("corps1", "corps2", "lowe_karafiath")


def solver_for(method: str, circle, ground=None, corps1_angle: float | None = None):
    """``solve(slices, loads) -> Solution`` for one limit-equilibrium method;
    ``circle`` is the surface (with its moment point for the moment methods)."""
    from . import lem

    if method == "bishop":
        return lambda s, ld: lem.bishop_solve(s, loads=ld, circle=circle)
    if method == "fellenius":
        return lambda s, ld: lem.fellenius_solve(s, loads=ld, circle=circle)
    if method in ("spencer", "gle"):
        kind = "constant" if method == "spencer" else "half_sine"
        return lambda s, ld: lem.morgenstern_price_solve(s, kind, loads=ld, circle=circle)
    if method == "janbu":
        return lambda s, ld: lem.janbu_corrected_solve(s, circle, loads=ld)
    if method in FORCE_METHODS:
        def solve(s, ld):
            return lem.force_inclination_solve(
                s, lem.interslice_inclinations(method, s, circle, ground, corps1_angle),
                loads=ld,
                circle=circle)
        return solve
    raise ValueError(f"unknown method {method!r}")


def staged_analysis(spec: DrawdownSpec, ground_before, ground_after, surface, interval,
                    method: str, n_slices: int, loads=None, moment_surface=None,
                    align_boundaries: bool = True,
                    corps1_angle: float | None = None) -> dict:
    """Run the stages of ``spec.method`` with one limit-equilibrium method on
    one slip surface.  ``loads``: external point loads (ponded water is added
    per stage from that stage's ground).  Returns the stage factors of safety,
    the final ``F`` (NaN with a ``status`` if a stage fails) and per-slice
    data for checking."""
    from dataclasses import replace

    from . import lem

    ms = moment_surface if moment_surface is not None else surface
    # each stage with its own ground: the inclination rules of Corps #2 and
    # Lowe-Karafiath read the slice top, which under water is the water level
    # of that stage (30 Nov 2026)
    solve = solver_for(method, ms, ground_before, corps1_angle)
    solve_after = solver_for(method, ms, ground_after, corps1_angle)
    sl1 = lem.build_slices(ground_before, surface, n_slices=n_slices, interval=interval,
                           align_boundaries=align_boundaries)
    sl2 = lem.build_slices(ground_after, surface, n_slices=n_slices, interval=interval,
                           align_boundaries=align_boundaries)
    if sl1 is None or sl2 is None:
        return {"F": float("nan"), "status": "no_slices"}
    if sl1.n_slices != sl2.n_slices or not np.allclose(sl1.x_mid, sl2.x_mid, rtol=0, atol=1e-9):
        return {"F": float("nan"), "status": "stage_slices_differ"}
    ext = list(loads or [])
    ld1 = (ext + lem.ponded_loads(ground_before, sl1, surface)) or None
    ld2 = (ext + lem.ponded_loads(ground_after, sl2, surface)) or None
    out: dict = {"method": method, "drawdown": spec.method}
    if spec.method == "bbar":
        # one effective-stress analysis after drawdown, with the pore
        # pressures of the undrained materials from the B-bar rule
        u = bbar_pore_pressure(spec, ground_before, ground_after, sl2, sl1.pore)
        s = solve_after(replace(sl2, pore=u), ld2)
        out.update(F=s.F, status="converged" if s.ok else s.status.value,
                   warnings=list(s.warnings), n_slices=sl2.n_slices, solution=s)
        return out
    s1 = solve(sl1, ld1)
    out["F1"] = s1.F
    if not s1.ok or s1.normals is None:
        out.update(F=float("nan"), status=f"stage1_{s1.status.value}")
        return out
    l = sl1.dl
    sig = np.asarray(s1.normals, dtype=float) / l
    tau = (sl1.cohesion + sig * sl1.tan_phi) / s1.F
    idx = ground_before.material_at(sl1.x_mid, sl1.y_base)
    names = [ground_before.regions[k].material.name if k >= 0 else "" for k in idx]
    su = stage2_strengths(spec, names, sig, tau)
    und = np.isfinite(su)
    out.update(sigma_fc=sig, tau_fc=tau, s_u=su, undrained=und)
    sl2u = replace(sl2, cohesion=np.where(und, su, sl2.cohesion),
                   tan_phi=np.where(und, 0.0, sl2.tan_phi))
    s2 = solve_after(sl2u, ld2)
    out["F2"] = s2.F
    if not s2.ok:
        out.update(F=float("nan"), status=f"stage2_{s2.status.value}")
        return out
    final = s2
    if spec.method == "dww":
        sig2 = np.asarray(s2.normals, dtype=float) / sl2.dl
        sd = sl2.cohesion + np.maximum(sig2, 0.0) * sl2.tan_phi
        swap = und & (sd < su)
        out["stage3_drained_slices"] = int(np.count_nonzero(swap))
        out["stage3_swap"] = swap
        out["sigma_2"] = sig2
        if np.any(swap):
            sl3 = replace(sl2u, cohesion=np.where(swap, sl2.cohesion, sl2u.cohesion),
                          tan_phi=np.where(swap, sl2.tan_phi, sl2u.tan_phi))
            final = solve_after(sl3, ld2)
            out["F3"] = final.F
            if not final.ok:
                out.update(F=float("nan"), status=f"stage3_{final.status.value}")
                return out
    out.update(F=final.F, status="converged", warnings=list(final.warnings),
               n_slices=sl2.n_slices, solution=final)
    return out
