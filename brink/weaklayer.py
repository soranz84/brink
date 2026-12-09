"""Clipping of slip surfaces to weak layers.

Documented rules (Slide2 help, "Weak Layer", read 9 Dec 2026, quoted):

* "A weak layer works to crop or clip the failure surface."
* "When failure surface starts at the ground surface, it continues down into
  the soil, and if it hits a weak layer it will traverse along the weak layer
  until either: 1. It hits the ground surface.  2. It finds the original slip
  surface intersection on its way back to the ground surface.  3. It subducts
  another weak layer with higher elevation"
* "Each weak layer defined in a model is assumed to exist in its entirety.
  Slip surfaces affected by the weak layer are either cut by the entire weak
  layer or, when considering the various cases during automatic case
  generation, not cut at all."
* Weak Layer Handling, "Always snap to highest layer": "Every weak layer that
  touches a given slip surface will clip it.  In the case of multiple weak
  layers, the clipped surface will follow the highest weak layer."
* "Automatic Case Generation": "For a given slip surface and the weak layers
  that it touches, the program will determine all applicable combinations of
  toggling each weak layer on and off and attempt to evaluate the factor of
  safety for each case"; "the combination that yields the lowest factor of
  safety for a given slip surface will be recorded".

How brink reads them (assumptions, not stated in the help):

* The walk starts at the upslope end of the surface (the crest side; the
  mass moves away from it) and goes towards the toe.  At the first point
  where the surface crosses an active layer it turns onto the layer and
  follows it in the same horizontal direction, until (2) the layer meets the
  original surface again (the walk resumes on the surface), or (1) the layer
  ends on the ground surface (the slip surface ends there; the rest of the
  original surface is dropped).  A layer that ends inside the soil without
  either cannot cut the mass "in its entirety": that case has no surface
  (``None``).
* Several layers (rule 3, "Always snap"): the layers are applied one after
  the other from the lowest to the highest (mean elevation), so that a
  higher layer cuts the surface last and the result follows it.
* A layer "touches" a surface when it crosses it or a stretch of the
  surface lies on it.  With automatic case generation every on/off
  combination of the touching layers is a case (at most
  ``MAX_CASE_LAYERS`` layers, as the help limits the option to 20); a layer
  switched off neither clips the surface nor gives its strength to the
  slice bases (``PolylineSurface.weak_active``).
* ``weak_layer_handling`` in a Slide file: 0 = Always snap to highest layer,
  1 = Automatic case generation (1 in the files written by the newer Slide
  versions, whose default is Automatic case generation; assumed, the file
  format is not documented).  The Heuristic option needs Particle Swarm and
  is not implemented.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np

from .geometry import WEAK_LAYER_TOL, PolylineSurface

#: the help refuses Automatic Case Generation with more than 20 layers
MAX_CASE_LAYERS = 20


def _tol(ground) -> float:
    return WEAK_LAYER_TOL * max(1.0, float(np.ptp(ground.surface[:, 0])))


def _seg_cross(p, q, a, b, eps=1e-12):
    """Parameters (t on p-q, u on a-b) of a proper intersection, or None."""
    r, s = q - p, b - a
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) < eps:
        return None
    w = a - p
    t = (w[0] * s[1] - w[1] * s[0]) / den
    u = (w[0] * r[1] - w[1] * r[0]) / den
    if -1e-12 <= t <= 1 + 1e-12 and -1e-12 <= u <= 1 + 1e-12:
        return t, u
    return None


def _arc(P):
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])


def crossings(P: np.ndarray, L: np.ndarray, tol: float) -> list[tuple[float, float, np.ndarray]]:
    """Points where polyline P crosses polyline L, as (arc length along P,
    arc length along L, point), sorted along P.  Stretches where P lies on
    L are not crossings."""
    sP, sL = _arc(P), _arc(L)
    out = []
    for i in range(len(P) - 1):
        for j in range(len(L) - 1):
            h = _seg_cross(P[i], P[i + 1], L[j], L[j + 1])
            if h is None:
                continue
            t, u = h
            x = P[i] + t * (P[i + 1] - P[i])
            out.append((sP[i] + t * (sP[i + 1] - sP[i]), sL[j] + u * (sL[j + 1] - sL[j]), x))
    out.sort(key=lambda v: v[0])
    ded = []
    for v in out:
        if not ded or abs(v[0] - ded[-1][0]) > tol:
            ded.append(v)
    return ded


def touches(P: np.ndarray, layer, tol: float) -> bool:
    """The layer crosses the surface or a stretch of the surface lies on it."""
    d = layer.distance(P[:, 0], P[:, 1]) <= tol
    if np.any(d[:-1] & d[1:]):
        return True
    return bool(crossings(P, layer.points, tol))


def _sub_polyline(L, s0, s1):
    """Points of polyline L from arc length s0 to s1 (either direction)."""
    sL = _arc(L)
    lo, hi = min(s0, s1), max(s0, s1)

    def at(s):
        k = int(np.clip(np.searchsorted(sL, s, side="right") - 1, 0, len(L) - 2))
        u = 0.0 if sL[k + 1] == sL[k] else (s - sL[k]) / (sL[k + 1] - sL[k])
        return L[k] + u * (L[k + 1] - L[k])
    pts = [at(lo)] + [L[k] for k in range(len(L)) if lo < sL[k] < hi] + [at(hi)]
    pts = np.array(pts)
    return pts if s0 <= s1 else pts[::-1]


def clip_one(P: np.ndarray, layer, ground, slide_sign: float) -> np.ndarray | None:
    """The surface P (x increasing) clipped by one layer; P itself if the
    layer does not cross it; None if the layer cannot cut it entirely."""
    tol = _tol(ground)
    L = layer.points
    # walk from the upslope end: the mass moves towards -x for slide_sign -1,
    # so its upslope (start) end is the right one
    W = P[::-1] if slide_sign < 0 else P
    cr = crossings(W, L, tol)
    if not cr:
        return P
    s_in, l_in, x_in = cr[0]
    sL = _arc(L)
    # follow the layer in the walking direction of x
    dirx = -1.0 if slide_sign < 0 else 1.0
    # direction along L that moves in dirx
    k = int(np.clip(np.searchsorted(sL, l_in, side="right") - 1, 0, len(L) - 2))
    seg = L[k + 1] - L[k]
    forward = (seg[0] * dirx) >= 0          # increasing arc length moves with dirx
    # candidates on the layer beyond the entry: the next crossing with W
    nxt = [c for c in cr[1:] if (c[1] > l_in + tol if forward else c[1] < l_in - tol)]
    end_l = sL[-1] if forward else 0.0
    end_pt = L[-1] if forward else L[0]
    W_before = W[_arc(W) < s_in - tol]
    if nxt:
        # rule 2: back on the original surface
        c2 = min(nxt, key=lambda c: abs(c[1] - l_in))
        along = _sub_polyline(L, l_in, c2[1])
        W_after = W[_arc(W) > c2[0] + tol]
        Q = np.vstack([W_before, along, W_after])
    else:
        top = float(ground.y_top(np.array([end_pt[0]]))[0])
        if abs(end_pt[1] - top) > max(tol, 1e-6):
            return None                  # ends inside the soil: cannot cut entirely
        # rule 1: the layer reaches the ground; the surface ends there
        along = _sub_polyline(L, l_in, end_l)
        Q = np.vstack([W_before, along])
    Q = Q[::-1] if slide_sign < 0 else Q
    keep = np.concatenate([[True], np.hypot(*np.diff(Q, axis=0).T) > tol])
    Q = Q[keep]
    if len(Q) < 2 or np.any(np.diff(Q[:, 0]) <= 0):
        return None                      # not a function of x (e.g. a reversed layer)
    return Q


def clip(P: np.ndarray, ground, layers: list[int]) -> np.ndarray | None:
    """Clip P by the given active layers, lowest first (rule 3)."""
    order = sorted(layers, key=lambda k: float(np.mean(ground.weak_layers[k].points[:, 1])))
    Q = P
    for k in order:
        Q = clip_one(Q, ground.weak_layers[k], ground, ground.slide_sign)
        if Q is None:
            return None
    return Q


def cases(surface: PolylineSurface, ground, handling: str = "automatic") -> list[PolylineSurface]:
    """The surfaces to evaluate for one trial surface: one per case.

    Each returned surface carries ``weak_active`` (the indices of the layers
    switched on), which :func:`brink.lem.build_slices` uses for the base
    strength.  Without weak layers: ``[surface]``.
    """
    if not getattr(ground, "weak_layers", None):
        return [surface]
    P = np.asarray(surface.points, float)
    tol = _tol(ground)
    touch = [k for k, wl in enumerate(ground.weak_layers) if touches(P, wl, tol)]
    if not touch:
        s = PolylineSurface(P)
        s.weak_active = ()
        return [s]
    if handling == "snap":
        sets = [tuple(touch)]
    elif handling == "automatic":
        if len(touch) > MAX_CASE_LAYERS:
            raise ValueError(f"{len(touch)} weak layers touch one surface; automatic case "
                             f"generation is limited to {MAX_CASE_LAYERS}")
        sets = [c for r in range(len(touch) + 1) for c in combinations(touch, r)]
    else:
        raise ValueError(f"weak layer handling {handling!r} not implemented")
    out, seen = [], set()
    for act in sets:
        Q = clip(P, ground, list(act))
        if Q is None:
            continue
        key = (act, Q.round(9).tobytes())
        if key in seen:
            continue
        seen.add(key)
        s = PolylineSurface(Q)
        s.weak_active = tuple(act)
        out.append(s)
    return out
