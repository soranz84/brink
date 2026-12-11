"""Particle swarm search for non-circular slip surfaces.

What the Slide2 help documents ("Particle Swarm Search", read 10 Dec 2026;
the update equations there are images and were not readable):

* each particle is a candidate slip surface; the swarm starts from random
  surfaces within the search scope and is updated for a finite number of
  iterations (model file: ``numparticles``, default 50; ``maxiterations``);
* "One (unimodal)": a particle is guided by the best surface found by any
  particle and by the best it has found itself;
* "Multiple (multimodal)": a particle is guided by its two nearest neighbours;
  similar surfaces are filtered by a radius (default 10%);
* "Use enhanced PSO algorithm" (default on): in every iteration a portion of
  the particles with the highest factors of safety is relocated at random;
* Surface Altering optimisation is recommended after the search.

Everything else is brink's own and is stated here (no Slide behaviour copied):

* Encoding.  A particle is a point of the unit cube [0, 1]^n with
  n = ``n_vertices``.  The first two coordinates place the two ends of the
  surface on the ground surface within the Slope Limits (one set: the left end
  anywhere in it, the right end between the left end and the limit; two sets:
  one end in each).  The inner vertices are free in x: n - 1 further
  coordinates are the relative widths of the segments (``W_MIN`` + z, so the
  widest segment is at most 11 times the narrowest).  (Until 10 Dec 2026 they
  were equally spaced in x, ``free_x=False``; on #105 that kept the swarm from
  the shape of Slide's best swarm surfaces, whose inner vertices are spaced
  irregularly, and the local optimisation from Slide's best 8-vertex surface
  reaches Bishop 0.962, from brink's 0.986.)  Without the Convex Surfaces Only option, the other n - 2 coordinates
  are the depths of the inner vertices as fractions of the height between the
  ground and the bottom of the model.  With it, they are the increments of the
  segment slopes from left to right (non-negative, so every decoded surface is
  convex); the first slope follows from the condition that the surface closes
  on its right end.  A decoded surface with a vertex above the ground or below
  the model bottom has no factor of safety (an infeasible particle).
* Update.  The constriction form of Clerc & Kennedy (2002), chi = 0.7298,
  c1 = c2 = 2.05, velocities limited to 0.5 of the cube, positions kept in the
  cube by reflection.
* Initial swarm.  ``n_init`` random particles (the model's ``nsurf``; its
  meaning is not documented, question 48) are evaluated and the
  ``n_particles`` feasible ones with the lowest factor of safety start the
  swarm.
* Multimodal guide.  The social term uses the better personal best of the
  particle's two nearest neighbours (distance between current positions).
* Enhanced relocation.  After every iteration the ``relocate`` fraction
  (0.1) of the particles with the highest current factor of safety (or no
  factor of safety) is moved to random positions, keeping their personal
  bests.
* Stopping.  ``max_iter`` iterations, or ``stall`` iterations (100) without a
  relative improvement of the best factor of safety above ``ftol`` (1e-4).

References: Kennedy & Eberhart (1995), Particle swarm optimization, Proc.
IEEE ICNN 4:1942; Clerc & Kennedy (2002), IEEE Trans. Evol. Comput. 6:58;
Cheng, Li, Chi & Wei (2007), Comput. Geotech. 34:92 (particle swarm for
non-circular slip surfaces, the reference of the method in slope stability).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import PolylineSurface

CHI, C1, C2 = 0.7298, 2.05, 2.05
VMAX = 0.5
#: largest slope (tan) of a segment of a convex surface at either end
TAN_MAX = float(np.tan(np.radians(80.0)))


@dataclass
class PsoSpec:
    n_vertices: int = 8
    n_particles: int = 50
    max_iter: int = 500
    n_init: int = 1000
    convex: bool = False
    unimodal: bool = True
    optimize: bool = True
    relocate: float = 0.1
    stall: int = 100
    ftol: float = 1e-4
    #: inner vertices free in x (10 Dec 2026); False: equally spaced in x
    free_x: bool = True

    @property
    def dim(self) -> int:
        """Coordinates of a particle: 2 ends, n - 2 depths or slope
        increments and, with ``free_x``, n - 1 segment widths."""
        n = self.n_vertices
        return n + (n - 1 if self.free_x else 0)

    @property
    def samples(self) -> int:          # interface of the block/path specs
        return self.n_particles


def read_pso_search(model) -> PsoSpec:
    """The ``pso search`` section of a Slide model file."""
    kv = {}
    for line in model.raw_sections.get("pso search", []):
        if ":" in line:
            k, v = line.split(":", 1)
            kv[k.strip()] = v.strip()

    def num(k, d):
        try:
            return int(float(kv.get(k, d)))
        except ValueError:
            return d
    return PsoSpec(n_vertices=max(3, num("nvertices", 8)), n_particles=max(2, num("numparticles", 50)),
                   max_iter=max(1, num("maxiterations", 500)), n_init=max(0, num("nsurf", 1000)),
                   convex=kv.get("convex", "0") == "1", unimodal=kv.get("b_unimodal", "1") == "1",
                   optimize=kv.get("optimize", "0") == "1")


def _ends(z0: float, z1: float, ground, limits) -> tuple[float, float]:
    rngs = [tuple(sorted(r)) for r in limits] if limits else \
        [(float(ground.surface[0, 0]), float(ground.surface[-1, 0]))]
    if len(rngs) == 1:
        a, b = rngs[0]
        xl = a + z0 * (b - a)
        return xl, xl + z1 * (b - xl)
    r1, r2 = sorted(rngs[:2])
    return r1[0] + z0 * (r1[1] - r1[0]), r2[0] + z1 * (r2[1] - r2[0])


#: smallest relative width of a segment (free_x): widths are W_MIN + z
W_MIN = 0.1


def decode(z: np.ndarray, ground, limits, convex: bool, n: int | None = None) -> np.ndarray | None:
    """Vertices (n x 2, x increasing) of the surface of particle ``z``, or
    None if the surface is infeasible.  ``n`` (the vertex count) is given
    when ``z`` also carries the n - 1 segment widths (free x)."""
    n = n or len(z)
    xl, xr = _ends(z[0], z[1], ground, limits)
    if xr - xl <= 1e-6 * max(1.0, abs(xr)):
        return None
    if len(z) > n:
        w = W_MIN + np.asarray(z[n:2 * n - 1], float)
        x = xl + (xr - xl) * np.concatenate([[0.0], np.cumsum(w) / w.sum()])
        x[-1] = xr
    else:
        x = np.linspace(xl, xr, n)
    yt = np.asarray(ground.y_top(x), float)
    zz = np.asarray(z[2:n], float)
    if convex:
        dx = np.diff(x)
        e = zz * (2.0 * TAN_MAX / max(1, n - 2))              # slope increments >= 0
        cum = np.concatenate([[0.0], np.cumsum(e)])           # n - 1 segments
        t1 = (yt[-1] - yt[0] - float(cum @ dx)) / float(dx.sum())
        y = yt[0] + np.concatenate([[0.0], np.cumsum((t1 + cum) * dx)])
        y[-1] = yt[-1]
    else:
        y = yt.copy()
        y[1:-1] = yt[1:-1] - zz * (yt[1:-1] - ground.base_y)
    inner = slice(1, n - 1)
    if np.any(y[inner] > yt[inner] - 1e-9) or np.any(y < ground.base_y - 1e-9):
        return None
    return np.column_stack([x, y])


def pso_search(fs, ground, spec: PsoSpec, limits, rng):
    """Run the swarm.  ``fs(PolylineSurface) -> F or None``.

    Returns ``(records, stats)``: ``records`` is a list of
    ``(surface, F)`` with every particle's personal best at the end (the best
    first), ``stats`` the numbers of evaluations and iterations and the best
    F after each iteration."""
    n = spec.dim
    n_eval = 0

    def f_of(z):
        nonlocal n_eval
        P = decode(z, ground, limits, spec.convex, spec.n_vertices)
        if P is None:
            return np.inf, None
        n_eval += 1
        s = PolylineSurface(P)
        f = fs(s)
        if f is None or not np.isfinite(f) or f <= 0:
            return np.inf, None
        return float(f), s

    # initial swarm: the best n_particles of n_init random particles
    pool = []
    for _ in range(max(spec.n_init, spec.n_particles)):
        z = rng.random(n)
        f, s = f_of(z)
        pool.append((f, z, s))
    pool.sort(key=lambda t: t[0])
    pool = pool[:spec.n_particles]
    X = np.array([p[1] for p in pool])
    F = np.array([p[0] for p in pool])
    S = [p[2] for p in pool]
    V = (rng.random(X.shape) - 0.5) * 0.2
    PB, PF, PS = X.copy(), F.copy(), list(S)
    hist = [float(PF.min())]
    it = 0
    stall = 0
    for it in range(1, spec.max_iter + 1):
        if spec.unimodal:
            G = np.broadcast_to(PB[int(np.argmin(PF))], X.shape)
        else:
            d = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
            np.fill_diagonal(d, np.inf)
            nn = np.argsort(d, axis=1)[:, :2]
            pick = np.where(PF[nn[:, 0]] <= PF[nn[:, 1]], nn[:, 0], nn[:, 1])
            G = PB[pick]
        r1, r2 = rng.random(X.shape), rng.random(X.shape)
        V = CHI * (V + C1 * r1 * (PB - X) + C2 * r2 * (G - X))
        V = np.clip(V, -VMAX, VMAX)
        X = X + V
        lo, hi = X < 0, X > 1                                   # reflect into the cube
        X = np.where(lo, -X, np.where(hi, 2 - X, X))
        V = np.where(lo | hi, -V, V)
        X = np.clip(X, 0.0, 1.0)
        for i in range(len(X)):
            F[i], S[i] = f_of(X[i])
            if F[i] < PF[i]:
                PB[i], PF[i], PS[i] = X[i].copy(), F[i], S[i]
        if spec.relocate > 0:
            k = int(round(spec.relocate * len(X)))
            if k:
                worst = np.argsort(-np.where(np.isfinite(F), F, np.inf))[:k]
                X[worst] = rng.random((k, n))
                V[worst] = (rng.random((k, n)) - 0.5) * 0.2
        best = float(PF.min())
        stall = stall + 1 if best > hist[-1] * (1.0 - spec.ftol) else 0
        hist.append(best)
        if stall >= spec.stall:
            break
    order = np.argsort(PF)
    records = [(PS[i], float(PF[i])) for i in order if PS[i] is not None and np.isfinite(PF[i])]
    return records, {"evaluations": n_eval, "iterations": it, "best_history": hist}
