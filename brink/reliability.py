"""Reliability of a slope: FORM (Hasofer-Lind, HLRF iteration) and an
optional crude Monte Carlo check, on a representative slip surface.

Limit state
-----------
    g(X) = F(X) - 1,

F the factor of safety of one method (Spencer by default) on the critical
circle found at the mean values of the random variables (the "representative
slip surface" simplification: re-searching the surface inside every
reliability iteration makes g non-smooth).  The simplification is checked:
at the design point the critical surface is searched again, and a warning is
raised when another surface has a lower factor of safety there (then the
reported beta is too high).

Random variables
----------------
Independent; each scales one model parameter whose nominal value in the model
is its mean: ``cohesion``, ``tan_friction_angle`` (tan phi'), ``unit_weight``
of a material, or ``ru`` (the model's pore-pressure ratio).  Normal or
lognormal marginals with the given coefficient of variation; for lognormal
zeta^2 = ln(1 + cov^2), lambda = ln(mean) - zeta^2 / 2.

References: Hasofer & Lind (1974); Rackwitz & Fiessler (1978); the FORM
formulation as in Baecher & Christian (2003), Reliability and Statistics in
Geotechnical Engineering.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

PARAMETERS = ("cohesion", "tan_friction_angle", "unit_weight", "ru")


@dataclass(frozen=True)
class Variable:
    parameter: str
    mean: float
    cov: float
    distribution: str = "lognormal"
    material: str | None = None

    @property
    def name(self) -> str:
        return self.parameter if self.material is None else f"{self.material}.{self.parameter}"

    def to_x(self, u: float) -> float:
        if self.distribution == "normal":
            return self.mean * (1.0 + self.cov * u)
        zeta = math.sqrt(math.log(1.0 + self.cov ** 2))
        lam = math.log(self.mean) - 0.5 * zeta ** 2
        return math.exp(lam + zeta * u)


def variables_of(data: dict) -> list[Variable]:
    """Random variables of a validated model (its 'reliability' section)."""
    out = []
    for v in data["reliability"]["variables"]:
        p = v["parameter"]
        if p == "ru":
            mean = float(data["water"]["ru"])
            mat = None
        else:
            m = data["materials"][v["material"]]
            mean = {"cohesion": m["cohesion"], "unit_weight": m["unit_weight"],
                    "tan_friction_angle": math.tan(math.radians(m["friction_angle"]))}[p]
            mat = v["material"]
        out.append(Variable(p, float(mean), float(v["cov"]), v.get("distribution", "lognormal"), mat))
    return out


def model_at(data: dict, variables: list[Variable], x: np.ndarray) -> dict:
    """The model data with the random variables set to x."""
    d = copy.deepcopy(data)
    for v, xi in zip(variables, x):
        if v.parameter == "ru":
            d["water"]["ru"] = float(xi)
        elif v.parameter == "tan_friction_angle":
            d["materials"][v.material]["friction_angle"] = math.degrees(math.atan(max(xi, 0.0)))
        else:
            d["materials"][v.material][v.parameter] = float(xi)
            if v.parameter == "unit_weight" and "unit_weight_saturated" in d["materials"][v.material]:
                # both unit weights scale together
                m = data["materials"][v.material]
                d["materials"][v.material]["unit_weight_saturated"] = \
                    m["unit_weight_saturated"] * xi / m["unit_weight"]
    return d


class LimitStateError(RuntimeError):
    """g could not be evaluated (the method did not converge on the surface)."""


def form(g, n: int, tol: float = 1e-4, max_iter: int = 50, h: float = 1e-3):
    """HLRF iteration in standard normal space.  ``g(u) -> float`` (raises
    LimitStateError when it cannot be evaluated).  Returns a dict with beta,
    the design point u*, alpha, iterations, g evaluations, convergence."""
    u = np.zeros(n)
    n_eval = 0
    g0 = None
    history = []
    for it in range(1, max_iter + 1):
        gu = g(u); n_eval += 1
        if g0 is None:
            g0 = gu
        grad = np.empty(n)
        for i in range(n):
            du = np.zeros(n); du[i] = h
            grad[i] = (g(u + du) - gu) / h; n_eval += 1
        gn = float(np.linalg.norm(grad))
        if gn == 0.0:
            raise LimitStateError("zero gradient of the limit state")
        alpha = -grad / gn
        u_new = (float(np.dot(alpha, u)) + gu / gn) * alpha
        history.append({"iteration": it, "beta": float(np.linalg.norm(u_new)), "g": float(gu)})
        done = np.linalg.norm(u_new - u) < tol * max(1.0, np.linalg.norm(u_new)) and \
            abs(gu) < tol * max(1.0, abs(g0))
        u = u_new
        if done:
            return {"beta": float(np.linalg.norm(u)), "u_star": u, "alpha": alpha,
                    "iterations": it, "evaluations": n_eval, "converged": True,
                    "history": history}
    return {"beta": float(np.linalg.norm(u)), "u_star": u, "alpha": alpha,
            "iterations": max_iter, "evaluations": n_eval, "converged": False, "history": history}


def importance_sampling(g, u_star, samples: int, seed: int = 0):
    """Importance sampling centred on the FORM design point u* (Melchers &
    Beck, Structural Reliability Analysis and Prediction, ch. 3): samples
    u ~ N(u*, I), weights phi(u) / phi(u - u*) = exp(-u.u* + |u*|^2 / 2).
    Returns P_f, its coefficient of variation, the implied beta and the
    number of samples that could not be evaluated (counted as not failing
    and reported)."""
    u_star = np.asarray(u_star, float)
    n = u_star.size
    rng = np.random.default_rng(seed)
    w_fail = np.zeros(samples)
    bad = 0
    half = 0.5 * float(u_star @ u_star)
    for k in range(samples):
        u = u_star + rng.standard_normal(n)
        try:
            if g(u) <= 0.0:
                w_fail[k] = math.exp(-float(u @ u_star) + half)
        except LimitStateError:
            bad += 1
    p = float(w_fail.mean())
    sd = float(w_fail.std(ddof=1) / math.sqrt(samples)) if samples > 1 else math.inf
    out = {"samples": samples, "not_evaluated": bad, "seed": seed,
           "probability_of_failure": p, "cov": (sd / p) if p > 0 else math.inf,
           "failures": int(np.count_nonzero(w_fail))}
    if 0.0 < p < 1.0:
        out["beta"] = float(-norm.ppf(p))
        lo, hi = max(p - 1.96 * sd, 1e-300), min(p + 1.96 * sd, 1.0 - 1e-16)
        out["beta_95_interval"] = [float(-norm.ppf(hi)), float(-norm.ppf(lo))]
    return out


def monte_carlo(g, n: int, samples: int, seed: int = 0):
    """Crude Monte Carlo on the same limit state: P_f, its 95 % interval
    (Wilson), the implied beta, and how many samples could not be evaluated."""
    rng = np.random.default_rng(seed)
    fails = bad = 0
    for _ in range(samples):
        try:
            if g(rng.standard_normal(n)) <= 0.0:
                fails += 1
        except LimitStateError:
            bad += 1
    m = samples - bad
    if m <= 0:
        return {"samples": samples, "not_evaluated": bad}
    p = fails / m
    z = 1.959964
    den = 1 + z * z / m
    centre = (p + z * z / (2 * m)) / den
    half = z * math.sqrt(p * (1 - p) / m + z * z / (4 * m * m)) / den
    lo, hi = max(0.0, centre - half), min(1.0, centre + half)
    beta = lambda q: float(-norm.ppf(q)) if 0.0 < q < 1.0 else (math.inf if q == 0.0 else -math.inf)
    return {"samples": samples, "not_evaluated": bad, "failures": fails,
            "probability_of_failure": p, "pf_95_interval": [lo, hi],
            "beta": beta(p), "beta_95_interval": [beta(hi), beta(lo)], "seed": seed}
