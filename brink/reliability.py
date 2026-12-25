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
Each sets one model parameter whose nominal value in the model is its mean:
``cohesion``, ``friction_angle`` (phi' in degrees; format 0.6),
``tan_friction_angle`` (tan phi'), ``unit_weight`` of a material, or ``ru``
(the model's pore-pressure ratio).  Marginals:

* normal or lognormal with the given coefficient of variation or (format 0.6)
  standard deviation; for lognormal zeta^2 = ln(1 + (sd/mean)^2),
  lambda = ln(mean) - zeta^2 / 2;
* (format 0.6) optionally truncated to [minimum, maximum]: the parent
  distribution conditioned on the interval, x = F^-1(F(lo) + Phi(u) (F(hi) - F(lo)));
  mean and standard deviation are those of the parent, not of the truncated
  distribution;
* (format 0.6) uniform on [minimum, maximum]; the model's nominal value is
  used only for the analysis at the nominal values (it need not be the mean).

Every variable is a function of one standard normal z_i, x_i = T_i(z_i).
Correlations (format 0.6) are coefficients between the z_i (z = L u, L the
Cholesky factor of their matrix, u independent standard normals): the
Nataf model without the adjustment of the coefficients, so the correlation
of the x_i themselves differs slightly when a marginal is not normal.  FORM
and every sampling method work in u.

Sampling with a search (format 0.6, ``reliability.sampling``): for each
sample of the variables (Latin hypercube in u by default) the critical slip
surface is searched again, as in an "overall slope" probabilistic analysis;
P_f is the fraction of evaluated samples with F < 1.

References: Hasofer & Lind (1974); Rackwitz & Fiessler (1978); the FORM
formulation as in Baecher & Christian (2003), Reliability and Statistics in
Geotechnical Engineering; Liu & Der Kiureghian (1986) for the Nataf model;
McKay, Beckman & Conover (1979) for Latin hypercube sampling.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

PARAMETERS = ("cohesion", "friction_angle", "tan_friction_angle", "unit_weight", "ru")

#: friction angles are kept in [0, PHI_MAX] degrees (a normal phi can fall outside)
PHI_MAX = 89.0


@dataclass(frozen=True)
class Variable:
    parameter: str
    mean: float
    cov: float | None = None
    distribution: str = "lognormal"
    material: str | None = None
    minimum: float | None = None
    maximum: float | None = None
    standard_deviation: float | None = None     # format 0.6; overrides cov

    @property
    def name(self) -> str:
        return self.parameter if self.material is None else f"{self.material}.{self.parameter}"

    @property
    def sd(self) -> float | None:
        if self.standard_deviation is not None:
            return self.standard_deviation
        return None if self.cov is None else self.cov * self.mean

    def _lognormal(self):
        c = self.cov if self.standard_deviation is None else self.standard_deviation / self.mean
        zeta = math.sqrt(math.log(1.0 + c ** 2))
        return math.log(self.mean) - 0.5 * zeta ** 2, zeta

    def _cdf(self, x: float) -> float:
        if self.distribution == "normal":
            return float(norm.cdf((x - self.mean) / self.sd))
        if x <= 0.0:
            return 0.0
        lam, zeta = self._lognormal()
        return float(norm.cdf((math.log(x) - lam) / zeta))

    def _ppf(self, p: float) -> float:
        p = min(max(p, 1e-300), 1.0 - 1e-16)
        if self.distribution == "normal":
            return self.mean + self.sd * float(norm.ppf(p))
        lam, zeta = self._lognormal()
        return math.exp(lam + zeta * float(norm.ppf(p)))

    def to_x(self, u: float) -> float:
        """The value of the variable for the standard normal value u."""
        if self.distribution == "uniform":
            return self.minimum + float(norm.cdf(u)) * (self.maximum - self.minimum)
        if self.minimum is None and self.maximum is None:
            # closed forms (unchanged since format 0.2)
            if self.distribution == "normal":
                if self.standard_deviation is None:
                    return self.mean * (1.0 + self.cov * u)
                return self.mean + self.sd * u
            lam, zeta = self._lognormal()
            return math.exp(lam + zeta * u)
        lo = 0.0 if self.minimum is None else self._cdf(self.minimum)
        hi = 1.0 if self.maximum is None else self._cdf(self.maximum)
        x = self._ppf(lo + float(norm.cdf(u)) * (hi - lo))
        if self.minimum is not None:
            x = max(x, self.minimum)
        if self.maximum is not None:
            x = min(x, self.maximum)
        return x

    def record(self) -> dict:
        out = {"name": self.name, "distribution": self.distribution, "mean": self.mean}
        if self.distribution != "uniform":
            out.update(standard_deviation=self.sd,
                       cov=self.cov if self.standard_deviation is None
                       else (self.sd / self.mean if self.mean else None))
        if self.minimum is not None:
            out["minimum"] = self.minimum
        if self.maximum is not None:
            out["maximum"] = self.maximum
        return out


def nominal(data: dict, parameter: str, material: str | None) -> float:
    """The model's nominal value of a random parameter."""
    if parameter == "ru":
        return float(data["water"]["ru"])
    m = data["materials"][material]
    return float({"cohesion": m["cohesion"], "unit_weight": m["unit_weight"],
                  "friction_angle": m["friction_angle"],
                  "tan_friction_angle": math.tan(math.radians(m["friction_angle"]))}[parameter])


def variables_of(data: dict) -> list[Variable]:
    """Random variables of a validated model (its 'reliability' section)."""
    out = []
    for v in data["reliability"]["variables"]:
        p = v["parameter"]
        mat = None if p == "ru" else v["material"]
        mean = nominal(data, p, mat)
        dist = v.get("distribution", "lognormal")
        cov = float(v["cov"]) if "cov" in v else None
        sd = float(v["standard_deviation"]) if "standard_deviation" in v else None
        out.append(Variable(p, mean, cov, dist, mat, v.get("minimum"), v.get("maximum"), sd))
    return out


def correlation_factor(data: dict, variables: list[Variable]) -> np.ndarray | None:
    """Lower Cholesky factor L of the correlation matrix of the underlying
    standard normals (None without correlations).  Raises ValueError when
    the matrix is not positive definite."""
    cor = (data.get("reliability") or {}).get("correlations") or []
    if not cor:
        return None
    idx = {v.name: i for i, v in enumerate(variables)}
    R = np.eye(len(variables))
    for c in cor:
        i, j = idx[c["variables"][0]], idx[c["variables"][1]]
        R[i, j] = R[j, i] = float(c["coefficient"])
    try:
        return np.linalg.cholesky(R)
    except np.linalg.LinAlgError:
        raise ValueError("the correlation matrix is not positive definite") from None


def latin_hypercube(n_samples: int, n_var: int, seed: int) -> np.ndarray:
    """Latin hypercube sample of independent standard normals, shape
    (n_samples, n_var): each variable takes one value from each of the
    n_samples equally probable strata (random point in the stratum), the
    strata paired at random (McKay et al. 1979)."""
    rng = np.random.default_rng(seed)
    p = np.empty((n_samples, n_var))
    for j in range(n_var):
        p[:, j] = (rng.permutation(n_samples) + rng.random(n_samples)) / n_samples
    return norm.ppf(np.clip(p, 1e-16, 1.0 - 1e-16))


def wilson(failures: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval (95% by default) of a binomial proportion."""
    if n <= 0:
        return (0.0, 1.0)
    p = failures / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def sampling_summary(fs: list, scheme: str, seed: int) -> dict:
    """Summary of sampled factors of safety (None = not evaluated)."""
    ok = np.array([f for f in fs if f is not None], float)
    n = ok.size
    out = {"scheme": scheme, "samples": len(fs), "evaluated": int(n),
           "not_evaluated": len(fs) - int(n), "seed": seed}
    if n == 0:
        return out
    fails = int(np.count_nonzero(ok < 1.0))
    p = fails / n
    lo, hi = wilson(fails, n)
    out.update(failures=fails, probability_of_failure=p, pf_95_interval=[lo, hi],
               mean_factor_of_safety=float(ok.mean()),
               sd_factor_of_safety=float(ok.std(ddof=1)) if n > 1 else None,
               min_factor_of_safety=float(ok.min()), max_factor_of_safety=float(ok.max()))
    if n > 1:
        out["mean_95_interval"] = [float(ok.mean() - 1.96 * ok.std(ddof=1) / math.sqrt(n)),
                                   float(ok.mean() + 1.96 * ok.std(ddof=1) / math.sqrt(n))]
    if 0.0 < p < 1.0:
        out["beta"] = float(-norm.ppf(p))
    return out


def model_at(data: dict, variables: list[Variable], x: np.ndarray) -> dict:
    """The model data with the random variables set to x."""
    d = copy.deepcopy(data)
    for v, xi in zip(variables, x):
        if v.parameter == "ru":
            d["water"]["ru"] = float(xi)
        elif v.parameter == "tan_friction_angle":
            d["materials"][v.material]["friction_angle"] = math.degrees(math.atan(max(xi, 0.0)))
        elif v.parameter == "friction_angle":
            d["materials"][v.material]["friction_angle"] = min(max(float(xi), 0.0), PHI_MAX)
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
