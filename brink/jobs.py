"""Analyses as jobs, for agents whose tool calls have a time limit.

An agent client (e.g. an MCP client) typically aborts a tool call after some
minutes; a reliability analysis with search checks can take longer.  Here an
analysis runs in a worker process and the caller waits only as long as it
chooses: the result comes back if it is ready, otherwise a job id that can be
polled.  Results are cached by the SHA-256 of the input, so an identical model
is not computed twice in one server session.

    jobs = JobManager()
    j = jobs.submit(model)            # validated first; invalid input never queued
    jobs.status(j["job_id"])          # queued | running | done | failed | cancelled
    jobs.result(j["job_id"])          # the result dict of brink.api.run
"""
from __future__ import annotations

import concurrent.futures as cf
import multiprocessing
import time
import uuid
from dataclasses import dataclass, field

from . import api


def _run(model):
    """Worker entry point (module level, so that it can be pickled)."""
    return api.run(model, processes=None)


def _verify(result, model, surfaces_only):
    """Worker entry point of a verification (brink.verify)."""
    from .verify import verify
    return verify(result, model, surfaces_only=surfaces_only, processes=None)


def estimate(model) -> dict:
    """Rough size of an analysis, for the caller to decide how long to wait:
    the number of trial circles of the grid, the refinement evaluations and
    the reliability analyses that multiply them."""
    m = api._load(model)
    d = m.data
    a = d["analysis"]
    s = a["surface"]
    out = {"methods": len(a["methods"]), "slices": a["slices"]}
    if s["type"] == "grid_search":
        nx, ny = s["intervals"]
        circles = (nx + 1) * (ny + 1) * s["radii"]
        out["grid_circles"] = circles
        out["refine_evaluations"] = (s.get("refine_evaluations", 200) * 4 * len(a["methods"])
                                     if s.get("refine") else 0)
    elif s["type"] in ("block_search", "path_search", "particle_swarm"):
        out["grid_circles"] = 0
        out["noncircular_trial_surfaces"] = (s["surfaces"] if "surfaces" in s else
                                             s["initial_surfaces"] + s["particles"] * s["max_iterations"])
        out["optimize"] = bool(s["optimize"])
        out["note"] = ("a non-circular search with optimize takes minutes to tens of minutes; "
                       "wait with brink_job_result" if s["optimize"] else
                       "a non-circular search without optimize takes seconds to minutes")
    else:
        out["grid_circles"] = 1
    if "reliability" in d:
        n = len(d["reliability"]["variables"])
        out["reliability"] = {
            "form_evaluations_per_surface": f"about {5 * (n + 1)}-{15 * (n + 1)}",
            "design_point_searches": "1 to 4 (each one full search of the model)",
            "importance_samples": d["reliability"].get("importance_samples", 0),
            "monte_carlo_samples": d["reliability"].get("monte_carlo_samples", 0)}
        sp = d["reliability"].get("sampling")
        if sp:
            out["reliability"]["sampling_samples"] = sp["samples"]
            out["reliability"]["sampling_searches"] = (
                sp["samples"] if sp.get("surface", "search") == "search"
                and s["type"] not in ("circle", "polyline") else 0)
            out["note"] = ("sampling with a search runs one full search per sample: "
                           "samples x the run time of the model; wait with brink_job_result")
    return out


@dataclass
class Job:
    job_id: str
    sha256: str
    submitted: float
    future: cf.Future | None = None
    result: dict | None = None
    error: str | None = None
    cancelled: bool = False
    finished: float | None = None
    estimate: dict = field(default_factory=dict)
    kind: str = "run"             # "run" | "verify"


class JobManager:
    def __init__(self, workers: int = 2):
        self.workers = workers
        self._pool: cf.ProcessPoolExecutor | None = None
        self.jobs: dict[str, Job] = {}
        self.cache: dict[str, dict] = {}

    def _executor(self) -> cf.ProcessPoolExecutor:
        if self._pool is None:
            # one BLAS thread per worker process (11 Dec 2026): OpenBLAS
            # otherwise starts a thread per core in every worker, and the
            # oversubscription made a 134x134 inverse take 2.6 s instead of
            # ~10 ms in the batch.  The workers inherit the environment.
            import os
            for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
                os.environ.setdefault(v, "1")
            # fresh processes on every system: a forked copy of the MCP server
            # (the default on Linux up to Python 3.13) inherits the lock its
            # stdin thread holds and never starts
            self._pool = cf.ProcessPoolExecutor(
                max_workers=self.workers, mp_context=multiprocessing.get_context("spawn"))
        return self._pool

    def submit(self, model) -> dict:
        """Validate and queue an analysis; returns {"job_id", "status", ...}
        or the validation report when the input is invalid."""
        rep = api.validate(model)
        if rep["status"] != "valid":
            return rep
        sha = rep["input"]["sha256"]
        jid = uuid.uuid4().hex[:12]
        job = Job(jid, sha, time.time())
        if sha in self.cache:
            job.result, job.finished = self.cache[sha], job.submitted
        else:
            try:
                job.estimate = estimate(model)
            except Exception:  # noqa: BLE001 - only informative
                job.estimate = {}
            job.future = self._executor().submit(_run, model)
        self.jobs[jid] = job
        return self.status(jid)

    def submit_verify(self, result: dict, model, surfaces_only: bool = False) -> dict:
        """Queue a verification of ``result`` against ``model``
        (brink.verify).  Never answered from the cache: a verification must
        compute again.  Its report is not cached either."""
        rep = api.validate(model)
        if rep["status"] != "valid":
            return rep
        jid = uuid.uuid4().hex[:12]
        job = Job(jid, rep["input"]["sha256"], time.time(), kind="verify")
        if not surfaces_only:
            try:
                job.estimate = estimate(model)
            except Exception:  # noqa: BLE001 - only informative
                job.estimate = {}
        job.future = self._executor().submit(_verify, result, model, surfaces_only)
        self.jobs[jid] = job
        return self.status(jid)

    def _collect(self, job: Job) -> None:
        f = job.future
        if job.result is not None or job.error is not None or f is None or not f.done():
            return
        job.finished = time.time()
        if f.cancelled():
            job.cancelled = True
            return
        e = f.exception()
        if e is not None:
            job.error = f"{type(e).__name__}: {e}"
            return
        job.result = f.result()
        if job.kind == "run" and job.result.get("status") in ("ok", "partial", "failed"):
            self.cache[job.sha256] = job.result

    def status(self, job_id: str) -> dict:
        job = self.jobs.get(job_id)
        if job is None:
            return {"status": "unknown_job", "job_id": job_id,
                    "message": "no such job in this server session (jobs do not survive a restart)"}
        self._collect(job)
        if job.cancelled:
            state = "cancelled"
        elif job.error is not None:
            state = "failed"
        elif job.result is not None:
            state = "done"
        elif job.future is not None and job.future.running():
            state = "running"
        else:
            state = "queued"
        end = job.finished or time.time()
        out = {"job_id": job_id, "kind": job.kind, "status": state, "input_sha256": job.sha256,
               "elapsed_s": round(end - job.submitted, 1)}
        if job.estimate and state in ("queued", "running"):
            out["estimate"] = job.estimate
        if job.error:
            out["error"] = job.error
        if state == "done" and job.future is None:
            out["from_cache"] = True
        return out

    def result(self, job_id: str) -> dict | None:
        job = self.jobs.get(job_id)
        if job is None:
            return None
        self._collect(job)
        return job.result

    def cancel(self, job_id: str) -> dict:
        job = self.jobs.get(job_id)
        if job is not None and job.future is not None and not job.future.done():
            job.future.cancel()      # only a queued job can be cancelled; a running one finishes
        return self.status(job_id)

    def shutdown(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
