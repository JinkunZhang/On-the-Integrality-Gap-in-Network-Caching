"""General weighted coverage, independent of routes and permanent sources."""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from functools import cached_property
from typing import Optional, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import coo_matrix


@dataclass(frozen=True)
class CoverageTerm:
    content: int
    support: Tuple[int, ...]
    gain: float


@dataclass(frozen=True)
class CoverageInstance:
    capacities: Tuple[int, ...]
    item_count: int
    terms: Tuple[CoverageTerm, ...]
    name: str = ""

    @property
    def node_count(self) -> int:
        return len(self.capacities)

    def validate(self) -> None:
        if not self.capacities or self.item_count < 1:
            raise ValueError("positive numbers of caches and contents are required")
        for c in self.capacities:
            if int(c) != c or c < 0:
                raise ValueError("capacities must be nonnegative integers")
        for term in self.terms:
            if not 0 <= term.content < self.item_count:
                raise ValueError("content index outside catalog")
            if not term.support or len(set(term.support)) != len(term.support):
                raise ValueError("supports must be nonempty sets")
            if any(not 0 <= v < self.node_count for v in term.support):
                raise ValueError("support cache outside network")
            if not np.isfinite(term.gain) or term.gain < 0:
                raise ValueError("gains must be finite and nonnegative")

    @cached_property
    def compiled(self) -> dict:
        """Read-only term indices shared by pricing, rounding, and repair."""
        self.validate()
        by_content = [[] for _ in range(self.item_count)]
        incident = [
            [[] for _ in range(self.item_count)] for _ in range(self.node_count)
        ]
        masks = []
        for r, term in enumerate(self.terms):
            by_content[term.content].append(r)
            mask = sum(1 << v for v in term.support)
            masks.append(mask)
            for v in term.support:
                incident[v][term.content].append(r)
        return {
            "by_content": tuple(tuple(x) for x in by_content),
            "incident": tuple(tuple(tuple(x) for x in row) for row in incident),
            "support_masks": tuple(masks),
            "gains": np.fromiter(
                (t.gain for t in self.terms), dtype=float, count=len(self.terms)
            ),
        }

    @cached_property
    def _compiled_model(self):
        return _build_model(self)

    def value(self, placement: np.ndarray) -> float:
        x = np.asarray(placement)
        masks = [0] * self.item_count
        for v in range(self.node_count):
            for i in np.flatnonzero(x[v] > 0.5):
                masks[int(i)] |= 1 << v
        return float(sum(self.content_value(i, mask) for i, mask in enumerate(masks)))

    def capped_value(self, y: np.ndarray) -> float:
        return float(
            sum(
                t.gain * min(1.0, float(np.sum(y[list(t.support), t.content])))
                for t in self.terms
            )
        )

    def multilinear_value(self, y: np.ndarray) -> float:
        return float(
            sum(
                t.gain * (1.0 - float(np.prod(1.0 - y[list(t.support), t.content])))
                for t in self.terms
            )
        )

    def content_value(self, item: int, mask: int) -> float:
        indexed = self.compiled
        return float(
            sum(
                self.terms[r].gain
                for r in indexed["by_content"][item]
                if mask & indexed["support_masks"][r]
            )
        )

    def residuals(self, y: np.ndarray) -> dict:
        y = np.asarray(y)
        loads = y.sum(axis=1)
        return {
            "capacity": float(max(0.0, np.max(loads - self.capacities))),
            "lower": float(max(0.0, -np.min(y))),
            "upper": float(max(0.0, np.max(y - 1))),
            "loads": loads.tolist(),
        }

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "N": self.node_count,
            "K": self.item_count,
            "capacities": list(self.capacities),
            "terms": [
                {"content": t.content, "support": list(t.support), "gain": t.gain}
                for t in self.terms
            ],
        }


def _model(instance: CoverageInstance):
    return instance._compiled_model


def _build_model(instance: CoverageInstance):
    instance.validate()
    n, k, m = instance.node_count, instance.item_count, len(instance.terms)
    count = n * k + m
    objective = np.zeros(count)
    rows, columns, data = [], [], []
    upper = np.zeros(n + m)
    upper[:n] = instance.capacities
    for v in range(n):
        for i in range(k):
            rows.append(v)
            columns.append(v * k + i)
            data.append(1.0)
    for r, term in enumerate(instance.terms):
        z = n * k + r
        objective[z] = -term.gain
        rows.append(n + r)
        columns.append(z)
        data.append(1.0)
        for v in term.support:
            rows.append(n + r)
            columns.append(v * k + term.content)
            data.append(-1.0)
    matrix = coo_matrix((data, (rows, columns)), shape=(n + m, count)).tocsr()
    return objective, matrix, upper


def solve_capped_lp(
    instance: CoverageInstance,
    time_limit: Optional[float] = None,
    *,
    method: str = "highs-ds",
    native_threads: Optional[int] = 1,
) -> dict:
    """Optimal capped LP; both supported methods retain the full objective.

    Tight dual tolerances matter for small heterogeneous/Zipf gain coefficients;
    the independent objective/feasibility audit remains the caller's obligation.
    """
    if method not in {"highs-ds", "highs-ipm"}:
        raise ValueError("use an exact HiGHS LP method")
    objective, matrix, upper = _model(instance)
    start = time.perf_counter()
    result = linprog(
        objective,
        A_ub=matrix,
        b_ub=upper,
        bounds=(0, 1),
        method=method,
        options={
            "presolve": True,
            "primal_feasibility_tolerance": 1e-9,
            "dual_feasibility_tolerance": 1e-9,
            "ipm_optimality_tolerance": 1e-10,
            **({"threads": native_threads} if native_threads is not None else {}),
            **({"time_limit": time_limit} if time_limit else {}),
        },
    )
    elapsed = time.perf_counter() - start
    status = (
        "optimal"
        if result.status == 0
        else ("limit" if result.status == 1 else "error")
    )
    y = (
        None
        if result.x is None
        else np.asarray(result.x[: instance.node_count * instance.item_count]).reshape(
            instance.node_count, instance.item_count
        )
    )
    residuals = instance.residuals(y) if y is not None else None
    if residuals is not None:
        residuals["all_linear_rows"] = float(
            max(0.0, np.max(matrix @ result.x - upper))
        )
        residuals["variable_bounds"] = float(
            max(0.0, -np.min(result.x), np.max(result.x - 1))
        )
    return {
        "status": status,
        "objective": float(-result.fun) if status == "optimal" else None,
        "y": y,
        "runtime": elapsed,
        "recomputed": instance.capped_value(y) if y is not None else None,
        "residuals": residuals,
        "message": str(result.message),
        "cache_duals": (
            np.maximum(
                0.0, -np.asarray(result.ineqlin.marginals[: instance.node_count])
            )
            if status == "optimal"
            else None
        ),
    }


def solve_hard_ip(
    instance: CoverageInstance,
    time_limit: Optional[float] = None,
    *,
    strict_certificate: bool = False,
) -> dict:
    """Solve the same IP; optional tighter feasibility for certificate retries.

    Defaults are unchanged. Strict mode does not relax any external audit
    threshold and does not change the objective or feasible integer set.
    """
    objective, matrix, upper = _model(instance)
    integrality = np.zeros(len(objective), dtype=np.int8)
    integrality[: instance.node_count * instance.item_count] = 1
    start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected")
        result = milp(
            objective,
            integrality=integrality,
            bounds=Bounds(np.zeros(len(objective)), np.ones(len(objective))),
            constraints=LinearConstraint(matrix, -np.inf, upper),
            options={
                "presolve": True,
                "mip_rel_gap": 0.0,
                **(
                    {
                        "mip_abs_gap": 0.0,
                        "mip_feasibility_tolerance": 1e-9,
                        "primal_feasibility_tolerance": 1e-9,
                        "dual_feasibility_tolerance": 1e-9,
                        "threads": 1,
                    }
                    if strict_certificate
                    else {}
                ),
                **({"time_limit": time_limit} if time_limit else {}),
            },
        )
    elapsed = time.perf_counter() - start
    status = (
        "optimal"
        if result.status == 0
        else ("limit" if result.status == 1 else "error")
    )
    y = (
        None
        if result.x is None
        else np.rint(result.x[: instance.node_count * instance.item_count])
        .reshape(instance.node_count, instance.item_count)
        .astype(int)
    )
    incumbent = (
        instance.value(y)
        if y is not None and instance.residuals(y)["capacity"] < 1e-7
        else None
    )
    bound = getattr(result, "mip_dual_bound", None)
    return {
        "status": status,
        "objective": incumbent if status == "optimal" else None,
        "incumbent": incumbent,
        "upper_bound": -float(bound) if bound is not None else None,
        "mip_gap": getattr(result, "mip_gap", None),
        "node_count": getattr(result, "mip_node_count", None),
        "placement": y,
        "runtime": elapsed,
        "residuals": instance.residuals(y) if y is not None else None,
        "message": str(result.message),
    }
