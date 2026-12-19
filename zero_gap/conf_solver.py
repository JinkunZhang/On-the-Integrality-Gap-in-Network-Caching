"""Exact small-instance CONF and certified column generation."""

from __future__ import annotations

import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from .general_coverage import CoverageInstance

TOL = 1e-8


def _master(
    instance: CoverageInstance,
    columns: list[tuple[int, int]],
    column_values: list[float] | None = None,
    method: str = "highs-ds",
    *,
    native_threads: int | None = 1,
    time_limit: float | None = None,
) -> dict:
    n, k = instance.node_count, instance.item_count
    values = (
        np.asarray(column_values, dtype=float)
        if column_values is not None
        else np.fromiter(
            (instance.content_value(i, mask) for i, mask in columns),
            dtype=float,
            count=len(columns),
        )
    )
    cap_rows, cap_cols = [], []
    for col, (_, mask) in enumerate(columns):
        while mask:
            bit = mask & -mask
            cap_rows.append(bit.bit_length() - 1)
            cap_cols.append(col)
            mask ^= bit
    capacity = coo_matrix(
        (np.ones(len(cap_rows)), (cap_rows, cap_cols)), shape=(n, len(columns))
    ).tocsr()
    normalization = coo_matrix(
        (np.ones(len(columns)), ([i for i, _ in columns], np.arange(len(columns)))),
        shape=(k, len(columns)),
    ).tocsr()
    start = time.perf_counter()
    result = linprog(
        -values,
        A_ub=capacity,
        b_ub=instance.capacities,
        A_eq=normalization,
        b_eq=np.ones(k),
        bounds=(0, None),
        method=method,
        options={
            "primal_feasibility_tolerance": 1e-9,
            "dual_feasibility_tolerance": 1e-9,
            "ipm_optimality_tolerance": 1e-10,
            **({"threads": native_threads} if native_threads is not None else {}),
            **({"time_limit": time_limit} if time_limit is not None else {}),
        },
    )
    elapsed = time.perf_counter() - start
    if result.status != 0:
        raise RuntimeError("CONF master not optimal: " + str(result.message))
    mu = np.asarray(result.x)
    p = np.maximum(0.0, -np.asarray(result.ineqlin.marginals))
    q = -np.asarray(result.eqlin.marginals)
    support = [
        (i, mask, float(weight))
        for (i, mask), weight in zip(columns, mu)
        if weight > TOL
    ]
    loads = capacity @ mu
    residuals = {
        "normalization": float(np.max(np.abs(normalization @ mu - 1))),
        "capacity": float(max(0.0, np.max(loads - instance.capacities))),
        "nonnegative": float(max(0.0, -np.min(mu))),
        "loads": loads.tolist(),
        "complementarity": float(
            np.max(np.abs(p * (np.asarray(instance.capacities) - loads)))
        ),
    }
    return {
        "status": "optimal",
        "objective": float(-result.fun),
        "support": support,
        "full_support": [
            (i, mask, float(weight))
            for (i, mask), weight in zip(columns, mu)
            if weight > 0
        ],
        "prices": p,
        "content_duals": q,
        "columns": len(columns),
        "runtime": elapsed,
        "residuals": residuals,
        "positive_columns": len(support),
        "mixed_contents": sum(sum(i == j for j, _, _ in support) > 1 for i in range(k)),
        "basis_method": (
            "HiGHS IPM with crossover"
            if method == "highs-ipm"
            else "HiGHS dual simplex"
        ),
        "master_nnz": int(capacity.nnz + normalization.nnz),
        "master_sparse_bytes": int(
            capacity.data.nbytes
            + capacity.indices.nbytes
            + capacity.indptr.nbytes
            + normalization.data.nbytes
            + normalization.indices.nbytes
            + normalization.indptr.nbytes
        ),
    }


def solve_conf_explicit(
    instance: CoverageInstance, max_nodes: int = 12, method: str = "highs-ds"
) -> dict:
    instance.validate()
    if instance.node_count > max_nodes:
        raise ValueError("explicit CONF would enumerate too many configurations")
    columns = [
        (i, mask)
        for i in range(instance.item_count)
        for mask in range(1 << instance.node_count)
    ]
    result = _master(instance, columns, method=method)
    result["method"] = "explicit"
    return result


def solve_conf_explicit_certified(instance: CoverageInstance) -> dict:
    """Full small-network CONF with an exhaustive final dual certificate.

    This is useful for long catalogs on tiny networks where repeated restricted
    masters are more expensive than retaining every configuration at once.
    """
    started = time.perf_counter()
    result = solve_conf_explicit(instance, max_nodes=8, method="highs-ipm")
    template = ExhaustivePricing(instance)
    certificates = []
    for item in range(instance.item_count):
        priced = price_exhaustive(instance, item, result["prices"], template)
        certificates.append({"content": item, **priced})
    result["pricing_certificate"] = {
        "all_contents_exact": True,
        "contents_checked": instance.item_count,
        "contents": certificates,
    }
    result["runtime"] = time.perf_counter() - started
    return result


class ExhaustivePricing:
    """Precompute exact values for all masks once per content."""

    def __init__(self, instance: CoverageInstance):
        if instance.node_count > 20:
            raise ValueError("exhaustive pricing restricted to N<=20")
        self.instance = instance
        self.masks = np.arange(1 << instance.node_count, dtype=np.uint64)
        self.bits = np.array(
            [
                [(mask >> v) & 1 for v in range(instance.node_count)]
                for mask in range(1 << instance.node_count)
            ],
            dtype=np.uint8,
        )
        self.values = {}

    def values_for(self, item: int) -> np.ndarray:
        if item not in self.values:
            indexed = self.instance.compiled
            values = np.zeros(len(self.masks))
            for r in indexed["by_content"][item]:
                values += indexed["gains"][r] * (
                    (self.masks & indexed["support_masks"][r]) != 0
                )
            self.values[item] = values
        return self.values[item]


def price_exhaustive(
    instance: CoverageInstance,
    item: int,
    prices: np.ndarray,
    template: ExhaustivePricing | None = None,
) -> dict:
    start = time.perf_counter()
    template = template or ExhaustivePricing(instance)
    scores = template.values_for(item) - np.sum(template.bits * prices, axis=1)
    mask = int(np.argmax(scores))
    best = float(scores[mask])
    return {
        "value": float(best),
        "mask": mask,
        "exact": True,
        "method": "exhaustive",
        "runtime": time.perf_counter() - start,
        "branches": 1 << instance.node_count,
    }


class PricingUnresolved(RuntimeError):
    """A pricing oracle did not certify its optimum; CONF must not be reported exact."""

    def __init__(self, item: int, result: dict):
        self.item = item
        self.result = result
        super().__init__(
            f"content {item} pricing unresolved: {result.get('termination_reason')}"
        )


def solve_conf_column_generation(
    instance: CoverageInstance,
    pricing: str = "exhaustive",
    max_iterations: int = 10000,
    initial_y: np.ndarray | None = None,
    time_limit: float | None = None,
    pricing_lp_first: bool = True,
    record_price_trace: bool = False,
    native_threads: int | None = 1,
    checkpoint=None,
) -> dict:
    instance.validate()
    if pricing not in {"exhaustive"}:
        raise ValueError("unknown exact pricing backend")
    solve_start = time.perf_counter()
    preprocessing_start = time.perf_counter()
    template = ExhaustivePricing(instance)
    preprocessing_time = time.perf_counter() - preprocessing_start
    columns = [(i, 0) for i in range(instance.item_count)]
    seen = set(columns)
    if initial_y is not None:
        y = np.asarray(initial_y)
        if y.shape != (instance.node_count, instance.item_count):
            raise ValueError("initial_y has wrong shape")
        for item in range(instance.item_count):
            fixed = [v for v in range(instance.node_count) if y[v, item] >= 1 - 1e-7]
            fractional = [
                v for v in range(instance.node_count) if 1e-7 < y[v, item] < 1 - 1e-7
            ]
            base = sum(1 << v for v in fixed)
            if len(fractional) <= 4:
                masks = [
                    base
                    | sum(1 << v for j, v in enumerate(fractional) if subset & (1 << j))
                    for subset in range(1 << len(fractional))
                ]
            else:
                masks = [
                    sum(
                        1 << v
                        for v in range(instance.node_count)
                        if y[v, item] >= threshold
                    )
                    for threshold in (0.25, 0.5, 0.75)
                ]
            for mask in masks:
                key = (item, mask)
                if key not in seen:
                    seen.add(key)
                    columns.append(key)
    initial_columns = len(columns)
    column_values = [instance.content_value(i, mask) for i, mask in columns]
    pricing_calls = 0
    pricing_runtime = 0.0
    master_runtime = 0.0
    branch_count = 0
    price_trace = []
    start = time.perf_counter()
    for iteration in range(1, max_iterations + 1):
        remaining_master = (
            None
            if time_limit is None
            else time_limit - (time.perf_counter() - solve_start)
        )
        if remaining_master is not None and remaining_master <= 0:
            raise PricingUnresolved(
                -1,
                {
                    "status": "limit",
                    "exact": False,
                    "termination_reason": "CONF budget exhausted before master",
                },
            )
        master = _master(
            instance,
            columns,
            column_values,
            native_threads=native_threads,
            time_limit=remaining_master,
        )
        master_runtime += master["runtime"]
        if record_price_trace:
            price_trace.append(master["prices"].tolist())
        additions = []
        pricing_certificates = []
        if checkpoint is not None:
            checkpoint(
                {
                    **master,
                    "iterations": iteration,
                    "pricing_calls": pricing_calls,
                    "elapsed": time.perf_counter() - solve_start,
                    "status": "restricted_master",
                }
            )
        for item in range(instance.item_count):
            priced = price_exhaustive(instance, item, master["prices"], template)
            pricing_calls += 1
            pricing_runtime += priced["runtime"]
            branch_count += priced["branches"]
            pricing_certificates.append(
                {
                    "content": item,
                    "mask": int(priced["mask"]),
                    "value": float(priced["value"]),
                    "exact": bool(priced["exact"]),
                    "certification_method": priced.get(
                        "certification_method", priced.get("method")
                    ),
                    "reduced_cost": float(
                        priced["value"] - master["content_duals"][item]
                    ),
                    "dual_bound": priced.get("dual_bound", priced["value"]),
                    "mip_gap": priced.get("mip_gap"),
                    "termination_reason": priced.get("termination_reason", "optimal"),
                    "pricing_lp_inequality_prices": priced.get(
                        "pricing_lp_inequality_prices"
                    ),
                    "pricing_support_signature": priced.get(
                        "pricing_support_signature"
                    ),
                    "mip_nodes": priced.get("milp_nodes"),
                }
            )
            if priced["value"] > master["content_duals"][item] + 1e-7:
                key = (item, priced["mask"])
                if key in seen:
                    raise RuntimeError("positive reduced cost for existing column")
                additions.append(key)
        if not additions:
            master.update(
                {
                    "method": "column_generation",
                    "pricing": pricing,
                    "pricing_certificate": {
                        "all_contents_exact": all(
                            p["exact"] for p in pricing_certificates
                        ),
                        "contents_checked": len(pricing_certificates),
                        "max_reduced_cost": max(
                            p["reduced_cost"] for p in pricing_certificates
                        ),
                        "termination_tolerance": 1e-7,
                        "contents": pricing_certificates,
                    },
                    "iterations": iteration,
                    "pricing_calls": pricing_calls,
                    "pricing_runtime": pricing_runtime,
                    "pricing_branches": branch_count,
                    "preprocessing_runtime": preprocessing_time,
                    "master_runtime": master_runtime,
                    "generated_columns": len(columns),
                    "initial_columns": initial_columns,
                    "runtime": time.perf_counter() - start,
                }
            )
            if record_price_trace:
                master["price_trace"] = price_trace
            return master
        columns.extend(additions)
        column_values.extend(instance.content_value(i, mask) for i, mask in additions)
        seen.update(additions)
    raise RuntimeError("CONF column generation iteration limit")
