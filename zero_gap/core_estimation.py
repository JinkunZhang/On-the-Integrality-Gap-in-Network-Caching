"""Certified finite-catalog estimates; no population optimizer or hard IP.

The caller declares the gain scale. By default gains are on the theoretical,
unnormalized i**(-alpha) scale. For gains divided by H(K, alpha), pass the
inverse scaling ``gain_normalization_factor=H`` and declare ``gain_scale``.
U, C and their gap retain input units; d_hat uses the restored theory units.
"""

from __future__ import annotations

import math
import time
from typing import Callable

import numpy as np

from .conf_solver import (
    PricingUnresolved,
    solve_conf_column_generation,
    solve_conf_explicit_certified,
)
from .general_coverage import CoverageInstance, solve_capped_lp


class CoreCertificationError(RuntimeError):
    """Material certificate failure, with the invalid record available to save."""

    def __init__(self, message: str, record: dict):
        super().__init__(message)
        self.record = record


def estimate_finite_catalog_core(
    instance: CoverageInstance,
    alpha: float,
    *,
    conf_pricing: str = "exhaustive",
    time_limit: float | None = None,
    tol: float = 1e-6,
    expected_catalog_size: int | None = None,
    metadata: dict | None = None,
    gain_scale: str = "unnormalized",
    gain_normalization_factor: float | None = None,
    capped_method: str = "highs-ds",
    checkpoint: Callable[[dict], None] | None = None,
) -> dict:
    """Return d_hat only after optimal U/C and independently checked certificates.

    ``time_limit`` is a shared solver budget. An external process deadline is
    needed for a strict wall cap because the reused CONF master has no deadline.
    ``explicit`` retains all configurations on N<=8 and audits their dual
    exhaustively; it likewise requires an external deadline around the master.
    ``capped_method`` selects exact HiGHS dual simplex or IPM/crossover without
    changing the capped relaxation or its independent certificate requirements.
    Timeouts return unresolved records with d_hat/b_hat=None. Invalid optimality
    certificates raise CoreCertificationError rather than becoming estimates.
    A negative raw gap within tol is retained and clipped only in display fields.
    """
    instance.validate()
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be finite and nonnegative")
    if not math.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive")
    if time_limit is not None and (not math.isfinite(time_limit) or time_limit <= 0):
        raise ValueError("time_limit must be finite and positive")
    if (
        expected_catalog_size is not None
        and expected_catalog_size != instance.item_count
    ):
        raise ValueError("expected_catalog_size differs from the represented catalog")
    if conf_pricing not in {"exhaustive", "explicit"}:
        raise ValueError("conf_pricing must be an exact backend")
    if gain_scale not in {"unnormalized", "normalized_zipf"}:
        raise ValueError("declare gain_scale as unnormalized or normalized_zipf")
    supplied_metadata = dict(metadata or {})
    if (
        gain_scale == "normalized_zipf"
        or supplied_metadata.get("gain_scale") == "normalized_zipf"
        or supplied_metadata.get("gains_normalized") is True
    ) and gain_normalization_factor is None:
        raise ValueError(
            "normalized gains require an explicit inverse normalization factor"
        )
    factor = 1.0 if gain_normalization_factor is None else gain_normalization_factor
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError("gain_normalization_factor must be finite and positive")
    k, n = instance.item_count, instance.node_count
    started = time.perf_counter()
    record = {
        "N": n,
        "K": k,
        "alpha": float(alpha),
        "capacities": list(instance.capacities),
        "rho_effective": [c / k for c in instance.capacities],
        "tol": tol,
        "U": None,
        "C": None,
        "U_status": "NOT_RUN",
        "C_status": "NOT_RUN",
        "U_runtime": None,
        "C_runtime": None,
        "Delta_C_raw": None,
        "Delta_C": None,
        "d_hat_raw": None,
        "d_hat": None,
        "b_hat_raw": None,
        "b_hat": None,
        "status": "RUNNING",
        "exact": False,
        "certified": False,
        "total_gain": math.fsum(term.gain for term in instance.terms),
        "coverage_terms": len(instance.terms),
        "total_support_nonzeros": sum(len(term.support) for term in instance.terms),
        "gain_scale": gain_scale,
        "gain_normalization_factor": factor,
        "metadata": {
            **supplied_metadata,
            "d_hat_assumption": "catalog gains on UNNORMALIZED theoretical Zipf scale i^(-alpha)",
            "normalization_handling": "input gap multiplied by explicit inverse factor before d_hat",
            "interpretation": "finite-catalog estimate, not an exact population coefficient",
        },
        "conf_pricing": conf_pricing,
    }

    def save() -> None:
        record["total_runtime"] = time.perf_counter() - started
        if checkpoint is not None:
            checkpoint(record)

    def invalid(reason: str) -> None:
        record.update(status="INVALID", error=reason, exact=False, certified=False)
        save()
        raise CoreCertificationError(reason, record)

    def remaining() -> float | None:
        return (
            None if time_limit is None else time_limit - (time.perf_counter() - started)
        )

    record["U_status"] = "RUNNING"
    save()
    if remaining() is not None and remaining() <= 0:
        record.update(status="UNRESOLVED_U", U_status="limit")
        save()
        return record
    lp = solve_capped_lp(instance, time_limit=remaining(), method=capped_method)
    record.update(
        U_status=lp["status"], U_runtime=lp["runtime"], U_message=lp["message"]
    )
    if lp["status"] != "optimal":
        record["status"] = "UNRESOLVED_U"
        save()
        return record
    y = np.asarray(lp["y"])
    if y.shape != (n, k) or not np.all(np.isfinite(y)):
        invalid("invalid capped-LP placement")
    u = float(lp["objective"])
    direct_u = instance.capped_value(y)
    u_residuals = {
        **instance.residuals(y),
        "all_linear_rows": lp["residuals"]["all_linear_rows"],
        "variable_bounds": lp["residuals"]["variable_bounds"],
    }
    record.update(
        U=u,
        U_direct_recomputed=direct_u,
        U_certificate_residuals=u_residuals,
        capped_placement=y.tolist(),
    )
    if (
        not math.isfinite(u)
        or not math.isfinite(direct_u)
        or abs(u - direct_u) > tol
        or any(
            not math.isfinite(u_residuals[key]) or u_residuals[key] > tol
            for key in (
                "capacity",
                "lower",
                "upper",
                "all_linear_rows",
                "variable_bounds",
            )
        )
    ):
        invalid("capped-LP primal recomputation or feasibility certificate failed")
    save()
    if remaining() is not None and remaining() <= 0:
        record.update(status="UNRESOLVED_C", C_status="limit")
        save()
        return record
    record["C_status"] = "RUNNING"
    save()
    conf_started = time.perf_counter()
    try:
        conf = (
            solve_conf_explicit_certified(instance)
            if conf_pricing == "explicit"
            else solve_conf_column_generation(
                instance, pricing=conf_pricing, initial_y=y, time_limit=remaining()
            )
        )
    except PricingUnresolved as error:
        record.update(
            status="UNRESOLVED_C",
            C_status="unresolved_pricing",
            C_runtime=time.perf_counter() - conf_started,
            pricing_unresolved={"content": error.item, "diagnostics": error.result},
        )
        save()
        return record
    record.update(C_status=conf["status"], C_runtime=conf["runtime"])
    record["CONF_diagnostics"] = {
        key: value
        for key, value in conf.items()
        if key not in {"support", "prices", "content_duals", "residuals"}
    }
    if conf["status"] != "optimal":
        record["status"] = "UNRESOLVED_C"
        save()
        return record
    prices, q = np.asarray(conf["prices"]), np.asarray(conf["content_duals"])
    if (
        prices.shape != (n,)
        or q.shape != (k,)
        or not np.all(np.isfinite(prices))
        or not np.all(np.isfinite(q))
    ):
        invalid("invalid CONF dual vectors")
    normalization = np.zeros(k)
    loads = np.zeros(n)
    direct_c = 0.0
    negative_mass = support_complementarity = 0.0
    for item, mask, mass in conf["support"]:
        if not 0 <= item < k or not 0 <= mask < (1 << n) or not math.isfinite(mass):
            invalid("invalid CONF atom")
        normalization[item] += mass
        selected = [v for v in range(n) if mask & (1 << v)]
        loads[selected] += mass
        value = instance.content_value(item, mask)
        direct_c += mass * value
        negative_mass = max(negative_mass, -mass)
        support_complementarity = max(
            support_complementarity,
            abs(mass * (q[item] - value + sum(prices[v] for v in selected))),
        )
    dual_c = float(np.dot(prices, instance.capacities) + np.sum(q))
    c = float(conf["objective"])
    certificate = conf.get("pricing_certificate", {})
    final_pricing = certificate.get("contents", [])
    if (
        certificate.get("all_contents_exact") is not True
        or certificate.get("contents_checked") != k
        or {p["content"] for p in final_pricing} != set(range(k))
        or len(final_pricing) != k
    ):
        invalid("missing exact final pricing certificate for every content")
    max_reduced_cost = -math.inf
    pricing_value_error = 0.0
    for p in final_pricing:
        item, mask = p["content"], p["mask"]
        if not p["exact"] or not 0 <= mask < (1 << n):
            invalid("unresolved or invalid final pricing atom")
        actual = instance.content_value(item, mask) - sum(
            prices[v] for v in range(n) if mask & (1 << v)
        )
        pricing_value_error = max(pricing_value_error, abs(actual - p["value"]))
        max_reduced_cost = max(max_reduced_cost, actual - q[item])
    residuals = {
        "normalization": float(np.max(np.abs(normalization - 1))),
        "capacity": float(max(0.0, np.max(loads - instance.capacities))),
        "nonnegative": max(0.0, negative_mass),
        "dual_nonnegative": float(max(0.0, -np.min(prices))),
        "complementarity": float(
            np.max(np.abs(prices * (np.asarray(instance.capacities) - loads)))
        ),
        "support_complementarity": support_complementarity,
        "primal_objective_error": abs(c - direct_c),
        "dual_objective_error": abs(c - dual_c),
        "pricing_value_error": pricing_value_error,
        "positive_reduced_cost": max(0.0, max_reduced_cost),
    }
    record.update(
        C=c,
        CONF_primal_recomputed=direct_c,
        CONF_dual_recomputed=dual_c,
        CONF_certificate_residuals=residuals,
        CONF_solver_residuals=conf["residuals"],
        CONF_support=conf["support"],
        CONF_prices=prices.tolist(),
        CONF_content_duals=q.tolist(),
        CONF_loads=loads.tolist(),
    )
    if (
        not math.isfinite(c)
        or any(not math.isfinite(v) or v > tol for v in residuals.values())
        or any(
            not math.isfinite(conf["residuals"][key]) or conf["residuals"][key] > tol
            for key in ("normalization", "capacity", "nonnegative", "complementarity")
        )
    ):
        invalid(
            "CONF primal/dual/feasibility/complementarity/pricing certificate failed"
        )
    raw_gap = u - c
    record["Delta_C_raw"] = raw_gap
    if raw_gap < -tol:
        invalid("material ordering violation: U < C - tol")
    gap = max(0.0, raw_gap)
    try:
        multiplier = factor * k ** (alpha - 1.0)
    except OverflowError:
        invalid("theory scaling overflows floating point")
    if not math.isfinite(multiplier):
        invalid("theory scaling is not finite")
    theory_gap, raw_estimate, display_estimate = (
        factor * gap,
        multiplier * raw_gap,
        multiplier * gap,
    )
    if not all(math.isfinite(v) for v in (theory_gap, raw_estimate, display_estimate)):
        invalid("scaled coefficient overflows floating point")
    record.update(
        Delta_C=gap,
        Delta_C_theory_scale=theory_gap,
        d_hat_raw=raw_estimate,
        d_hat=display_estimate,
        b_hat_raw=raw_gap / u if u > 0 else None,
        b_hat=gap / u if u > 0 else None,
        status="CERTIFIED",
        exact=True,
        certified=True,
        certification_method=(
            "optimal capped LP + full CONF + exhaustive final pricing + independent primal/dual audit"
            if conf_pricing == "explicit"
            else "optimal capped LP + exact CG final pricing + independent primal/dual audit"
        ),
    )
    save()
    return record
