"""A common, frozen four-network study; never regenerate the displayed topology."""

import json
import time
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .catalog_convergence_family import digest
from .conf_repair import repair_conf
from .conf_solver import ExhaustivePricing
from .general_coverage import CoverageInstance, CoverageTerm

ROOT = Path(__file__).resolve().parents[1]
NETWORKS = ("pair", "femto", "routed", "abilene")
SOURCES = {k: f"data/templates/{k}.json" for k in NETWORKS}
CURVE_KS = (8, 16, 32, 64, 128, 256, 512, 1024, 2048)
CP_KS = CURVE_KS[:7]
BASE_ALPHAS = (0.0, 0.5, 1.0, 1.5, 2.0)
ADDED_ALPHAS = (0.25, 0.75, 1.25, 1.75)
ALPHAS = tuple(j / 4 for j in range(9))
RHOS = tuple(j / 16 for j in range(1, 16))
CURVE_SEEDS = 32
HEAT_SEEDS = 8
EPOCH = 20261008


@lru_cache(maxsize=4)
def template(key):
    t = json.loads((ROOT / SOURCES[key]).read_text())
    supports = sorted({tuple(s) for r in t["requests"] for s in r["supports"]})
    index = {s: j for j, s in enumerate(supports)}
    counts = np.zeros((len(t["requests"]), len(supports)))
    for u, r in enumerate(t["requests"]):
        for s in r["supports"]:
            counts[u, index[tuple(s)]] += 1
    assert supports == [tuple(s) for s in t["supports"]]
    assert counts.sum() == t["expected_base_normalizer"]
    return {**t, "counts": counts}


def catalog(job):
    """Keep the original random streams while loading only the four fixed topologies."""
    key, k, seed = job["network"], job["K"], job["seed"]
    t = template(key)
    m = len(t["requests"])
    if job["phase"] == "curve" and key in {"pair", "femto", "abilene"}:
        code = {"pair": 6, "femto": 13, "abilene": 25}[key]
        rng = np.random.default_rng(
            np.random.SeedSequence([20261009, 20, code, 1, k, seed])
        )
        raw = rng.exponential(size=(k, m))
    elif job["phase"] == "heat" and key in {"pair", "femto"}:
        code = {"pair": 1, "femto": 4}[key]
        raw = np.array(
            [
                np.random.default_rng(
                    np.random.SeedSequence([20261007, 20, code, seed, i])
                ).exponential(size=m)
                for i in range(k)
            ]
        )
    else:
        raw = np.random.default_rng(
            np.random.SeedSequence(
                [
                    EPOCH,
                    30 if job["phase"] == "curve" else 40,
                    NETWORKS.index(key),
                    k if job["phase"] == "curve" else 0,
                    job["seed"],
                ]
            )
        ).exponential(size=(k, len(t["requests"])))
    gains = np.einsum("iu,us->is", raw, t["counts"]) / t["expected_base_normalizer"]
    gains *= np.arange(1, k + 1)[:, None] ** (-job["alpha"])
    instance = CoverageInstance(
        (int(job["rho"] * k),) * t["N"],
        k,
        tuple(
            CoverageTerm(i, tuple(s), float(gains[i, j]))
            for i in range(k)
            for j, s in enumerate(t["supports"])
            if gains[i, j] > 0
        ),
        f"four_{key}",
    )
    meta = dict(
        demand_sha256=digest(raw.tolist()),
        expected_base_normalizer=t["expected_base_normalizer"],
        law="exp",
        alpha=job["alpha"],
        rho=job["rho"],
        sampling="independent per K; alpha/rho paired within heat-map seed",
        normalization="fixed expected unranked full-service optional gain=1; unnormalized Zipf ranks",
    )
    return instance, meta, raw, t


def hard_exactification(instance, core, limit=20.0):
    """Full-mask regret fixing; omitted configurations cannot improve a witness.

    A feasible repair establishes I>=A. Independently exhaustive pricing gives
    dual_upper>=C. Thus every optimum has each nonnegative configuration regret
    <=dual_upper-A. Retain ALL such masks (with a floating safety allowance),
    and optimize the remaining configuration IP. This is not a residual-only
    rounding heuristic. Unresolved MILPs retain the repaired lower bound.
    """
    started = time.perf_counter()
    n, k = instance.node_count, instance.item_count
    conf = dict(
        objective=core["C"],
        support=core["CONF_support"],
        prices=np.array(core["CONF_prices"]),
        content_duals=np.array(core["CONF_content_duals"]),
        mixed_contents=core["CONF_diagnostics"]["mixed_contents"],
    )
    repair = repair_conf(instance, conf)
    pricing = ExhaustivePricing(instance)
    prices = conf["prices"]
    mask_prices = np.sum(pricing.bits * prices, axis=1)
    values = np.array([pricing.values_for(i) for i in range(k)])
    scores = values - mask_prices
    phi = scores.max(axis=1)
    dual = float(phi.sum() + np.dot(prices, instance.capacities))
    allowance = 1e-9 * (k + n + 1)
    upper_c = max(core["C"], dual) + allowance
    lower = float(repair["objective"])
    assert lower <= upper_c
    regrets = phi[:, None] - scores
    rhs = np.r_[instance.capacities, np.ones(k)]
    witness = repair["placement"]

    def solve_columns(ii, masks, seconds):
        # Vectorized sparse assembly also handles a broad near-price frontier.
        var, cache = np.nonzero(pricing.bits[masks])
        rows = np.r_[cache, n + ii, np.arange(n)]
        cols = np.r_[var, np.arange(len(ii)), len(ii) + np.arange(n)]
        matrix = coo_matrix(
            (np.ones(len(rows)), (rows, cols)), shape=(n + k, len(ii) + n)
        ).tocsr()
        objective = np.r_[regrets[ii, masks], prices]
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Unrecognized options")
            return milp(
                objective,
                integrality=np.r_[np.ones(len(ii)), np.zeros(n)],
                bounds=Bounds(0, np.r_[np.ones(len(ii)), instance.capacities]),
                constraints=LinearConstraint(matrix, rhs, rhs),
                options=dict(
                    threads=1,
                    time_limit=max(0.001, seconds),
                    mip_rel_gap=0.0,
                    mip_abs_gap=1e-10,
                    mip_feasibility_tolerance=1e-9,
                ),
            )

    def read_witness(result, ii, masks):
        if result.x is None:
            return None
        chosen = np.flatnonzero(result.x[: len(ii)] > 0.5)
        if len(chosen) == k and len(set(ii[chosen])) == k:
            trial = np.zeros((n, k), dtype=int)
            for col in chosen:
                trial[:, ii[col]] = pricing.bits[masks[col]]
            if np.all(trial.sum(axis=1) <= instance.capacities):
                return trial
        return None

    # Improve A using a SMALL heuristic pool before doing the COMPLETE fixing.
    # Include the existing feasible witness; do not use a restricted optimum as I.
    nearest = np.argpartition(regrets, min(7, regrets.shape[1] - 1), axis=1)[:, :8]
    pool = {(i, int(mask)) for i in range(k) for mask in nearest[i]}
    pool.update((int(i), int(mask)) for i, mask, _ in conf["support"])
    pool.update((i, sum(1 << v for v in range(n) if witness[v, i])) for i in range(k))
    pool = np.array(sorted(pool), dtype=int)
    preliminary = solve_columns(pool[:, 0], pool[:, 1], min(8.0, limit / 4))
    improved = read_witness(preliminary, pool[:, 0], pool[:, 1])
    if improved is not None:
        value = instance.value(improved)
        if value > lower:
            witness, lower = improved, value
    improved_repair_value = lower
    epsilon = upper_c - lower
    ii, masks = np.where(regrets <= epsilon + allowance)
    result = solve_columns(ii, masks, limit - (time.perf_counter() - started))
    trial = read_witness(result, ii, masks)
    if trial is not None:
        value = instance.value(trial)
        if value >= lower:
            witness, lower = trial, value
    cost_bound = getattr(result, "mip_dual_bound", None)
    upper = upper_c
    if cost_bound is not None and np.isfinite(cost_bound):
        upper = min(upper_c, dual - float(cost_bound) + allowance)
    assert upper >= lower - allowance
    upper = max(upper, lower)
    exact = result.status == 0 and upper - lower <= 2 * allowance + 1e-8
    hard_masks = [sum(1 << v for v in range(n) if witness[v, i]) for i in range(k)]
    return dict(
        I=lower if exact else None,
        I_lower=lower,
        I_upper=upper,
        I_exact=bool(exact),
        I_status="optimal" if exact else "interval",
        I_runtime=time.perf_counter() - started,
        I_mip_gap=getattr(result, "mip_gap", None),
        I_nodes=getattr(result, "mip_node_count", None),
        I_message=result.message,
        hard_masks=hard_masks,
        initial_repair_value=repair["objective"],
        improved_repair_value=improved_repair_value,
        preliminary_columns=len(pool),
        fixing_epsilon=epsilon,
        exhaustive_dual_upper=upper_c,
        numerical_allowance=allowance,
        retained_columns=len(ii),
        min_excluded_regret=float(np.min(regrets[regrets > epsilon + allowance]))
        if np.any(regrets > epsilon + allowance)
        else None,
        mixed_contents=conf["mixed_contents"],
        corrections=repair["number_of_corrections"],
        method="exhaustive reduced-regret fixing + residual configuration IP",
        Delta_P_lower=max(0.0, core["C"] - upper),
        Delta_P_upper=max(0.0, core["C"] - lower),
        Delta_P_raw=core["C"] - lower if exact else None,
    )
