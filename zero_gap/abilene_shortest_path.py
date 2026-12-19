"""Single-ingress Abilene control, with a common shortest-path forwarding tree.

Keep the historical 11-node/14-link backbone and external source attached to
New York (10). All costs are one; this is synthetic demand on a real topology,
not a measured workload. Equal-hop ties use the smallest downstream label,
fixed before any demand is sampled. No multi-access, detours, or quiet users.
"""

from functools import lru_cache

import networkx as nx
import numpy as np

from .catalog_convergence_family import (
    ABILENE_EDGES,
    ABILENE_LABELS,
    ABILENE_PROVENANCE,
    digest,
)
from .general_coverage import CoverageInstance, CoverageTerm


@lru_cache(maxsize=1)
def template():
    graph = nx.Graph(ABILENE_EDGES)
    distances = nx.single_source_shortest_path_length(graph, 10)
    next_hop = {
        v: min(w for w in graph[v] if distances[w] == distances[v] - 1)
        for v in graph
        if v != 10
    }
    requests = []
    for u in range(11):
        path = [u]
        while path[-1] != 10:
            path.append(next_hop[path[-1]])
        path.append(11)
        supports = [sorted(path[: j + 1]) for j in range(len(path) - 1)]
        requests.append(
            dict(
                access=[u],
                path=path,
                supports=supports,
                shortest_hops=distances[u] + 1,
                actual_hops=len(path) - 1,
            )
        )
    supports = sorted({tuple(s) for request in requests for s in request["supports"]})
    index = {s: j for j, s in enumerate(supports)}
    counts = np.zeros((11, len(supports)), dtype=int)
    for u, request in enumerate(requests):
        for support in request["supports"]:
            counts[u, index[tuple(support)]] += 1
    data = dict(
        N=11,
        labels=list(ABILENE_LABELS),
        graph_edges=[list(e) for e in ABILENE_EDGES],
        provenance=ABILENE_PROVENANCE,
        external_source=11,
        egress=10,
        costs="unit",
        next_hop={str(v): w for v, w in sorted(next_hop.items())},
        tie_rule="smallest-label neighbor at one smaller distance to egress",
        requests=requests,
        supports=[list(s) for s in supports],
        expected_base_normalizer=float(counts.sum()),
        k_access=1,
        delta=0,
        suffix_violation_meetings=0,
        C_exact_structure="directed prefixes in one rooted forwarding tree; U=C",
        P_exact_structure="not assumed; must be certified for each catalog",
    )
    data["template_sha256"] = digest(data)
    return {**data, "counts": counts}


def catalog(k, seed, rho=0.5, alpha=0.0):
    if int(k) != k or k < 1 or not 0 < rho < 1 or not np.isfinite(alpha) or alpha < 0:
        raise ValueError("invalid catalog parameters")
    t = template()
    raw = np.random.default_rng(
        np.random.SeedSequence([20261009, 120, k, seed])
    ).exponential(size=(k, 11))
    gains = np.einsum("iu,us->is", raw, t["counts"]) / t["expected_base_normalizer"]
    gains *= np.arange(1, k + 1)[:, None] ** (-alpha)
    instance = CoverageInstance(
        (int(rho * k),) * 11,
        k,
        tuple(
            CoverageTerm(i, tuple(s), float(gains[i, j]))
            for i in range(k)
            for j, s in enumerate(t["supports"])
        ),
        "abilene_shortest_path_single_source",
    )
    meta = dict(
        K=k,
        seed=seed,
        rho=rho,
        alpha=alpha,
        demand_sha256=digest(raw.tolist()),
        template_sha256=t["template_sha256"],
        demand="iid Exp(1) for each local requester/content; shared across route prefixes",
        normalization="fixed expected unranked full-service per-content gain=1; no K/realized normalization",
        seed_rule="SeedSequence([20261009,120,K,seed]); rho paired; independent across K",
    )
    return instance, meta, raw, t


def physical_value(raw, placement, alpha=0.0):
    """First-hit route savings, without looking at coverage supports or prices."""
    t = template()
    x = np.asarray(placement)
    if x.shape != (11, len(raw)) or np.any((x != 0) & (x != 1)):
        raise ValueError("physical evaluator needs a complete binary placement")
    savings = np.zeros_like(raw)
    for u, request in enumerate(t["requests"]):
        path = request["path"]
        missed = np.ones(len(raw), dtype=bool)
        spent = np.zeros(len(raw))
        for v in path[:-1]:
            missed &= ~x[v].astype(bool)
            spent += missed
        savings[:, u] = len(path) - 1 - spent
    return float(
        np.sum(raw * savings * np.arange(1, len(raw) + 1)[:, None] ** (-alpha))
        / t["expected_base_normalizer"]
    )


def conf_from_capped(instance, lp):
    """Realize capped marginals, then choose a basic optimal CONF master.

    Only fractionally placed contents need a marginal-constrained per-content
    LP. A restricted master containing these realizations reaches U; exhaustive
    pricing independently checks its dual against ALL configurations/contents.
    This avoids materializing K*2**11 columns in a full CONF LP.
    """
    from scipy.optimize import linprog

    from .conf_solver import ExhaustivePricing, _master
    from .repair_intervention import basic_support_audit

    if lp["status"] != "optimal":
        raise ValueError("optimal capped LP required")
    pricing = ExhaustivePricing(instance)
    values = np.array([pricing.values_for(i) for i in range(instance.item_count)])
    equality = np.vstack((np.ones(1 << instance.node_count), pricing.bits.T))
    columns, column_values = [], []
    for i, y in enumerate(lp["y"].T):
        if np.max(np.abs(y - np.rint(y))) <= 1e-7:
            mask = int(
                np.dot(np.rint(y).astype(int), 1 << np.arange(instance.node_count))
            )
            columns.append((i, mask))
            column_values.append(values[i, mask])
        else:
            result = linprog(
                -values[i],
                A_eq=equality,
                b_eq=np.r_[1.0, y],
                bounds=(0, None),
                method="highs-ds",
                options={
                    "primal_feasibility_tolerance": 1e-9,
                    "dual_feasibility_tolerance": 1e-9,
                },
            )
            if not result.success:
                raise ValueError("per-content realization failed")
            for mask in np.flatnonzero(result.x > 1e-8):
                columns.append((i, int(mask)))
                column_values.append(values[i, mask])
    conf = _master(instance, columns, column_values=column_values, native_threads=1)
    audit = basic_support_audit(instance, conf)
    # A restricted master's dual need not price omitted columns correctly.
    # The original capped-LP prices are globally valid because Fhat=F+ for
    # every marginal in this destination-routing model. Audit exhaustively.
    conf["restricted_master_prices"] = conf["prices"].copy()
    conf["prices"] = np.asarray(lp["cache_duals"])
    mask_prices = np.einsum("mv,v->m", pricing.bits, conf["prices"])
    phi = (values - mask_prices).max(axis=1)
    conf["content_duals"] = phi
    conf["price_source"] = (
        "original optimal capped LP; independently exhaustive full CONF dual certificate"
    )
    conf["residuals"]["complementarity"] = float(
        np.max(
            np.abs(
                conf["prices"]
                * (
                    np.asarray(instance.capacities)
                    - np.asarray(conf["residuals"]["loads"])
                )
            )
        )
    )
    errors = dict(
        primal_U_C=abs(conf["objective"] - lp["objective"]),
        exhaustive_dual=abs(
            float(phi.sum() + np.dot(conf["prices"], instance.capacities))
            - conf["objective"]
        ),
        support_regret=max(
            (
                abs(phi[i] - values[i, mask] + mask_prices[mask])
                for i, mask, _ in conf["support"]
            ),
            default=0.0,
        ),
        complementarity=conf["residuals"]["complementarity"],
    )
    if max(errors.values()) > 1e-7:
        raise ValueError(f"full optimal CONF certificate failed: {errors}")
    return conf, pricing, values, errors, audit


def expected_pool_minimum(losses, budget):
    """Exact expected minimum for a uniformly sampled subset without replacement.

    For sorted index j, P(j is the minimum)=C(H-j-1,m-1)/C(H,m).
    The recurrence avoids enormous binomial coefficients. Budget is capped at H.
    No choice of observed regret threshold or asymptotic distribution is needed.
    """
    losses = np.sort(np.asarray(losses, dtype=float))
    h = len(losses)
    if not h or budget < 1 or int(budget) != budget or not np.isfinite(losses).all():
        raise ValueError("finite nonempty losses and positive integer budget required")
    m = min(int(budget), h)
    if m == 1:
        return float(losses.mean())
    if m == h:
        return float(losses[0])
    probability = m / h
    expected = 0.0
    mass = 0.0
    for j in range(h - m + 1):
        expected += losses[j] * probability
        mass += probability
        if j < h - m:
            probability *= (h - j - m) / (h - j - 1)
    if abs(mass - 1.0) > 1e-10:
        raise ValueError("finite-pool probability mass failed")
    return float(expected)
