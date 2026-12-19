import warnings

import networkx as nx
import numpy as np

from .abilene_shortest_path import template
from .catalog_convergence_family import digest
from .conf_solver import _master
from .general_coverage import CoverageInstance, CoverageTerm, solve_capped_lp

K = 512
P_VALUES = [j / 10 for j in range(6)]
BITS = (np.arange(2048)[:, None] >> np.arange(11)) & 1


def routes(p, routing_id, pilot=False):
    baseline = template()
    graph = nx.Graph(baseline["graph_edges"])
    d = nx.single_source_shortest_path_length(graph, 10)
    rng = np.random.default_rng(
        np.random.SeedSequence(
            [20261009, 901, int(round(10 * p)), routing_id, int(pilot)]
        )
    )
    paths = []
    eligible = 0
    deviations = 0
    for u in range(11):
        path = [u]
        while path[-1] != 10:
            v = path[-1]
            canonical = int(baseline["next_hop"][str(v)])
            choices = sorted(
                w for w in graph[v] if w != canonical and d[w] <= d[v] and w not in path
            )
            eligible += bool(choices)
            w = int(rng.choice(choices)) if choices and rng.random() < p else canonical
            deviations += int(w != canonical)
            assert w not in path and graph.has_edge(v, w) and d[w] <= d[v]
            path.append(w)
        paths.append(path + [11])
    if p == 0:
        assert paths == [r["path"] for r in baseline["requests"]]
    supports = sorted(
        {tuple(sorted(path[: j + 1])) for path in paths for j in range(len(path) - 1)}
    )
    idx = {s: j for j, s in enumerate(supports)}
    counts = np.zeros((11, len(supports)), dtype=int)
    for u, path in enumerate(paths):
        for j in range(len(path) - 1):
            counts[u, idx[tuple(sorted(path[: j + 1]))]] += 1
    suffixes = {}
    disagreements = 0
    for path in paths:
        for j, v in enumerate(path[:-1]):
            suffix = tuple(path[j:])
            disagreements += int(v in suffixes and suffix not in suffixes[v])
            suffixes.setdefault(v, set()).add(suffix)
    hops = np.array([len(path) - 1 for path in paths])
    diag = dict(
        eligible_decisions=eligible,
        noncanonical_hops=deviations,
        noncanonical_fraction=deviations / float(sum(hops) - 11),
        suffix_disagreements=disagreements,
        mean_path_length=float(hops.mean()),
        mean_path_stretch=float(
            np.mean(hops / np.array([r["actual_hops"] for r in baseline["requests"]]))
        ),
        expected_offered_gain=float(
            counts.sum() / baseline["expected_base_normalizer"]
        ),
    )
    return dict(
        paths=paths,
        supports=supports,
        counts=counts,
        diagnostics=diag,
        routing_sha256=digest(paths),
        normalizer=baseline["expected_base_normalizer"],
    )


def instance(t, routing_id, demand_id, pilot=False, k=K):
    # Paired across p, independent across routing IDs and within-template catalogs.
    rng = np.random.default_rng(
        np.random.SeedSequence([20261009, 902, routing_id, demand_id, int(pilot)])
    )
    raw = rng.exponential(size=(k, 11))
    gains = np.einsum("iu,us->is", raw, t["counts"], optimize=False) / t["normalizer"]
    inst = CoverageInstance(
        (k // 4,) * 11,
        k,
        tuple(
            CoverageTerm(i, tuple(s), float(gains[i, j]))
            for i in range(k)
            for j, s in enumerate(t["supports"])
        ),
        "abilene_request_specific_deviation",
    )
    hit = np.array([np.any(BITS[:, s], axis=1) for s in t["supports"]], dtype=float)
    values = np.einsum("is,sm->im", gains, hit, optimize=False)
    # Independent route first-hit evaluator over all configurations, not supports.
    saved = np.zeros((11, 2048))
    for u, path in enumerate(t["paths"]):
        misses = np.ones(2048, dtype=bool)
        spent = np.zeros(2048)
        for v in path[:-1]:
            misses &= ~BITS[:, v].astype(bool)
            spent += misses
        saved[u] = len(path) - 1 - spent
    physical = np.einsum("iu,um->im", raw, saved, optimize=False) / t["normalizer"]
    assert np.max(np.abs(values - physical)) < 1e-12
    return inst, raw, gains, values


def conf_exact(inst, lp, values):
    columns = []
    for i, y in enumerate(lp["y"].T):
        fixed = np.flatnonzero(y >= 1 - 1e-7)
        frac = np.flatnonzero((y > 1e-7) & (y < 1 - 1e-7))
        base = sum(1 << int(v) for v in fixed)
        choices = range(1 << len(frac)) if len(frac) <= 8 else (0, (1 << len(frac)) - 1)
        masks = {0, base}
        for c in choices:
            masks.add(
                base | sum(1 << int(v) for j, v in enumerate(frac) if c & (1 << j))
            )
        columns.extend((i, m) for m in sorted(masks))
    seen = set(columns)
    for iteration in range(500):
        master = _master(
            inst,
            columns,
            column_values=[values[i, m] for i, m in columns],
            native_threads=1,
        )
        net = (
            values
            - np.einsum("mv,v->m", BITS, master["prices"], optimize=False)[None, :]
        )
        best = net.argmax(axis=1)
        phi = net[np.arange(inst.item_count), best]
        reduced = phi - master["content_duals"]
        lower = master["objective"]
        upper = float(phi.sum() + np.dot(master["prices"], inst.capacities))
        additions = [(i, int(best[i])) for i in np.flatnonzero(reduced > 1e-10)]
        if upper - lower <= 1e-8:
            assert upper >= lower - 1e-7
            mass = np.zeros(inst.item_count)
            loads = np.zeros(11)
            obj = 0.0
            for i, m, w in master["full_support"]:
                mass[i] += w
                loads += w * BITS[m]
                obj += w * values[i, m]
            residual = max(
                float(np.max(np.abs(mass - 1))),
                float(max(0, np.max(loads - inst.capacities))),
                abs(obj - lower),
            )
            assert residual <= 1e-7
            return dict(
                C=lower,
                C_upper=upper,
                iterations=iteration + 1,
                columns=len(columns),
                prices=master["prices"],
                phi=phi,
                law=master["full_support"],
                max_reduced_cost=float(reduced.max()),
                primal_error=residual,
                dual_width=upper - lower,
            )
        if not additions or any(key in seen for key in additions):
            raise ValueError("pricing stagnation")
        seen.update(additions)
        columns.extend(additions)
    raise RuntimeError("CONF iteration limit")


def solve(job):
    p, rid, did = job["p"], job["routing_id"], job["demand_id"]
    pilot = False
    t = routes(p, rid, pilot)
    inst, raw, gains, values = instance(t, rid, did, pilot)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options")
        lp = solve_capped_lp(inst, method="highs-ds", native_threads=1, time_limit=180)
        assert lp["status"] == "optimal"
        errors = {
            key: lp["residuals"][key]
            for key in (
                "capacity",
                "lower",
                "upper",
                "all_linear_rows",
                "variable_bounds",
            )
        }
        errors["objective"] = abs(lp["objective"] - inst.capped_value(lp["y"]))
        assert max(errors.values()) <= 1e-7
        conf = conf_exact(inst, lp, values)
    U = lp["objective"]
    C = conf["C"]
    assert C <= U + 1e-7
    if p == 0:
        assert abs(U - C) <= 1e-7
    return dict(U=U, C=C, d_hat=0.0 if p == 0 else max(0.0, U - C) / K)
