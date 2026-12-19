import hashlib
import json
import math
import time
import warnings
from fractions import Fraction as Q

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from .conf_solver import _master
from .general_coverage import CoverageInstance, CoverageTerm, _model

RULES = dict(certificate_max_width=2e-5)


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def plain(x):
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return plain(x.tolist())
    if isinstance(x, np.generic):
        return plain(x.item())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def instance(network, raw, block=None):
    nodes = list(range(network["N"])) if block is None else block
    remap = {v: j for j, v in enumerate(nodes)}
    retained = [
        f for f, s in enumerate(network["supports"]) if all(v in remap for v in s)
    ]
    return CoverageInstance(
        tuple(raw["capacities"][v] for v in nodes),
        raw["K"],
        tuple(
            CoverageTerm(
                i,
                tuple(remap[v] for v in network["supports"][f]),
                raw["factor_gains"][i][f],
            )
            for i in range(raw["K"])
            for f in retained
        ),
        "finite_spatial_validation",
    )


def dimension(inst):
    obj, a, b = _model(inst)
    return dict(
        variables=len(obj),
        binary_variables=inst.node_count * inst.item_count,
        constraints=len(b),
        nonzeros=a.nnz,
    )


def audited_lp(inst, limit=90):
    started = time.perf_counter()
    obj, a, b = _model(inst)
    result = linprog(
        obj,
        A_ub=a,
        b_ub=b,
        bounds=(0, 1),
        method="highs-ds",
        options=dict(
            time_limit=limit,
            threads=1,
            primal_feasibility_tolerance=1e-9,
            dual_feasibility_tolerance=1e-9,
        ),
    )
    base = dict(
        status="UNRESOLVED",
        solver_status=int(result.status),
        message=result.message,
        runtime=time.perf_counter() - started,
        dimensions=dimension(inst),
    )
    if not result.success:
        return base
    n, k = inst.node_count, inst.item_count
    y = np.clip(result.x[: n * k].reshape(n, k), 0, 1)
    loads = y.sum(axis=1)
    scale = min(
        [1.0]
        + [
            inst.capacities[v] / load
            for v, load in enumerate(loads)
            if load > inst.capacities[v]
        ]
    )
    y *= scale
    # Exact binary-rational evaluation of a feasible primal and a box dual.
    yf = [[Q(float(x)) for x in row] for row in y]
    loadq = [sum(row) for row in yf]
    sq = min(
        [Q(1)]
        + [
            Q(inst.capacities[v]) / load
            for v, load in enumerate(loadq)
            if load > inst.capacities[v]
        ]
    )
    yf = [[sq * x for x in row] for row in yf]
    lower = sum(
        Q(t.gain) * min(Q(1), sum(yf[v][t.content] for v in t.support))
        for t in inst.terms
    )
    lam = [max(Q(0), Q(float(-x))) for x in result.ineqlin.marginals]
    costs = [[lam[v] for i in range(k)] for v in range(n)]
    upper = sum(lam[v] * inst.capacities[v] for v in range(n))
    for r, t in enumerate(inst.terms):
        z = lam[n + r]
        upper += max(Q(0), Q(t.gain) - z)
        for v in t.support:
            costs[v][t.content] -= z
    upper += sum(max(Q(0), -x) for row in costs for x in row)
    width = float(upper - lower)
    if width > RULES["certificate_max_width"] or width < 0:
        raise RuntimeError("LP rational bracket failed")
    return {
        **base,
        "status": "CERTIFIED",
        "objective": float(-result.fun),
        "interval": [float(lower), float(upper)],
        "rational_interval": [str(lower), str(upper)],
        "y": y.tolist(),
        "inequality_prices": [float(x) for x in lam],
        "primal_feasible_scale": float(sq * Q(scale)),
        "solver_residual": float(max(0, np.max(a @ result.x - b))),
        "runtime": time.perf_counter() - started,
        "solver_runtime": base["runtime"],
        "certificate_width": width,
    }


def conf_bracket(inst, result, exhaustive=False):
    n, k = inst.node_count, inst.item_count
    laws = [{} for _ in range(k)]
    for i, s, x in result["full_support"]:
        laws[i][s] = max(Q(0), Q(float(x)))
    for row in laws:
        mass = sum(row.values())
        if mass <= 0:
            raise RuntimeError("CONF content lost all normalization mass")
        for s in row:
            row[s] /= mass
    loads = [
        sum(x for row in laws for s, x in row.items() if s & (1 << v)) for v in range(n)
    ]
    scale = min(
        [Q(1)]
        + [
            Q(inst.capacities[v]) / x
            for v, x in enumerate(loads)
            if x > inst.capacities[v]
        ]
    )
    values = {}
    terms_by_content = [
        [
            (sum(1 << v for v in inst.terms[r].support), Q(inst.terms[r].gain))
            for r in indices
        ]
        for indices in inst.compiled["by_content"]
    ]

    def value(i, s):
        if (i, s) not in values:
            values[i, s] = sum(gain for mask, gain in terms_by_content[i] if s & mask)
        return values[i, s]

    lower = scale * sum(
        x * value(i, s) for i, row in enumerate(laws) for s, x in row.items()
    )
    prices = [max(Q(0), Q(float(p))) for p in result["prices"]]
    if exhaustive:
        maxima = [
            max(
                value(i, s) - sum(prices[v] for v in range(n) if s & (1 << v))
                for s in range(1 << n)
            )
            for i in range(k)
        ]
        certificate = [
            dict(content=i, exact=True, method="exhaustive", dual_bound=float(z))
            for i, z in enumerate(maxima)
        ]
        kind = "exact rational exhaustive dual"
    else:
        raise ValueError("The triangle uses exhaustive pricing")
    upper = sum(prices[v] * inst.capacities[v] for v in range(n)) + sum(maxima)
    width = float(upper - lower)
    if not 0 <= width <= RULES["certificate_max_width"]:
        raise RuntimeError("CONF interval too wide: " + str(width))
    return dict(
        interval=[float(lower), float(upper)],
        rational_interval=[str(lower), str(upper)],
        certificate_width=width,
        certificate_kind=kind,
        feasible_mixture_scale=str(scale),
        normalized_laws=[{str(s): str(x) for s, x in row.items()} for row in laws],
        content_priced_upper_bounds=[str(x) for x in maxima],
        capacity_prices=[str(x) for x in prices],
        pricing_certificate=certificate,
        recomputed_primal_objective=float(lower),
        dual_upper=float(upper),
    )


def audited_conf(inst, lp, limit=90, checkpoint=None):
    started = time.perf_counter()
    if inst.node_count <= 8:
        columns = [
            (i, s) for i in range(inst.item_count) for s in range(1 << inst.node_count)
        ]
        result = _master(inst, columns, native_threads=1, time_limit=limit)
        result.update(
            method="explicit",
            iterations=1,
            pricing_calls=inst.item_count,
            generated_columns=len(columns),
        )
    else:
        raise ValueError("Explicit CONF is limited to eight caches")
    cert = conf_bracket(inst, result, exhaustive=inst.node_count <= 8)
    return plain(
        {
            **result,
            **cert,
            "status": "CERTIFIED",
            "runtime": time.perf_counter() - started,
            "dimensions": dict(
                variables=result["columns"],
                constraints=inst.node_count + inst.item_count,
            ),
            "mixed_contents": result["mixed_contents"],
        }
    )


def audited_ip(inst, limit=90, conf=None, repair_placement=None):
    started = time.perf_counter()
    obj, a, b = _model(inst)
    len(b)
    regret_certificate = None
    if conf is not None:
        from scipy.sparse import coo_matrix, vstack

        # Valid per-content priced coverage cuts. These do not restrict any
        # hard-feasible placement; they tighten the compact LP upper bound to
        # the certified configuration dual without enumerating placements.
        prices = np.array([float(Q(x)) for x in conf["capacity_prices"]])
        rows = []
        cols = []
        data = []
        for i in range(inst.item_count):
            for v, p in enumerate(prices):
                rows.append(i)
                cols.append(v * inst.item_count + i)
                data.append(-p)
        for r, t in enumerate(inst.terms):
            rows.append(t.content)
            cols.append(inst.node_count * inst.item_count + r)
            data.append(t.gain)
        cuts = coo_matrix(
            (data, (rows, cols)), shape=(inst.item_count, len(obj))
        ).tocsr()
        a = vstack([a, cuts], format="csr")
        rhs = np.array([float(Q(x)) for x in conf["content_priced_upper_bounds"]])
        b = np.r_[b, np.nextafter(rhs, np.inf) + 1e-8]
        if repair_placement is not None:
            # I >= A and C_dual-I = sum of nonnegative configuration
            # regrets + priced capacity slack. Hence every integer optimum
            # has each content's regret <= C_dual-A. These lower priced-gain
            # cuts preserve ALL optimal hard placements, not every poor one.
            hard = np.asarray(repair_placement)
            assert hard.shape == (inst.node_count, inst.item_count)
            assert np.all((hard == 0) | (hard == 1)) and np.all(
                hard.sum(axis=1) <= inst.capacities
            )
            aq = sum(
                Q(t.gain)
                for t in inst.terms
                if any(hard[v, t.content] for v in t.support)
            )
            pq = [Q(x) for x in conf["capacity_prices"]]
            phi = [Q(x) for x in conf["content_priced_upper_bounds"]]
            epsilon = (
                sum(pq[v] * inst.capacities[v] for v in range(inst.node_count))
                + sum(phi)
                - aq
            )
            assert epsilon >= 0
            targets = np.array([float(z - epsilon) - 1e-7 for z in phi])
            assert all(Q(float(t)) < z - epsilon for t, z in zip(targets, phi))
            a = vstack([a, -cuts], format="csr")
            b = np.r_[b, -targets]
            regret_certificate = dict(
                repair_placement=hard.tolist(),
                repair_rational_objective=str(aq),
                epsilon_rational=str(epsilon),
                lower_priced_gain_targets=targets.tolist(),
                guard=1e-7,
                all_optimal_hard_placements_preserved=True,
            )
    integer = np.zeros(len(obj), np.uint8)
    integer[: inst.node_count * inst.item_count] = 1
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options")
        result = milp(
            obj,
            integrality=integer,
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(a, -np.inf, b),
            options=dict(
                time_limit=limit,
                threads=1,
                mip_rel_gap=0.0,
                mip_abs_gap=1e-9,
                mip_feasibility_tolerance=1e-9,
            ),
        )
    record = dict(
        status="UNRESOLVED",
        solver_status=int(result.status),
        message=result.message,
        runtime=time.perf_counter() - started,
        dimensions=dimension(inst),
        mip_gap=getattr(result, "mip_gap", None),
        nodes=getattr(result, "mip_node_count", None),
    )
    record.update(
        priced_content_cuts=inst.item_count if conf is not None else 0,
        dimensions={**record["dimensions"], "constraints": len(b), "nonzeros": a.nnz},
        cuts_preserve_all_integer_placements=regret_certificate is None,
        cuts_preserve_all_optimal_integer_placements=True,
        conditioning="Uses already certified CONF prices for valid cuts"
        if conf is not None
        else "standalone compact IP",
    )
    if regret_certificate is not None:
        record["optimality_preserving_regret_cut_certificate"] = regret_certificate
    bound = getattr(result, "mip_dual_bound", None)
    record["upper_bound"] = (
        None if bound is None or not math.isfinite(bound) else -float(bound) + 1e-8
    )
    if result.x is not None:
        y = result.x[: inst.node_count * inst.item_count].reshape(
            inst.node_count, inst.item_count
        )
        x = np.rint(y).astype(int)
        # A rounded, independently feasible hard placement is a valid lower
        # bound even if the solver's raw integrality residual is slightly large.
        feasible = (
            np.min(x) >= 0
            and np.max(x) <= 1
            and np.all(x.sum(axis=1) <= inst.capacities)
        )
        record.update(
            placement=x.tolist(),
            feasible=bool(feasible),
            integrality_residual=float(np.max(np.abs(x - y))),
        )
        if feasible:
            physical = sum(
                Q(t.gain) for t in inst.terms if any(x[v, t.content] for v in t.support)
            )
            record.update(
                incumbent=float(physical),
                recomputed_rational_objective=str(physical),
                objective_disagreement=abs(float(physical) + result.fun),
            )
    if record.get("incumbent") is not None and record["upper_bound"] is not None:
        width = record["upper_bound"] - record["incumbent"]
        record.update(
            interval=[record["incumbent"], record["upper_bound"]],
            certificate_width=width,
        )
        if (
            result.status == 0
            and record["objective_disagreement"] <= RULES["certificate_max_width"]
            and -1e-9 <= width <= RULES["certificate_max_width"]
        ):
            record.update(
                status="CERTIFIED",
                objective=record["incumbent"],
                certificate_kind="hard-feasible rational witness + floating MILP global bound (1e-8 allowance)",
            )
    return plain(record)
