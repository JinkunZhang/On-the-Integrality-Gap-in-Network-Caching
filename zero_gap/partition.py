"""One catalog includes global and every local solve under its original deadline."""

import itertools
import time
import warnings

import numpy as np

from .finite_partition_validation import audited_ip, audited_lp, digest, instance
from .partition_totalgap_scaling import (
    catalog,
    generate,
    metrics,
    physical_objective,
    unresolved_metrics,
)


def controlled(j, b):
    blocks = [list(range(c * b, (c + 1) * b)) for c in range(j)]
    supports = []
    gains = []
    kinds = []

    def add(s, g, kind):
        supports.append(sorted(s))
        gains.append(g)
        kinds.append(kind)

    for block in blocks:
        for pair in itertools.combinations(block, 2):
            add(pair, 1.0, "internal_pair")
        for t in range(b - 1):
            add(
                (block[t], block[(t + 1) % (b - 1)], block[-1]), 0.65, "internal_triple"
            )
    neighbors = [(0, 1)] if j == 2 else [(c, (c + 1) % j) for c in range(j)]
    for l, r in neighbors:
        for t in range(2):
            add((l * b + t, r * b + b - 2 + t), 0.5, "crossing_pair")
    owner = {v: c for c, block in enumerate(blocks) for v in block}
    cross = [f for f, s in enumerate(supports) if len({owner[v] for v in s}) > 1]
    net = dict(
        N=j * b,
        J=j,
        b=b,
        supports=supports,
        requester_factor=list(range(len(supports))),
        requester_savings=gains,
        requester_kinds=kinds,
        boundary_rule="two weight0.5 pair supports per adjacent ring interface; incoming/outgoing cache sets disjoint",
    )
    part = dict(
        blocks=blocks,
        crossing_factors=cross,
        expected_crossing_fraction=sum(gains[f] for f in cross) / sum(gains),
        internal_factors=[
            [f for f, s in enumerate(supports) if set(s) <= set(block)]
            for block in blocks
        ],
    )
    return net, part


def run(job, record, checkpoint, left):
    if "condition" in job:
        net, part = coupling_cases()[job["condition"]]
    elif job.get("family", "original") == "original":
        net, part = generate(job["N"])
    else:
        net, part = controlled(job["J"], job["b"])
    raw = catalog(net, job["K"], job["rho"], job["alpha"], job["seed"])
    record.update(
        network=net,
        partition=part,
        input=raw,
        input_sha256=digest(raw),
        demand_sha256=raw["demand_sha256"],
        network_sha256=digest(net),
        blocks=[],
    )
    begin = time.perf_counter()
    full = instance(net, raw)
    record["global"] = {}
    p = record["global"]
    p["full_instance_construction_wall_seconds"] = time.perf_counter() - begin
    begin = time.perf_counter()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options")
        p["lp"] = audited_lp(full, min(30, left()))
    p["LP_call_wall_seconds"] = time.perf_counter() - begin
    checkpoint()
    if p["lp"]["status"] != "CERTIFIED":
        record["status"] = "UNRESOLVED"
        return
    fallback = np.zeros((net["N"], job["K"]), int)
    for v, c in enumerate(raw["capacities"]):
        fallback[v, np.argsort(-np.asarray(p["lp"]["y"])[v], kind="stable")[:c]] = 1
    p.update(
        available_IP_interval=[
            float(physical_objective(net, raw, fallback)),
            p["lp"]["interval"][1],
        ],
        fallback_placement=fallback.tolist(),
    )
    checkpoint()

    def local(nodes):
        begin = time.perf_counter()
        sub = instance(net, raw, nodes)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Unrecognized options")
            lp = audited_lp(sub, min(30, left()))
            ip = (
                audited_ip(sub, left())
                if lp["status"] == "CERTIFIED"
                else {"status": "UNRESOLVED"}
            )
        if ip.get("feasible"):
            value = physical_objective(net, raw, ip["placement"], nodes)
            if str(value) != ip["recomputed_rational_objective"]:
                raise ValueError("independent block witness mismatch")
        return dict(
            nodes=nodes,
            lp=lp,
            ip=ip,
            complete_LP_IP_audit_wall_seconds=time.perf_counter() - begin,
        )

    time.perf_counter()
    for nodes in part["blocks"]:
        record["blocks"].append(local(nodes))
    checkpoint()
    if not all(
        b["lp"]["status"] == b["ip"]["status"] == "CERTIFIED" for b in record["blocks"]
    ):
        record["status"] = "UNRESOLVED"
        return
    record["stage"] = "global_IP"
    checkpoint()
    begin = time.perf_counter()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options")
        p["ip"] = audited_ip(full, left())
    p["IP_call_wall_seconds"] = time.perf_counter() - begin
    ip = p["ip"]
    if ip.get("feasible"):
        value = physical_objective(net, raw, ip["placement"])
        if str(value) != ip["recomputed_rational_objective"]:
            raise ValueError("independent global witness mismatch")
        p["available_IP_interval"][0] = max(p["available_IP_interval"][0], float(value))
    if ip.get("upper_bound") is not None:
        p["available_IP_interval"][1] = min(
            p["available_IP_interval"][1], ip["upper_bound"]
        )
    crossing = float(np.array(raw["factor_gains"])[:, part["crossing_factors"]].sum())
    begin = time.perf_counter()
    record["metrics"] = (
        metrics if ip["status"] == "CERTIFIED" else unresolved_metrics
    )(p, record["blocks"], crossing)
    record["reconstruction_aggregation_wall_seconds"] = time.perf_counter() - begin
    record["crossing_offered_gain_fraction"] = crossing / float(
        np.array(raw["factor_gains"]).sum()
    )
    record["boundary_hitting_cache_count"] = len(
        {net["supports"][f][0] for f in part["crossing_factors"]}
    )
    record["status"] = "CERTIFIED" if ip["status"] == "CERTIFIED" else "UNRESOLVED"
    checkpoint()


import copy
import math
from functools import lru_cache

BASE = "strength_03"


def partition(net, original):
    part = copy.deepcopy(original)
    owner = {v: j for j, b in enumerate(part["blocks"]) for v in b}
    part["crossing_factors"] = [
        f for f, s in enumerate(net["supports"]) if len({owner[v] for v in s}) > 1
    ]
    part["internal_factors"] = [
        [f for f, s in enumerate(net["supports"]) if set(s) <= set(b)]
        for b in part["blocks"]
    ]
    w = net["expected_factor_gains"]
    part.update(
        expected_crossing_gain=math.fsum(w[f] for f in part["crossing_factors"]),
        expected_total_gain=math.fsum(w),
    )
    part["expected_crossing_fraction"] = (
        part["expected_crossing_gain"] / part["expected_total_gain"]
    )
    return part


def interventions(net, part):
    """Select levels from gains/geometry ONLY, before any optimization."""
    assert net["requester_factor"] == list(range(len(net["supports"])))
    xy = np.array(net["coordinates"])
    users = [xy[s].mean(axis=0).tolist() for s in net["supports"]]
    a = math.fsum(
        net["expected_factor_gains"][f] for fs in part["internal_factors"] for f in fs
    )
    b = math.fsum(net["expected_factor_gains"][f] for f in part["crossing_factors"])
    baseline = 100 * b / (a + b)
    conditions = []
    series = {"strength": [], "reach": []}
    for index, target in enumerate(
        [0.0, 2.0, 4.0, baseline, 8.0, 10.0, 13.0, 16.0, 20.0, 25.0, 30.0]
    ):
        lam = 1.0 if index == 3 else a / b * (target / 100) / (1 - target / 100)
        n = copy.deepcopy(net)
        n["requester_coordinates"] = users
        for f in part["crossing_factors"]:
            n["requester_savings"][f] *= lam
            n["expected_factor_gains"][f] *= lam
        p = partition(n, part)
        cid = f"strength_{index:02d}"
        conditions.append(
            dict(
                id=cid,
                intervention="strength",
                lambda_value=lam,
                target_eta_percent=target,
                network=n,
                partition=p,
                local_reference=BASE,
            )
        )
        series["strength"].append(cid)
    distances = []
    for block, fs in zip(part["blocks"], part["internal_factors"]):
        external = sorted(set(range(net["N"])) - set(block))
        for f in fs:
            near = min(float(np.linalg.norm(xy[v] - users[f])) for v in external)
            distances.append((near, f))
    levels = [(0.0, baseline)]
    cross = b
    for radius, f in sorted(distances):
        cross += net["expected_factor_gains"][f]
        levels.append((radius, 100 * cross / (a + b)))
    series["reach"].append(BASE)
    selected = []
    for index, target in enumerate([10.0, 15.0, 20.0, 25.0, 30.0], 1):
        radius, eta = min(
            (v for v in levels if v[1] <= 30.0), key=lambda v: abs(v[1] - target)
        )
        n = copy.deepcopy(net)
        n["requester_coordinates"] = users
        for block, fs in zip(part["blocks"], part["internal_factors"]):
            external = sorted(set(range(net["N"])) - set(block))
            for f in fs:
                eligible = sorted(
                    (float(np.linalg.norm(xy[v] - users[f])), v) for v in external
                )
                added = [v for distance, v in eligible if distance <= radius][:2]
                n["supports"][f] = sorted(set(n["supports"][f]) | set(added))
        n["requester_supports"] = copy.deepcopy(n["supports"])
        p = partition(n, part)
        assert math.isclose(100 * p["expected_crossing_fraction"], eta)
        cid = f"reach_{index:02d}"
        assert radius not in selected
        selected.append(radius)
        conditions.append(
            dict(
                id=cid,
                intervention="reach",
                radius=radius,
                target_eta_percent=target,
                network=n,
                partition=p,
                local_reference=cid,
            )
        )
        series["reach"].append(cid)
    return conditions, series


@lru_cache(maxsize=1)
def coupling_cases():
    # Serialize the baseline to break shared list references in the generator.
    import json

    net, part = json.loads(json.dumps(generate(32)))
    conditions, _ = interventions(net, part)
    return {c["id"]: (c["network"], c["partition"]) for c in conditions}


def solve(job):
    deadline = time.monotonic() + 900
    record = {}
    run(job, record, lambda: None, lambda: max(0.001, deadline - time.monotonic()))
    if record["status"] != "CERTIFIED":
        raise RuntimeError(record["status"])
    return dict(
        accuracy_percent=record["metrics"]["accuracy_percent"],
        global_gap=record["metrics"]["global_gap"],
        local_prediction=record["metrics"]["local_prediction"],
        crossing_fraction=record["crossing_offered_gain_fraction"],
    )
