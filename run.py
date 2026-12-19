"""Solve one catalog for the chosen experiment and report the numerical result."""

import argparse
import json
import warnings

import numpy as np

from zero_gap import partition, repair, routing, triangle
from zero_gap.core_estimation import estimate_finite_catalog_core
from zero_gap.finite_partition_validation import (
    audited_conf,
    audited_ip,
    audited_lp,
    plain,
)
from zero_gap.four_network_catalog_study import NETWORKS, catalog, hard_exactification


def solve(job):
    kind = job.pop("experiment")
    if kind == "routing":
        return routing.solve(job)
    if kind == "repair":
        return repair.repair(job)
    if kind == "partition":
        return partition.solve(job)
    if kind == "triangle":
        instance, raw = triangle.build(job)
        lp = audited_lp(instance, 900)
        if lp["status"] != "CERTIFIED":
            raise RuntimeError(lp["status"])
        conf = audited_conf(instance, lp, 900)
        ip = audited_ip(instance, 900, conf=conf)
        if ip["status"] != "CERTIFIED":
            raise RuntimeError(ip["status"])
        np.testing.assert_allclose(
            triangle.direct_gain(raw["gains"], ip["placement"]),
            ip["objective"],
            atol=1e-7,
        )
        return dict(
            U=lp["objective"],
            C=conf["recomputed_primal_objective"],
            I=ip["objective"],
            d=triangle.compute(job["alpha"])["d"],
        )
    if job["network"] == "abilene_destination":
        b = repair.baseline(job)
        if not b["certified"]:
            raise RuntimeError(b["status"])
        return {k: b[k] for k in ("U", "C", "I")}
    instance, meta, _, _ = catalog(job)
    b = estimate_finite_catalog_core(
        instance, job["alpha"], capped_method="highs-ipm", time_limit=110, metadata=meta
    )
    if not b["certified"]:
        raise RuntimeError(b["status"])
    result = dict(U=b["U"], C=b["C"], d_hat=b["d_hat"])
    if job["phase"] == "curve" and job["K"] <= 512:
        h = hard_exactification(instance, b, limit=20.0)
        result.update({k: h[k] for k in ("I", "I_lower", "I_upper", "I_status")})
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "experiment",
        choices=["catalog", "routing", "repair", "triangle", "partition"],
        nargs="?",
        default="catalog",
    )
    p.add_argument(
        "--network", choices=[*NETWORKS, "abilene_destination"], default="pair"
    )
    p.add_argument("--phase", choices=["curve", "heat"], default="curve")
    p.add_argument("--K", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--alpha", type=float, default=0.0)
    p.add_argument("--rho", type=float, default=0.25)
    p.add_argument("--probability", type=float, default=0.5)
    p.add_argument("--demand-id", type=int, default=0)
    p.add_argument("--N", type=int, choices=[8, 18, 32], default=8)
    p.add_argument("--condition", choices=list(partition.coupling_cases()))
    a = p.parse_args()
    seed = (
        a.seed
        if a.seed is not None
        else {"repair": 30028, "partition": 160000 if a.condition else 9100000}.get(
            a.experiment, 0
        )
    )
    j = dict(experiment=a.experiment)
    if a.experiment == "catalog":
        j.update(
            K=a.K or (512 if a.phase == "heat" else 8),
            seed=seed,
            network=a.network,
            phase=a.phase,
            alpha=a.alpha,
            rho=a.rho,
        )
    if a.experiment == "routing":
        j.update(p=a.probability, routing_id=seed, demand_id=a.demand_id)
    if a.experiment == "repair":
        j.update(K=2048, seed=seed, alpha=0.0, rho=0.25)
    if a.experiment == "triangle":
        j.update(K=a.K or 8, alpha=a.alpha, seed_phase=2, replicate=seed)
    if a.experiment == "partition":
        j.update(N=a.N, K=32, rho=0.2, seed=seed, alpha=a.alpha)
        if a.condition:
            j.update(condition=a.condition, N=32, alpha=0.56)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options")
        print(json.dumps(plain(dict(job=j, result=solve(j.copy()))), indent=2))
