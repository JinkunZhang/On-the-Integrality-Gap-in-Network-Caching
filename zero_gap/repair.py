"""Shortest-path baseline and the single-correction repair experiment."""

import time
import warnings

import numpy as np

from .abilene_shortest_path import (
    catalog,
    conf_from_capped,
    expected_pool_minimum,
    physical_value,
)
from .catalog_convergence_family import digest
from .general_coverage import solve_capped_lp, solve_hard_ip

FACTORS = tuple(2**j for j in range(12))
TOL = 1e-7


def correction_state(support, prices, capacities, k, bits):
    groups = [[] for _ in range(k)]
    for i, mask, mass in support:
        if mass > 1e-8:
            groups[i].append((mask, mass))
    if any(not g or abs(sum(m for _, m in g) - 1) > 1e-6 for g in groups):
        raise ValueError("invalid CONF normalization")
    initial = np.array([sorted(g, key=lambda z: (-z[1], z[0]))[0][0] for g in groups])
    mixed = [i for i, g in enumerate(groups) if len(g) > 1]
    fallback = initial.copy()
    fallback[mixed] = 0
    if np.any(bits[fallback].sum(axis=0) > capacities):
        raise ValueError("discard-mixed fallback not feasible")
    loads = bits[initial].sum(axis=0)
    tokens = []
    for v, (load, cap) in enumerate(zip(loads, capacities)):
        direction = -1 if load > cap else 1
        count = (
            int(abs(int(load) - int(cap))) if (load > cap or prices[v] > 1e-7) else 0
        )
        tokens.extend((v, direction) for _ in range(count))
    return initial, fallback, mixed, tokens, loads


def paired_bootstrap(matrix, seed=(20261008, 107), resamples=20000):
    """One independent catalog is the resampling unit for ALL paired quantities."""
    a = np.asarray(matrix, dtype=float)
    if a.ndim != 2 or not len(a):
        raise ValueError("nonempty catalog matrix required")
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    sampled = a[rng.integers(len(a), size=(resamples, len(a)))].mean(axis=1)
    return dict(
        mean=a.mean(axis=0).tolist(),
        ci95_low=np.quantile(sampled, 0.025, axis=0).tolist(),
        ci95_high=np.quantile(sampled, 0.975, axis=0).tolist(),
    ), sampled


def baseline(job, cap=120):
    started = time.perf_counter()
    record = dict(experiment=job, status="RUNNING", certified=False)
    try:
        instance, meta, raw, t = catalog(
            job["K"], job["seed"], job["rho"], job["alpha"]
        )
        record.update(
            metadata=meta,
            instance_sha256=digest(instance.to_dict()),
            capacities=list(instance.capacities),
            N=11,
            C_equals_U_by_structure=True,
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Unrecognized options")
            lp = solve_capped_lp(
                instance,
                method="highs-ds",
                native_threads=1,
                time_limit=max(0.01, cap - (time.perf_counter() - started) - 1),
            )
        record.update(
            U_status=lp["status"], U=lp["objective"], LP_runtime=lp["runtime"]
        )
        if lp["status"] != "optimal":
            record["status"] = "UNRESOLVED_LP"
        else:
            y = lp["y"]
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
            errors["LP_objective"] = abs(lp["objective"] - instance.capped_value(y))
            if max(errors.values()) > 1e-6:
                raise ValueError("LP certificate failed")
            fractional = int(np.sum(np.abs(y - np.rint(y)) > 1e-7))
            record.update(
                LP_fractional_coordinates=fractional,
                C=lp["objective"],
                Delta_C_raw=0.0,
                certificate_errors=errors,
            )
            if fractional == 0:
                x = np.rint(y).astype(int)
                record.update(
                    I_status="optimal_by_LP_witness",
                    I_runtime=0.0,
                    certification="optimal LP upper bound matched by independent hard-feasible first-hit witness",
                )
                lower = physical_value(raw, x, job["alpha"])
                upper = lp["objective"]
            else:
                ip = solve_hard_ip(
                    instance,
                    time_limit=max(0.01, cap - (time.perf_counter() - started) - 1),
                )
                record.update(I_status=ip["status"], I_runtime=ip["runtime"])
                x = ip["placement"]
                lower = None if x is None else physical_value(raw, x, job["alpha"])
                upper = (
                    min(lp["objective"], ip["upper_bound"])
                    if ip["upper_bound"] is not None
                    else lp["objective"]
                )
                record["certification"] = (
                    "LP upper bound and integer solver bound; independent hard first-hit witness"
                )
            record.update(I_lower=lower, I_upper=upper)
            if lower is not None:
                errors["hard_value"] = abs(lower - instance.value(x))
                errors["hard_capacity"] = float(
                    max(0.0, np.max(x.sum(axis=1) - instance.capacities))
                )
                if max(errors.values()) > 1e-6 or lower > upper + 1e-6:
                    raise ValueError("hard witness certificate failed")
                record["hard_masks"] = (
                    np.sum(x * (1 << np.arange(11))[:, None], axis=0)
                ).tolist()
                certified = upper - lower <= 1e-6
                record.update(
                    certified=bool(certified),
                    status="CERTIFIED" if certified else "UNRESOLVED_IP",
                    I=lower if certified else None,
                    Delta_P_raw=lp["objective"] - lower if certified else None,
                    Delta_P_lower=max(0.0, lp["objective"] - upper),
                    Delta_P_upper=max(0.0, lp["objective"] - lower),
                    integral_LP_witness=bool(fractional == 0),
                )
            else:
                record["status"] = "UNRESOLVED_IP"
    except Exception as error:
        record.update(status="INVALID", certified=False, error=repr(error))
    record["total_runtime"] = time.perf_counter() - started
    return record


def solve_point(job, cap=120, strict_certificate=False):
    start = time.perf_counter()
    record = dict(experiment=job, certified=False)
    try:
        b, meta, raw, t = catalog(job["K"], job["seed"], job["rho"], job["alpha"])
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Unrecognized options")
            lp = solve_capped_lp(b, native_threads=1, time_limit=max(0.01, cap - 2))
            if strict_certificate and lp["status"] != "optimal":
                # A repeat of an unresolved LP, never a search over valid
                # solutions: exact IPM with crossover on the identical LP.
                record["LP_recovery_attempts"] = [
                    dict(
                        method="highs-ds",
                        status=lp["status"],
                        message=lp["message"],
                        runtime=lp["runtime"],
                    )
                ]
                lp = solve_capped_lp(
                    b,
                    method="highs-ipm",
                    native_threads=1,
                    time_limit=max(0.01, cap - (time.perf_counter() - start) - 2),
                )
                record["LP_recovery_attempts"].append(
                    dict(
                        method="highs-ipm",
                        status=lp["status"],
                        message=lp["message"],
                        runtime=lp["runtime"],
                    )
                )
        if lp["status"] != "optimal":
            record.update(
                LP_status=lp["status"],
                LP_message=lp["message"],
                LP_runtime=lp["runtime"],
            )
            raise RuntimeError("LP unresolved")
        y = lp["y"]
        U = lp["objective"]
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
        errors["LP_objective"] = abs(U - b.capped_value(y))
        record.update(
            metadata=meta,
            instance_sha256=digest(b.to_dict()),
            U=U,
            C=U,
            Delta_C_raw=0.0,
            capacities=list(b.capacities),
            LP_runtime=lp["runtime"],
        )
        fractional = int(np.sum(abs(y - np.rint(y)) > 1e-7))
        record["LP_fractional_coordinates"] = fractional
        if not fractional:
            hard = np.rint(y).astype(int)
            I = physical_value(raw, hard)
            errors["I_certificate"] = abs(I - U)
            record.update(
                cohort="no_correction",
                correction_tokens=[],
                integral_LP_witness=True,
                I=I,
                I_lower=I,
                I_upper=U,
                I_status="optimal_by_LP_witness",
                Delta_P_raw=U - I,
                initial_masks=np.sum(
                    hard * (1 << np.arange(11))[:, None], axis=0
                ).tolist(),
            )
        else:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Unrecognized options")
                conf, pricing, values, conf_errors, basic = conf_from_capped(b, lp)
            errors.update(conf_errors)
            initial, fallback, mixed, tokens, loads = correction_state(
                conf["support"],
                conf["prices"],
                b.capacities,
                b.item_count,
                pricing.bits,
            )
            record.update(
                CONF_support=conf["support"],
                CONF_prices=conf["prices"].tolist(),
                CONF_price_source=conf["price_source"],
                basic_audit=basic,
                initial_masks=initial.tolist(),
                initial_loads=loads.tolist(),
                correction_tokens=tokens,
                mixed_contents=mixed,
                integral_LP_witness=False,
            )
            # Direct full IP for this small 11-cache network. Never report the
            # restricted one-copy minimum as the hard optimum.
            ip = solve_hard_ip(
                b,
                time_limit=max(0.01, cap - (time.perf_counter() - start) - 2),
                strict_certificate=strict_certificate,
            )
            if strict_certificate:
                record["IP_precision_retry"] = dict(
                    mip_abs_gap=0.0,
                    feasibility_tolerance=1e-9,
                    certificate_tolerance_unchanged=TOL,
                )
            if ip["status"] != "optimal" or ip["placement"] is None:
                record.update(
                    I_status=ip["status"],
                    I_lower=ip["incumbent"],
                    I_upper=ip["upper_bound"],
                )
                raise RuntimeError("exact integer optimum unresolved")
            hard = ip["placement"]
            I = physical_value(raw, hard)
            errors["I_physical"] = abs(I - ip["objective"])
            errors["I_certificate"] = abs(I - ip["upper_bound"])
            record.update(
                I=I,
                I_lower=I,
                I_upper=ip["upper_bound"],
                I_status="optimal",
                I_runtime=ip["runtime"],
                Delta_P_raw=U - I,
                hard_masks=np.sum(
                    hard * (1 << np.arange(11))[:, None], axis=0
                ).tolist(),
                cohort="no_correction"
                if not tokens
                else "single_correction"
                if len(tokens) == 1
                else "multiple_corrections",
            )
            if len(tokens) == 1:
                v, direction = tokens[0]
                ids = np.flatnonzero(((initial >> v) & 1) == (direction < 0))
                alternates = initial[ids] ^ (1 << v)
                final_loads = loads.astype(np.int64).copy()
                final_loads[v] += direction
                if np.any(final_loads > b.capacities):
                    raise ValueError("one-copy candidates not globally hard feasible")
                old_x = pricing.bits[initial].T
                initial_gain = physical_value(raw, old_x)
                # Evaluate every complete hard state by exact separability:
                # whole initial first-hit value + replaced content's first-hit
                # value change. No coverage terms/dual prices enter this audit.
                losses = []
                for i, alternate in zip(ids, alternates):
                    before = physical_value(raw[i : i + 1], old_x[:, i : i + 1])
                    after = physical_value(
                        raw[i : i + 1], pricing.bits[alternate][:, None]
                    )
                    losses.append(U - (initial_gain - before + after))
                losses = np.asarray(losses)
                coverage_losses = (
                    U
                    - values[np.arange(b.item_count), initial].sum()
                    - (values[ids, alternates] - values[ids, initial[ids]])
                )
                mask_prices = np.einsum("mv,v->m", pricing.bits, conf["prices"])
                phi = (values - mask_prices).max(axis=1)
                total_regret = np.sum(
                    phi
                    - values[np.arange(b.item_count), initial]
                    + mask_prices[initial]
                )
                increments = (
                    -(values[ids, alternates] - values[ids, initial[ids]])
                    + direction * conf["prices"][v]
                )
                slack = float(
                    np.sum(conf["prices"] * (np.asarray(b.capacities) - final_loads))
                )
                errors["all_candidate_physical"] = float(
                    np.max(abs(losses - coverage_losses))
                )
                errors["all_candidate_price_identity"] = float(
                    np.max(abs(losses - total_regret - increments - slack))
                )
                errors["repair_below_I"] = float(max(0.0, (U - I) - losses.min()))
                if losses.min() < -TOL:
                    raise ValueError("negative physical loss")
                rows = []
                for order in range(32):
                    perm = np.random.default_rng(
                        np.random.SeedSequence([20261009, 121, job["seed"], order])
                    ).permutation(len(ids))
                    rows.append(
                        [float(losses[perm[: min(m, len(ids))]].min()) for m in FACTORS]
                    )
                means = np.mean(rows, axis=0)
                if np.any(np.diff(means) > TOL):
                    raise ValueError("nested pool minima increased")
                economic_counts = {
                    str(f): int(np.sum(increments <= f * conf["prices"][v]))
                    for f in (0.01, 0.05, 0.10)
                }
                record.update(
                    eligible_count=len(ids),
                    candidate_contents=ids.tolist(),
                    candidate_complete_loss_raw=losses.tolist(),
                    candidate_regret_increment_raw=increments.tolist(),
                    candidate_marginal_gain=np.abs(
                        values[ids, alternates] - values[ids, initial[ids]]
                    ).tolist(),
                    mean_aware_loss_raw=means.tolist(),
                    loss_by_order=rows,
                    uniform_expected_loss_raw=float(losses.mean()),
                    full_pool_loss_raw=float(losses.min()),
                    price=float(conf["prices"][v]),
                    economic_near_price_counts=economic_counts,
                    full_state_feasibility_audited=len(ids),
                    physical_audit="all complete states via initial full first-hit value and independent single-content replacement",
                )
        errors["hard_capacity"] = float(
            max(0.0, np.max(hard.sum(axis=1) - b.capacities))
        )
        if not np.isfinite(list(errors.values())).all() or max(errors.values()) > TOL:
            raise ValueError(f"certificate failure: {errors}")
        record.update(status="CERTIFIED", certified=True, certificate_errors=errors)
    except Exception as error:
        record.update(
            status="UNRESOLVED_OR_INVALID", certified=False, error=repr(error)
        )
    record["total_runtime"] = time.perf_counter() - start
    return record


def repair(job):
    record = solve_point(job)
    if not record["certified"]:
        record = solve_point(job, strict_certificate=True)
    if not record["certified"]:
        raise RuntimeError(record.get("error", record["status"]))
    result = dict(cohort=record["cohort"], P=record["Delta_P_raw"])
    if record["cohort"] == "single_correction":
        result.update(
            losses=[
                expected_pool_minimum(record["candidate_complete_loss_raw"], m)
                for m in FACTORS
            ],
            uniform=record["uniform_expected_loss_raw"],
            full=record["full_pool_loss_raw"],
        )
    return result
