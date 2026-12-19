"""Price-aware one-copy matching repair of a sparse basic CONF law."""

from __future__ import annotations

import time

import numpy as np
from scipy.optimize import linear_sum_assignment

from .general_coverage import CoverageInstance

TOL = 1e-7


def repair_conf(instance: CoverageInstance, conf: dict) -> dict:
    """Select demanded support sets, then correct cache loads by local flips.

    Matching uses each content at most once. If no full matching exists,
    the documented conservative local deletion primitive supplies a feasible
    fallback; additions at priced slack caches then improve its certificate.
    Neither route solves the original placement IP.
    """
    start = time.perf_counter()
    support = conf["support"]
    prices = np.asarray(conf["prices"])
    grouped = [[] for _ in range(instance.item_count)]
    for i, mask, weight in support:
        grouped[i].append((mask, weight))
    if any(not group for group in grouped):
        raise ValueError("CONF support lacks a content")
    initial_masks = [
        sorted(group, key=lambda pair: (-pair[1], pair[0]))[0][0] for group in grouped
    ]
    masks = initial_masks[:]
    indexed = instance.compiled
    loads = np.array(
        [
            sum(bool(mask & (1 << v)) for mask in masks)
            for v in range(instance.node_count)
        ],
        dtype=int,
    )
    content_values = [instance.content_value(i, mask) for i, mask in enumerate(masks)]
    regrets = [
        float(
            conf["content_duals"][i]
            - content_values[i]
            + sum(prices[v] for v in range(instance.node_count) if mask & (1 << v))
        )
        for i, mask in enumerate(masks)
    ]

    def flip_delta(i: int, v: int):
        bit = 1 << v
        unique_gain = sum(
            indexed["gains"][r]
            for r in indexed["incident"][v][i]
            if not (masks[i] & (indexed["support_masks"][r] ^ bit))
        )
        direction = -1 if masks[i] & bit else 1
        value_change = direction * unique_gain
        regret_change = -value_change + direction * prices[v]
        return float(value_change), float(regret_change)

    def apply_flip(i: int, v: int):
        value_change, regret_change = flip_delta(i, v)
        direction = -1 if masks[i] & (1 << v) else 1
        masks[i] ^= 1 << v
        loads[v] += direction
        content_values[i] += value_change
        regrets[i] += regret_change
        return float(regret_change)

    initial_loads = loads.copy()
    tokens = []
    for v, (load, capacity) in enumerate(zip(initial_loads, instance.capacities)):
        if load > capacity:
            tokens.extend((v, -1) for _ in range(load - capacity))
        elif prices[v] > TOL and load < capacity:
            tokens.extend((v, 1) for _ in range(capacity - load))
    candidates = []
    costs = np.full((len(tokens), instance.item_count), np.inf)
    for row, (v, direction) in enumerate(tokens):
        for i, mask in enumerate(masks):
            if bool(mask & (1 << v)) == (direction < 0):
                mask ^ (1 << v)
                _, change = flip_delta(i, v)
                cost = regrets[i] + change
                costs[row, i] = cost
                candidates.append(
                    {
                        "token": row,
                        "cache": v,
                        "direction": direction,
                        "content": i,
                        "regret": float(cost),
                    }
                )
    chosen = []
    method = "one_copy_matching"
    if tokens and len(tokens) <= instance.item_count:
        try:
            rows, cols = linear_sum_assignment(costs)
            matched = len(rows) == len(tokens) and all(
                np.isfinite(costs[r, c]) for r, c in zip(rows, cols)
            )
        except ValueError:
            rows, cols, matched = [], [], False
    else:
        matched = not tokens
        rows, cols = [], []
    if matched:
        for row, i in zip(rows, cols):
            v, direction = tokens[row]
            apply_flip(i, v)
            chosen.append(
                {
                    "cache": v,
                    "direction": direction,
                    "content": int(i),
                    "regret": float(costs[row, i]),
                }
            )
    else:
        method = "sequential_local_repair"
        # Local one-copy deletions guarantee hard feasibility. Additions are
        # restricted to priced slack and cannot create a capacity violation.
        for v in range(instance.node_count):
            while loads[v] > instance.capacities[v]:
                choices = [
                    (flip_delta(i, v)[1], i)
                    for i, mask in enumerate(masks)
                    if mask & (1 << v)
                ]
                delta, i = min(choices, key=lambda pair: (pair[0], pair[1]))
                apply_flip(i, v)
                chosen.append(
                    {
                        "cache": v,
                        "direction": -1,
                        "content": i,
                        "regret": float(delta),
                        "resulting_content_regret": regrets[i],
                    }
                )
        for v in range(instance.node_count):
            while prices[v] > TOL and loads[v] < instance.capacities[v]:
                choices = [
                    (flip_delta(i, v)[1], i)
                    for i, mask in enumerate(masks)
                    if not mask & (1 << v)
                ]
                if not choices:
                    break
                delta, i = min(choices, key=lambda pair: (pair[0], pair[1]))
                apply_flip(i, v)
                chosen.append(
                    {
                        "cache": v,
                        "direction": 1,
                        "content": i,
                        "regret": float(delta),
                        "resulting_content_regret": regrets[i],
                    }
                )
    placement = np.array(
        [
            [int(bool(mask & (1 << v))) for i, mask in enumerate(masks)]
            for v in range(instance.node_count)
        ],
        dtype=int,
    )
    final_loads = loads
    if np.any(final_loads > instance.capacities):
        raise RuntimeError("CONF repair failed hard capacity")
    value = instance.value(placement)
    if abs(value - sum(content_values)) > 1e-6:
        raise RuntimeError(
            "incremental repair value disagrees with direct coverage evaluation"
        )
    regret_sum = sum(max(0.0, regret) for regret in regrets)
    priced_slack = float(np.dot(prices, np.asarray(instance.capacities) - final_loads))
    predicted_loss = regret_sum + priced_slack
    actual_loss = conf["objective"] - value
    if abs(predicted_loss - actual_loss) > 1e-6:
        raise RuntimeError("CONF repair price identity failed")
    return {
        "status": "feasible",
        "objective": value,
        "placement": placement,
        "method": method,
        "runtime": time.perf_counter() - start,
        "starting_support": support,
        "unresolved_labels": conf["mixed_contents"],
        "initial_loads": initial_loads.tolist(),
        "initial_discrepancy": (initial_loads - instance.capacities).tolist(),
        "candidate_corrections": candidates,
        "chosen_corrections": chosen,
        "number_of_corrections": len(chosen),
        "regret_sum": regret_sum,
        "priced_slack": priced_slack,
        "predicted_loss": predicted_loss,
        "actual_loss": actual_loss,
        "final_loads": final_loads.tolist(),
        "residuals": instance.residuals(placement),
    }
