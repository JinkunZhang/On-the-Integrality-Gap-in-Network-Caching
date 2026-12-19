"""Fixed dense-cluster/sparse-ring family, finite LP/IP-only evaluation.

These are abstract requester supports, not physical transport links. No CONF
optimization or restricted/no-good oracle is used in this study.
"""

import itertools
import math
from collections import Counter
from fractions import Fraction as Q

import networkx as nx
import numpy as np

from .finite_partition_validation import digest, instance
from .general_coverage import CoverageInstance

SIZES = {8: (2, 4), 18: (3, 6), 32: (4, 8)}
EXPECTED = {8: (12, 6, 2), 18: (45, 15, 9), 32: (112, 28, 16)}
TOL = 2e-5
BOUND_ALLOWANCE = 1e-8


def generate(n):
    j, b = SIZES[n]
    blocks = [list(range(c * b, (c + 1) * b)) for c in range(j)]
    supports, gains, kinds = [], [], []

    def add(s, gain, kind):
        supports.append(sorted(s))
        gains.append(gain)
        kinds.append(kind)

    for block in blocks:
        for pair in itertools.combinations(block, 2):
            add(pair, 1.0, "internal_pair")
        for t in range(b - 1):
            add(
                (block[t], block[(t + 1) % (b - 1)], block[-1]), 0.65, "internal_triple"
            )
    neighbors = [(0, 1)] if j == 2 else [(c, (c + 1) % j) for c in range(j)]
    # Outgoing and incoming halves are disjoint. For J>=3 each cache is
    # incident to exactly one crossing factor, including the center cache.
    for left, right in neighbors:
        for t in range(j):
            add((left * b + t, right * b + j + t), 0.5, "crossing_pair")
    owner = {v: c for c, block in enumerate(blocks) for v in block}
    crossing = [f for f, s in enumerate(supports) if len({owner[v] for v in s}) > 1]
    internal = [
        [f for f, s in enumerate(supports) if all(v in block for v in s)]
        for block in blocks
    ]
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    for support in supports:
        graph.add_edges_from(itertools.combinations(support, 2))
    counts = tuple(
        kinds.count(kind)
        for kind in ("internal_pair", "internal_triple", "crossing_pair")
    )
    assert counts == EXPECTED[n] and len({tuple(s) for s in supports}) == len(supports)
    assert nx.is_connected(graph)
    assert all(
        graph.subgraph(block).number_of_edges() == math.comb(b, 2) for block in blocks
    )
    crossing_loads = Counter(v for f in crossing for v in supports[f])
    assert max(crossing_loads.values()) == 1
    seed = 20261009140 + n
    rng = np.random.default_rng(seed)
    coordinates = []
    for c in range(j):
        center = np.array(
            (5 * math.cos(2 * math.pi * c / j), 5 * math.sin(2 * math.pi * c / j))
        )
        offsets = [
            (math.cos(2 * math.pi * t / (b - 1)), math.sin(2 * math.pi * t / (b - 1)))
            for t in range(b - 1)
        ] + [(0.0, 0.0)]
        coordinates.extend(
            (center + np.array(offsets) + rng.uniform(-0.02, 0.02, (b, 2))).tolist()
        )
    net = dict(
        N=n,
        J=j,
        b=b,
        geometry_seed=seed,
        coordinates=coordinates,
        supports=supports,
        requester_supports=supports,
        requester_factor=list(range(len(supports))),
        requester_savings=gains,
        requester_kinds=kinds,
        requester_ids=[f"N{n}:factor{f}" for f in range(len(supports))],
        expected_factor_gains=gains,
        interpretation="abstract multi-access supports; display coordinates do not determine access",
        structure=dict(
            connected=True,
            internal_pairs=counts[0],
            internal_triples=counts[1],
            crossing_pairs=counts[2],
            cluster_neighbors=neighbors,
            maximum_crossing_incidence=1,
            local_service_advantage=False,
        ),
    )
    part = dict(
        N=n,
        blocks=blocks,
        internal_factors=internal,
        crossing_factors=crossing,
        expected_crossing_gain=sum(gains[f] for f in crossing),
        expected_total_gain=sum(gains),
        expected_crossing_fraction=sum(gains[f] for f in crossing) / sum(gains),
        convention="delete crossing factors in entirety; preserve marks, contents, gains and capacities",
        selected_without_gap_values=True,
    )
    return net, part


def catalog(net, k, rho, alpha, seed):
    if k < 1 or not 0 < rho < 1 or alpha < 0:
        raise ValueError("invalid catalog parameters")
    # Requester-wise streams preserve content-rank prefixes even across K.
    marks = np.array(
        [
            np.random.default_rng(
                np.random.SeedSequence([20261009, 140, net["N"], seed, f])
            ).exponential(size=k)
            for f in net["requester_factor"]
        ]
    )
    weights = (
        marks.T
        * np.arange(1, k + 1, dtype=float)[:, None] ** (-alpha)
        * np.array(net["requester_savings"])
    )
    return dict(
        N=net["N"],
        K=k,
        rho=rho,
        alpha=alpha,
        seed=seed,
        network_sha256=digest(net),
        capacities=[math.floor(rho * k)] * net["N"],
        iid_exp_marks=marks.tolist(),
        demand_sha256=digest(marks.tolist()),
        factor_gains=weights.tolist(),
        seed_rule="SeedSequence([20261009,140,N,replicate_seed,requester_factor]); prefixes paired across K",
        demand="iid Exp(1), per requester/content, unnormalized Zipf; no normalization across network sizes",
    )


def crossing_deleted(net, raw, part):
    full = instance(net, raw)
    internal_supports = {
        tuple(net["supports"][f]) for fs in part["internal_factors"] for f in fs
    }
    return CoverageInstance(
        full.capacities,
        full.item_count,
        tuple(t for t in full.terms if tuple(t.support) in internal_supports),
        "crossing_deleted",
    )


def physical_objective(net, raw, placement, nodes=None):
    """Independent requester-factor evaluation, not CoverageInstance.value."""
    nodes = list(range(net["N"])) if nodes is None else list(nodes)
    x = np.asarray(placement)
    if x.shape != (len(nodes), raw["K"]) or not np.all((x == 0) | (x == 1)):
        raise ValueError("complete binary placement required")
    if np.any(x.sum(axis=1) > np.asarray(raw["capacities"])[nodes]):
        raise ValueError("hard capacities violated")
    remap = {v: local for local, v in enumerate(nodes)}
    gains = raw["factor_gains"]
    objective = Q(0)
    for f, support in enumerate(net["supports"]):
        if all(v in remap for v in support):
            hit = np.any(x[[remap[v] for v in support]], axis=0)
            objective += sum((Q(float(gains[i][f])) for i in np.flatnonzero(hit)), Q(0))
    return objective


def gap_interval(problem):
    lp, ip = problem["lp"]["interval"], problem["ip"]["interval"]
    if lp[1] < ip[0] - TOL:
        raise ValueError("integer witness exceeds LP upper bound")
    return [max(0.0, lp[0] - ip[1]), max(0.0, lp[1] - ip[0])]


def metrics(global_problem, blocks, crossing_gain):
    delta = global_problem["lp"]["objective"] - global_problem["ip"]["objective"]
    prediction = sum(p["lp"]["objective"] - p["ip"]["objective"] for p in blocks)
    gi = gap_interval(global_problem)
    pieces = [gap_interval(p) for p in blocks]
    pi = [sum(p[i] for p in pieces) for i in (0, 1)]
    signed = prediction - delta
    signed_interval = [pi[0] - gi[1], pi[1] - gi[0]]
    resolved = gi[0] > 10 * (gi[1] - gi[0]) and gi[0] > 0
    allowance = (gi[1] - gi[0]) + (pi[1] - pi[0]) + BOUND_ALLOWANCE
    if abs(signed) > crossing_gain + allowance:
        raise ValueError("finite-instance crossing-gain boundary bound failed")
    accuracy_interval = None
    if resolved:
        ratios = [a / b for a in pi for b in gi]
        lower, upper = min(ratios), max(ratios)
        largest_error = max(abs(lower - 1), abs(upper - 1))
        smallest_error = (
            0.0 if lower <= 1 <= upper else min(abs(lower - 1), abs(upper - 1))
        )
        accuracy_interval = [100 * (1 - largest_error), 100 * (1 - smallest_error)]
    return dict(
        global_gap=delta,
        global_gap_interval=gi,
        local_prediction=prediction,
        local_prediction_interval=pi,
        signed_prediction_error=signed,
        signed_prediction_error_interval=signed_interval,
        absolute_prediction_error=abs(signed),
        absolute_prediction_error_interval=[
            0.0
            if signed_interval[0] <= 0 <= signed_interval[1]
            else min(map(abs, signed_interval)),
            max(map(abs, signed_interval)),
        ],
        global_relative_gap=delta / global_problem["lp"]["objective"],
        accuracy_defined=resolved,
        accuracy_percent=100 * (1 - abs(signed) / delta) if resolved else None,
        accuracy_interval_percent=accuracy_interval,
        crossing_gain=crossing_gain,
        boundary_bound_pass=True,
        boundary_numerical_allowance=allowance,
        zero_or_uncertain_gap_retained=not resolved,
    )


def unresolved_metrics(global_problem, blocks, crossing_gain):
    """Retain local evidence without inventing a global optimum or accuracy."""
    lo, hi = global_problem["available_IP_interval"]
    lp = global_problem["lp"]["interval"]
    gi = [max(0.0, lp[0] - hi), max(0.0, lp[1] - lo)]
    pieces = [gap_interval(p) for p in blocks]
    pi = [sum(p[i] for p in pieces) for i in (0, 1)]
    signed = [pi[0] - gi[1], pi[1] - gi[0]]
    allowance = (lp[1] - lp[0]) + (pi[1] - pi[0]) + BOUND_ALLOWANCE
    if signed[0] > crossing_gain + allowance or signed[1] < -crossing_gain - allowance:
        raise ValueError("available intervals contradict crossing-gain boundary bound")
    return dict(
        global_gap=None,
        global_gap_interval=gi,
        global_relative_gap=None,
        global_truth_certified=False,
        local_prediction=sum(
            p["lp"]["objective"] - p["ip"]["objective"] for p in blocks
        ),
        local_prediction_interval=pi,
        signed_prediction_error=None,
        signed_prediction_error_interval=signed,
        absolute_prediction_error=None,
        absolute_prediction_error_interval=[
            0.0 if signed[0] <= 0 <= signed[1] else min(map(abs, signed)),
            max(map(abs, signed)),
        ],
        accuracy_defined=False,
        accuracy_percent=None,
        accuracy_interval_percent=None,
        crossing_gain=crossing_gain,
        boundary_bound_pass=None,
        boundary_interval_consistency=True,
        boundary_numerical_allowance=allowance,
        zero_or_uncertain_gap_retained=True,
    )
