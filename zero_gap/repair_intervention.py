import numpy as np


def basic_support_audit(instance, conf):
    grouped = [[] for _ in range(instance.item_count)]
    for i, mask, mass in conf["support"]:
        grouped[i].append((mask, mass))
    if any(not g for g in grouped):
        raise ValueError("missing content normalization")
    if any(
        abs(sum(m for _, m in g) - 1) > 1e-7 or any(m <= 0 for _, m in g)
        for g in grouped
    ):
        raise ValueError("invalid positive support or content normalization")
    bits = lambda mask: np.array([(mask >> v) & 1 for v in range(instance.node_count)])
    loads = sum(
        (mass * bits(mask) for g in grouped for mask, mass in g),
        np.zeros(instance.node_count),
    )
    if np.any(loads > np.asarray(instance.capacities) + 1e-7):
        raise ValueError("infeasible CONF cache load")
    tight = np.flatnonzero(abs(loads - np.array(instance.capacities)) <= 1e-7)
    differences = [
        (bits(mask) - bits(g[0][0]))[tight] for g in grouped for mask, _ in g[1:]
    ]
    excess = len(differences)
    rank = (
        0
        if not differences
        else int(np.linalg.matrix_rank(np.array(differences).T, tol=1e-9))
    )
    if rank != excess or excess > instance.node_count:
        raise ValueError("returned CONF law not basic")
    return dict(
        positive_columns=sum(map(len, grouped)),
        mixed_contents=sum(len(g) > 1 for g in grouped),
        excess_support=excess,
        active_cache_constraints=tight.tolist(),
        difference_rank=rank,
    )
