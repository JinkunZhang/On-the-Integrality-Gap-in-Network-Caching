import hashlib
import json

import numpy as np

ABILENE_EDGES = (
    (0, 1),
    (0, 3),
    (1, 2),
    (1, 3),
    (2, 5),
    (3, 4),
    (4, 5),
    (4, 7),
    (5, 6),
    (6, 9),
    (6, 7),
    (7, 8),
    (8, 10),
    (9, 10),
)
ABILENE_LABELS = (
    "Seattle",
    "Sunnyvale",
    "Los Angeles",
    "Denver",
    "Kansas City",
    "Houston",
    "Atlanta",
    "Indianapolis",
    "Chicago",
    "Washington DC",
    "New York",
)
ABILENE_PROVENANCE = dict(
    url="https://github.com/sk2/topologyzoo/blob/master/sources/Abilene.graphml",
    blob_sha="221040ab8fb4c9192037c0cf844bfc4a36afa3e1",
    snapshot="2005_02",
    conversion="11 caches, 14 simple undirected physical links; XML directed flag ignored because map has no arrows",
    warning="historical topology only; unit costs, synthetic coordinates/access/routes/demand; NOT a real workload",
)


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def physical_value(case, raw, t, placement):
    """Direct unaggregated service process, independently of coverage supports."""
    x = np.asarray(placement)
    value = 0.0
    k = len(raw)
    for i in range(k):
        rank = (i + 1) ** (-case["alpha"])
        for u, r in enumerate(t["requests"]):
            hit = any(x[v, i] > 0.5 for v in r["access"])
            if r["path"] is None:
                saving = float(hit)
            elif hit:
                saving = len(r["path"]) - 1
            else:
                saving = 0
                for j, v in enumerate(r["path"][:-1]):
                    if x[v, i] > 0.5:
                        saving = len(r["path"]) - 1 - j
                        break
            value += rank * raw[i, u] * saving / t["expected_base_normalizer"]
    return float(value)
