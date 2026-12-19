from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy.optimize import linprog

from .general_coverage import CoverageInstance, CoverageTerm


def _parameters(denominators, triangle_gain, star_gains):
    ds = tuple(denominators)
    if (ds, triangle_gain, tuple(star_gains)) != ((3,), 3, (2,)):
        raise ValueError("This example uses the seven-cache network in the paper")
    w = Fraction(str(triangle_gain))
    bs = tuple(Fraction(str(b)) for b in star_gains)
    if w <= 0 or len(bs) != len(ds) or any(b < 2 * w / d for b, d in zip(bs, ds)):
        raise ValueError("positive triangle gain and star gain >=2w/d required")
    if sum((Fraction(1, d) for d in ds), Fraction()) > 1:
        raise ValueError("sum of reciprocal denominators must be <=1")
    return ds, w, bs


def shared_hub(denominators=(3,), triangle_gain=3, star_gains=(2,)):
    ds, w, bs = _parameters(denominators, triangle_gain, star_gains)
    terms = [
        CoverageTerm(i, pair, float(w))
        for i in range(2)
        for pair in ((0, 1), (0, 2), (1, 2))
    ]
    node, item = 3, 2
    for d, b in zip(ds, bs):
        for j in range(d + 1):
            terms.extend(
                CoverageTerm(item + j, (0, node + l), float(b))
                for l in range(d + 1)
                if l != j
            )
        node += d + 1
        item += d + 1
    return CoverageInstance(
        (sum(ds),) + (1,) * (node - 1),
        item,
        tuple(terms),
        "shared_hub_" + "_".join(map(str, ds)),
    )


def exact_values(m, denominators=(3,), triangle_gain=3, star_gains=(2,)):
    """Rational identities, not numerical solver estimates."""
    if type(m) is not int or m < 1:
        raise ValueError("positive integer chunk count required")
    ds, w, bs = _parameters(denominators, triangle_gain, star_gains)
    R = sum((Fraction(1, d) for d in ds), Fraction())
    B = 4 * w + sum((d * (d + 1) * b for d, b in zip(ds, bs)), Fraction())
    increment = Fraction()
    for d, b in zip(ds, bs):
        a, r = divmod(m, d)
        increment += w * a + max(Fraction(), w - b * (d - r))
    return dict(
        U=B + 2 * w * R,
        C=B + w * R,
        I=B + increment / m,
        Delta_C=w * R,
        Delta_P=w * R - increment / m,
        baseline=B,
    )


def primal_dual_witnesses(denominators=(3,), triangle_gain=3, star_gains=(2,)):
    """Base-scale explicit capped primal, CONF primal, and matching duals."""
    ds, w, bs = _parameters(denominators, triangle_gain, star_gains)
    base = shared_hub(ds, w, bs)
    R = sum((Fraction(1, d) for d in ds), Fraction())
    y = np.zeros((base.node_count, base.item_count))
    x = float(R / 2)
    y[0, :2] = x
    y[1, :2], y[2, :2] = (1 - x, x), (x, 1 - x)
    support = [(0, 2, float(1 - R)), (0, 3, float(R)), (1, 4, 1.0)]
    cp = np.zeros(base.node_count)
    up = np.zeros(base.node_count)
    cp[:3], up[:3] = (float(w),) * 3, (float(2 * w), float(w), float(w))
    cq, uq = [float(w)] * 2, [float(w)] * 2
    node, item = 3, 2
    for d, b in zip(ds, bs):
        cp[node : node + d + 1], up[node : node + d + 1] = (
            float(w / d),
            float(2 * w / d),
        )
        for j in range(d + 1):
            y[0, item + j] = float(1 - Fraction(1, d))
            leaves = [node + l for l in range(d + 1) if l != j]
            y[leaves, item + j] = float(Fraction(1, d))
            mask = sum(1 << v for v in leaves)
            support.extend(
                (
                    (item + j, 1, float(1 - Fraction(1, d))),
                    (item + j, mask, float(Fraction(1, d))),
                )
            )
            cq.append(float(d * b - w))
            uq.append(float(d * b - 2 * w))
        node += d + 1
        item += d + 1
    return dict(
        capped_primal=y,
        conf_support=[a for a in support if a[2] > 0],
        C_prices=cp,
        U_prices=up,
        C_content_duals=np.asarray(cq),
        U_content_duals=np.asarray(uq),
    )


def hard_witness(m, denominators=(3,), triangle_gain=3, star_gains=(2,)):
    """Construct the exact optimal additive, independently placeable chunks."""
    ds, w, bs = _parameters(denominators, triangle_gain, star_gains)
    if type(m) is not int or m < 1:
        raise ValueError("positive integer chunk count required")
    base = shared_hub(ds, w, bs)
    x = np.zeros((base.node_count, base.item_count * m), dtype=int)
    x[1, :m] = 1
    x[2, m : 2 * m] = 1
    node, item, hub_triangle = 3, 2, 0
    for d, b in zip(ds, bs):
        a, r = divmod(m, d)
        extra = int(w > b * (d - r))
        hub_triangle += a + extra
        for j in range(d + 1):
            absent = a + int(j < r + extra)
            first = (item + j) * m
            x[0, first + absent : first + m] = 1
            for l in range(d + 1):
                if l != j:
                    x[node + l, first : first + absent] = 1
        if extra:
            # One partially covered hub-absent chunk pays exactly d-r misses.
            x[node + r + extra : node + d + 1, item * m] = 0
        node += d + 1
        item += d + 1
    x[0, : min(m, hub_triangle)] = 1
    x[0, m : m + max(0, hub_triangle - m)] = 1
    return x


def check_primal_dual(denominators=(3,), triangle_gain=3, star_gains=(2,), tol=1e-7):
    """Independently enumerate CONF pricing and solve capped pricing LPs."""
    base = shared_hub(denominators, triangle_gain, star_gains)
    witness = primal_dual_witnesses(denominators, triangle_gain, star_gains)
    target = exact_values(1, denominators, triangle_gain, star_gains)
    y = witness["capped_primal"]
    normalization = np.zeros(base.item_count)
    loads = np.zeros(base.node_count)
    primal_c = 0.0
    for i, mask, mass in witness["conf_support"]:
        normalization[i] += mass
        for v in range(base.node_count):
            if mask >> v & 1:
                loads[v] += mass
        primal_c += mass * base.content_value(i, mask)
    c_violation = u_violation = 0.0
    for i in range(base.item_count):
        p, q = witness["C_prices"], witness["C_content_duals"][i]
        c_violation = max(
            c_violation,
            max(
                base.content_value(i, mask)
                - sum(p[v] for v in range(base.node_count) if mask >> v & 1)
                - q
                for mask in range(1 << base.node_count)
            ),
        )
        terms = [t for t in base.terms if t.content == i]
        n = base.node_count
        objective = np.r_[witness["U_prices"], [-t.gain for t in terms]]
        matrix = np.zeros((len(terms), n + len(terms)))
        for j, t in enumerate(terms):
            matrix[j, list(t.support)] = -1
            matrix[j, n + j] = 1
        result = linprog(
            objective,
            A_ub=matrix,
            b_ub=np.zeros(len(terms)),
            bounds=(0, 1),
            method="highs-ds",
            options={"threads": 1},
        )
        if result.status != 0:
            raise RuntimeError("independent capped pricing unresolved")
        u_violation = max(u_violation, -result.fun - witness["U_content_duals"][i])
    c_dual = float(
        witness["C_prices"] @ base.capacities + witness["C_content_duals"].sum()
    )
    u_dual = float(
        witness["U_prices"] @ base.capacities + witness["U_content_duals"].sum()
    )
    residuals = dict(
        capped_primal_error=abs(base.capped_value(y) - float(target["U"])),
        capped_capacity=base.residuals(y)["capacity"],
        conf_normalization=float(max(abs(normalization - 1))),
        conf_capacity=float(max(0.0, max(loads - base.capacities))),
        conf_primal_error=abs(primal_c - float(target["C"])),
        C_dual_error=abs(c_dual - float(target["C"])),
        U_dual_error=abs(u_dual - float(target["U"])),
        C_price_violation=c_violation,
        U_price_violation=u_violation,
    )
    if max(residuals.values()) > tol:
        raise RuntimeError(f"analytic certificate failed: {residuals}")
    return dict(
        residuals=residuals,
        rational_values={k: str(v) for k, v in target.items()},
        witness={
            k: v.tolist() if isinstance(v, np.ndarray) else v
            for k, v in witness.items()
        },
    )
