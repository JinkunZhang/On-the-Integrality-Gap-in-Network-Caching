"""Three independent raw Exp edge streams; no normalization or source."""

from .finite_partition_validation import digest as _digest
from .finite_partition_validation import plain


def digest(v):
    return _digest(plain(v))


import numpy as np

from .general_coverage import CoverageInstance, CoverageTerm

EDGES = ((0, 1), (1, 2), (0, 2))
SEED_NAMESPACE = 73519011


def build(job):
    k = job["K"]
    alpha = job["alpha"]
    entropy = [
        20261009,
        SEED_NAMESPACE,
        job["seed_phase"],
        int(round(alpha * 100)),
        k,
        job["replicate"],
    ]
    marks = np.random.default_rng(np.random.SeedSequence(entropy)).exponential(
        1.0, (k, 3)
    )
    gains = marks * np.arange(1, k + 1, dtype=float)[:, None] ** (-alpha)
    inst = CoverageInstance(
        (k // 4,) * 3,
        k,
        tuple(
            CoverageTerm(i, edge, float(gains[i, e]))
            for i in range(k)
            for e, edge in enumerate(EDGES)
        ),
        "raw_exp_triangle",
    )
    raw = dict(
        seed_entropy=entropy,
        bit_generator="PCG64",
        marks=marks.tolist(),
        gains=gains.tolist(),
        edges=EDGES,
        capacities=inst.capacities,
        alpha=alpha,
        K=k,
        normalization="none; raw Exp marks times unnormalized rank^-alpha",
        expected_unranked_gain=3.0,
        marks_sha256=digest(marks),
        input_sha256=digest(inst.to_dict()),
    )
    return inst, raw


def direct_gain(gains, x):
    x = np.asarray(x)
    hits = np.stack([np.maximum(x[u], x[v]) for u, v in EDGES], axis=1)
    return float(np.sum(np.asarray(gains) * hits))


import math

from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar

EPSABS = 2e-12
EPSREL = 2e-12


def f(z, which):
    # expm1 preserves the nonzero first derivative at z=0.
    u = -3 * math.expm1(-1.5 * z) - 3 * z * math.exp(-z)
    return u if which == "U" else u + math.exp(-1.5 * z) * (-math.expm1(-1.5 * z)) / 3


def fp(z, which):
    if which == "U":
        return 4.5 * math.exp(-1.5 * z) - 3 * (1 - z) * math.exp(-z)
    return math.exp(-3 * z) + 4 * math.exp(-1.5 * z) - 3 * (1 - z) * math.exp(-z)


def integral(z, alpha, which, derivative=False, power=8, epsabs=EPSABS, epsrel=EPSREL):
    if alpha == 0:
        return (fp if derivative else f)(z, which), 0.0

    def kernel(s):
        if s == 0:
            return 0.0
        u = s ** (power * alpha)
        if derivative:
            return power * s ** (power - 1) * fp(z * u, which)
        return power * s ** (power - 1) * (f(z * u, which) / u)

    return quad(kernel, 0.0, 1.0, epsabs=epsabs, epsrel=epsrel, limit=250)


def optimum(alpha, rho, which):
    slope = lambda z: integral(z, alpha, which, True)[0] - 3 * rho
    objective = lambda z: integral(z, alpha, which)[0] - 3 * rho * z
    upper = 2.0
    while slope(upper) >= 0:
        upper *= 2
    if not slope(0) > 0:
        raise ValueError("expected interior optimum absent")
    z = brentq(slope, 0.0, upper, xtol=5e-14, rtol=5e-14)
    val, error = integral(z, alpha, which)
    R = val - 3 * rho * z
    # Independent bounded value optimization verifies derivative-root approach.
    bounded = minimize_scalar(
        lambda x: -objective(x),
        bounds=(0.0, upper),
        method="bounded",
        options={"xatol": 2e-11},
    )
    alternate, alternate_error = integral(
        z, alpha, which, power=4, epsabs=5e-13, epsrel=5e-13
    )
    if (
        abs(alternate - val) > 2e-10
        or abs(-bounded.fun - R) > 2e-10
        or abs(slope(z)) > 2e-10
    ):
        raise ValueError("quadrature or scalar optimality verification failed")
    if R < max(objective(0.0), objective(upper)) - 1e-12:
        raise ValueError("endpoint check failed")
    return dict(
        which=which,
        z_star=z,
        R=R,
        quadrature_absolute_error_estimate=error,
        alternate_transform_error_estimate=alternate_error,
        transform_value_discrepancy=abs(alternate - val),
        derivative_residual=slope(z),
        search_bracket=[0.0, upper],
        endpoint_objectives=[objective(0.0), objective(upper)],
        bounded_optimizer_price=float(bounded.x),
        bounded_optimizer_value=-float(bounded.fun),
        independent_value_optimizer_discrepancy=abs(-bounded.fun - R),
    )


def compute(alpha, rho=0.25):
    U = optimum(alpha, rho, "U")
    C = optimum(alpha, rho, "C")
    return dict(alpha=alpha, rho=rho, U=U, C=C, d=C["R"] - U["R"])
