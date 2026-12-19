import matplotlib.pyplot as plt
import numpy as np

from .four_network_catalog_study import CURVE_SEEDS, NETWORKS

LABELS = (
    "3-regular pair-access",
    "Spatial FemtoCaching",
    "Request-dependent routing",
    "Abilene access + routing",
)
COLORS = ("#4688a5", "#b66a2d", "#725b97", "#628447")
MARKERS = ("o", "s", "D", "^")
ZERO_TOL = 1e-9  # Existing four-network numerical-zero reporting threshold.
ABS_REFERENCE_K = 8
ABS_REFERENCE_VALUE = 1e-3  # Fixed visual anchor, not a data-fitted intercept.


def mean_interval(values, seed):
    a = np.asarray(values, dtype=float)
    if len(a) != CURVE_SEEDS or np.any(a < 0):
        raise ValueError("Need all 32 nonnegative, unconditioned catalog gaps")
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    means = a[rng.integers(len(a), size=(20000, len(a)))].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return dict(
        mean=float(a.mean()),
        ci95_low=float(lo),
        ci95_high=float(hi),
        all_numerical_zero=bool(np.all(a == 0)),
        n=len(a),
        positive_count=int(np.count_nonzero(a)),
    )


def make_figure(cells):
    normalized = False
    fig, ax = plt.subplots(figsize=(9.3, 6.1) if normalized else (7.5, 4.8))
    fig.subplots_adjust(
        left=0.13,
        right=0.975,
        top=0.81 if normalized else 0.965,
        bottom=0.29 if normalized else 0.235,
    )
    bottom = 1e-7 if not normalized else 1e-4
    top = 0.02 if not normalized else 30.0
    for ni, (network, label, color, marker) in enumerate(
        zip(NETWORKS, LABELS, COLORS, MARKERS)
    ):
        rows = [r for r in cells if r["network"] == network]
        ax.plot(
            [r["K"] for r in rows],
            [np.nan if r["all_numerical_zero"] else r["mean"] for r in rows],
            color=color,
            marker=marker,
            ms=5,
            lw=1.7,
            label=label,
        )
        for r in rows:
            if r["all_numerical_zero"]:
                ax.plot(
                    r["K"],
                    -0.085 - 0.032 * ni,
                    marker="v",
                    mfc="white",
                    mec=color,
                    ms=6,
                    ls="none",
                    transform=ax.get_xaxis_transform(),
                    clip_on=False,
                )
            else:
                ax.vlines(
                    r["K"],
                    max(bottom, r["ci95_low"]),
                    r["ci95_high"],
                    color=color,
                    alpha=0.55,
                    lw=1,
                )
                if r["ci95_low"] == 0:
                    ax.annotate(
                        "",
                        xy=(r["K"], bottom * 1.03),
                        xytext=(r["K"], bottom * 2.3),
                        arrowprops=dict(arrowstyle="->", color=color, lw=0.9),
                    )
    if not normalized:
        ks = np.array(sorted({r["K"] for r in cells}), dtype=float)
        ax.plot(
            ks,
            ABS_REFERENCE_VALUE * (ks / ABS_REFERENCE_K) ** -1.0,
            "--",
            color="#444444",
            lw=1.5,
            label=r"$K^{-1}$ reference",
        )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ticks = sorted({r["K"] for r in cells})
    ax.set_xticks(ticks, labels=ticks)
    ax.set_xlim(ticks[0] / 1.18, ticks[-1] * 1.18)
    ax.set_ylim(bottom, top)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.16)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=11)
    ax.set_xlabel("Catalog size K", fontsize=12, labelpad=18)
    ax.set_ylabel(
        "normalized mean absolute P-gap" if normalized else "Mean absolute P-gap",
        fontsize=12,
    )
    if not normalized:
        # Physical axes rectangle (not the full canvas): width : height = 1.8 : 1.
        ax.set_box_aspect(1 / 1.8)
        legend = ax.legend(
            loc="lower left",
            bbox_to_anchor=(0.035, 0.07),
            frameon=True,
            fancybox=True,
            framealpha=1.0,
            facecolor="white",
            edgecolor="#b8b8b8",
            fontsize=10,
            labelspacing=0.6,
            borderpad=0.7,
        )
        legend.get_frame().set_linewidth(0.8)
        return fig
