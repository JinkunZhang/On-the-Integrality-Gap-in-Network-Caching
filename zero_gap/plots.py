"""Numerical illustrations and comparison plots."""

import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba

from .chunking import exact_values
from .triangle import compute


def make_absolute_figure(rows):
    """Publication styling; use the same certified dyadic points, not a new model.

    Muted moss green and ochre distinguish the areas from the red/blue
    content families in the accompanying shared-hub topology.
    """
    ms = np.array([r["experiment"]["m"] for r in rows])
    c = np.array([r["Delta_C"] for r in rows])
    p = np.array([r["Delta_P"] for r in rows])
    with plt.rc_context(
        {
            "font.size": 14,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    ):
        fig, ax = plt.subplots(figsize=(9, 4.8))
        ax.stackplot(
            ms,
            c,
            p,
            colors=["#5B8C5A", "#C49A36"],
            alpha=0.5,
            labels=["Absolute C-gap", "Absolute P-gap"],
            zorder=2,
        )
        ax.plot(
            ms,
            c + p,
            "o-",
            color="#33414a",
            linewidth=1.8,
            markersize=4.5,
            label="Total integrality gap",
            zorder=4,
            gid="total_gap",
        )
        # Piecewise-linear connection of the actual C values. This instance's
        # C gap is constant, so its interface is correctly horizontal.
        ax.plot(
            ms,
            c,
            "o-",
            color="#5B8C5A",
            linewidth=1.5,
            markersize=3.5,
            zorder=4,
            gid="C_gap_boundary",
        )
        ax.set_xscale("log", base=2)
        ax.set_xticks(ms, labels=ms)
        ax.set_ylim(0, max(c + p) * 1.14)
        ax.set_xlabel("chunk number $m$")
        ax.set_ylabel("gap value")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.7)
        ax.legend(
            loc="upper right",
            ncol=1,
            fontsize=12,
            frameon=True,
            fancybox=True,
            facecolor="white",
            edgecolor="#d0d0d0",
            framealpha=1,
            borderpad=0.65,
            labelspacing=0.6,
            borderaxespad=0.9,
        )
        fig.tight_layout()
    return fig


def chunk_plot():
    rows = [
        dict(
            experiment={"m": m},
            Delta_C=float(exact_values(m)["Delta_C"]),
            Delta_P=float(exact_values(m)["Delta_P"]),
        )
        for m in (1, 2, 4, 8, 16, 32, 64, 128)
    ]
    return make_absolute_figure(rows)


def triangle_plot(rows):
    plan = dict(alphas=[0.0, 0.56])
    coefficients = {a: compute(a)["d"] for a in plan["alphas"]}
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "legend.fontsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.15), layout="constrained")
    for ax, alpha, letter in zip(axes, plan["alphas"], ["a", "b"]):
        data = [r for r in rows if r["alpha"] == alpha]
        ks = np.array([r["K"] for r in data])
        values = np.array([r["mean_total_gap"] for r in data])
        lo = np.array([r["ci95_low"] for r in data])
        hi = np.array([r["ci95_high"] for r in data])
        observed = ax.errorbar(
            ks,
            values,
            yerr=np.stack([values - lo, hi - values]),
            fmt="o-",
            color="#287f8e",
            linewidth=1.6,
            markersize=4,
            capsize=2.5,
            elinewidth=0.85,
            label="Observed LP–IP gap",
            zorder=3,
        )
        dense = np.geomspace(ks[0], ks[-1], 300)
        (theory,) = ax.plot(
            dense,
            coefficients[alpha] * dense ** (1 - alpha),
            "--",
            color="#ba633b",
            linewidth=1.65,
            label="Analytical leading-order prediction",
            zorder=2,
        )
        ax.set_xscale("log", base=2)
        tick = [k for k in [8, 32, 128, 512, 2048, 4096] if k <= ks[-1]]
        if len(tick) > 5:
            tick.remove(2048)
        ax.set_xticks(tick, [str(k) for k in tick])
        ax.set_xlim(ks[0] / 1.17, ks[-1] * 1.17)
        ymax = max(max(hi), coefficients[alpha] * ks[-1] ** (1 - alpha))
        ymin = min(0.0, float(min(lo)))
        ax.set_ylim(ymin - 0.025 * ymax, ymax * 1.12)
        ax.set_xlabel("Catalog size K")
        ax.set_ylabel("Total integrality gap U - I")
        ax.set_title(rf"({letter}) $\alpha={alpha:g}$, $\rho=1/4$", pad=7)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.65, zorder=0)
        legend = ax.legend(
            handles=[observed, theory],
            loc="upper left",
            frameon=True,
            fancybox=True,
            facecolor="white",
            edgecolor="#c7c7c7",
            framealpha=1.0,
            borderpad=0.55,
            handlelength=2.3,
        )
        legend.get_frame().set_linewidth(0.7)
    return fig


def repair_plot(summary):
    if summary["unresolved_or_invalid"] or not summary["conditional_n"]:
        raise ValueError(
            "all catalogs must be classified and the one-correction cohort nonempty"
        )
    rows = summary["rows"]
    x = np.array([r["M"] for r in rows])
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 13,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig, ax = plt.subplots(figsize=(7.8, 5.0))
    fig.subplots_adjust(left=0.14, right=0.98, bottom=0.16, top=0.97)
    for key, label, color, marker in (
        ("uniform", "Uniform feasible repair (expected)", "#8b7961", "s"),
        ("repair", "Price-aware feasible repair", "#347b9b", "o"),
    ):
        y = np.array([r[f"{key}_mean"] for r in rows])
        ci = np.array([r[f"{key}_ci95"] for r in rows])
        if np.any(y <= 0):
            raise ValueError("zero aggregate needs an explicit non-log presentation")
        ax.plot(x, y, marker + "-", color=color, lw=2.0, ms=5.0, label=label)
        # Intervals touching zero are not replaced with small positive numbers.
        ax.fill_between(
            x, ci[:, 0], ci[:, 1], where=ci[:, 0] > 0, color=color, alpha=0.16, lw=0
        )
    p = summary["true_P"]
    if p["mean"] <= 0:
        raise ValueError("zero optimal-gap mean needs explicit non-log presentation")
    if p["ci95"][0] > 0:
        ax.axhspan(*p["ci95"], color="#b05252", alpha=0.14, lw=0)
    ax.axhline(
        p["mean"], color="#b05252", ls="--", lw=1.9, label=r"Optimal packing gap $C-I$"
    )
    ax.set(
        xscale="log",
        yscale="log",
        xlabel=r"Candidate budget $M$",
        ylabel="Mean absolute gain loss",
    )
    ax.set_xticks([1, 4, 16, 64, 256, 2048], ["1", "4", "16", "64", "256", "2,048"])
    ax.grid(alpha=0.17, which="major")
    ax.spines[["top", "right"]].set_visible(False)
    legend = ax.legend(
        loc="center left",
        bbox_to_anchor=(0.025, 0.42),
        frameon=True,
        facecolor="white",
        edgecolor="#bfc3c6",
        framealpha=1.0,
        fancybox=True,
        fontsize=11.5,
    )
    legend.get_frame().set_linewidth(1.0)
    return fig


def combined_plot(series):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelsize": 11,
            "legend.fontsize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.hashsalt": "partition_combined_accuracy",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.85,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "axes.facecolor": "white",
            "figure.facecolor": "white",
        }
    )
    fig, ax = plt.subplots(figsize=(7.2, 3.8), layout="constrained")
    for spec in series:
        ps = spec["points"]
        y = np.array([p["mean_accuracy_percent"] for p in ps])
        ci = np.array([p["ci95_percent"] for p in ps])
        control = spec["family"] != "original"
        ax.errorbar(
            [p["N"] for p in ps],
            y,
            yerr=np.stack([y - ci[:, 0], ci[:, 1] - y]),
            color=spec["color"],
            ecolor=to_rgba(spec["color"], 0.62),
            linestyle=spec["style"],
            marker=spec["marker"],
            markersize=5.5,
            markerfacecolor="white" if control else spec["color"],
            markeredgewidth=1.2,
            linewidth=1.65,
            capsize=2.8,
            elinewidth=0.85,
            label=spec["label"],
            zorder=3,
        )
    ax.set_xlabel("Network size N")
    ax.set_ylabel("Reconstruction accuracy (%)")
    ax.set_xticks([8, 16, 18, 24, 32])
    ax.set_xlim(6.5, 33.5)
    ax.set_ylim(50, 100)
    ax.set_yticks([50, 60, 70, 80, 90, 100])
    ax.grid(axis="y", color="#e7e7e7", linewidth=0.65, zorder=0)
    legend = ax.legend(
        loc="lower right",
        fancybox=True,
        framealpha=1.0,
        facecolor="white",
        edgecolor="#c7c7c7",
        borderpad=0.65,
        labelspacing=0.5,
        handlelength=2.8,
    )
    legend.get_frame().set_linewidth(0.8)

    return fig


def complete_summary(values):
    defined = [v for v in values if v is not None]
    complete = len(values) == 4 and len(defined) == 4
    return dict(
        planned=4,
        defined=len(defined),
        complete=complete,
        mean=math.fsum(defined) / 4 if complete else None,
        minimum=min(defined) if complete else None,
        maximum=max(defined) if complete else None,
    )


def accuracy_summary(level):
    """Transform each catalog before aggregation; retain negative scores."""
    values = [
        100 * (1 - abs(r["R"] - 1)) if r["R"] is not None else None
        for r in level["observations"]
    ]
    for row, value in zip(level["observations"], values):
        if value is not None:
            assert math.isclose(value, row["metrics"]["accuracy_percent"], abs_tol=1e-8)
    return dict(complete_summary(values), values=values)


def coupling_plot(rows):
    data = {"series": {"strength": [], "reach": []}, "all_planned_cells_complete": True}
    for group in ["strength", "reach"]:
        keys = sorted(
            {r["condition"] for r in rows if r["condition"].startswith(group)}
        )
        if group == "reach":
            keys.insert(0, "strength_03")
        for key in keys:
            obs = [
                dict(R=r["R"], metrics=dict(accuracy_percent=r["accuracy_percent"]))
                for r in rows
                if r["condition"] == key
            ]
            eta = next(r["eta_percent"] for r in rows if r["condition"] == key)
            assert len(obs) == 4
            data["series"][group].append(
                dict(condition=key, eta_percent=eta, observations=obs)
            )
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, ax = plt.subplots(figsize=(4.8, 2.9))
    fig.subplots_adjust(left=0.145, right=0.97, bottom=0.20, top=0.96)
    ax.axhline(100.0, color="#ABB0B5", ls=":", lw=0.7, zorder=0)
    observed = []
    plotted = []
    for phase, color, marker, label in [
        ("strength", "#247B89", "o", "Corridor strength"),
        ("reach", "#B87B31", "s", "Access reach"),
    ]:
        levels = data["series"][phase]
        scores = [accuracy_summary(s) for s in levels]
        x = [s["eta_percent"] for s in levels]
        y = [s["mean"] if s["complete"] else np.nan for s in scores]
        ax.plot(
            x,
            y,
            color=color,
            marker=marker,
            lw=1.35,
            ms=4.2,
            mfc=color,
            label=label,
            zorder=3,
            clip_on=False,
        )
        for level, s in zip(levels, scores):
            observed.extend(v for v in s["values"] if v is not None)
            if not s["complete"]:
                continue
            bars = ax.errorbar(
                level["eta_percent"],
                s["mean"],
                yerr=[[s["mean"] - s["minimum"]], [s["maximum"] - s["mean"]]],
                fmt="none",
                ecolor=color,
                lw=0.9,
                capsize=2.4,
                capthick=0.9,
                zorder=2,
            )
            for artist in (*bars.lines[1], *bars.lines[2]):
                artist.set_clip_on(False)
            plotted.append(
                dict(
                    intervention=phase,
                    condition=level["condition"],
                    eta_percent=level["eta_percent"],
                    **s,
                )
            )
    ax.set_xlim(0, 30)
    ax.set_xticks(range(0, 31, 5))
    bottom = min(observed + [100.0])
    top = max(observed + [100.0])
    span = max(10.0, top - bottom)
    ax.set_ylim(bottom - 0.20 * span, top + 0.09 * span)
    ax.set_xlabel("Cross-cluster request-gain fraction (%)")
    ax.set_ylabel("Reconstruction accuracy (%)")
    ax.tick_params(direction="out", length=3, width=0.7)
    legend = ax.legend(
        loc="lower left",
        frameon=True,
        fancybox=True,
        facecolor="white",
        edgecolor="#C7CBCD",
        framealpha=1,
        borderpad=0.5,
        labelspacing=0.35,
    )
    legend.get_frame().set_linewidth(0.7)
    if not data["all_planned_cells_complete"]:
        ax.set_title(
            "Incomplete grid: only complete four-catalog cells shown", fontsize=10
        )

    return fig
