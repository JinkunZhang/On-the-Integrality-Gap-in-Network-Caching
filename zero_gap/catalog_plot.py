"""Render the catalog-size and operating-point panels."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import topologies as topo
from .abilene_shortest_path import template
from .four_network_catalog_study import ALPHAS, CP_KS, CURVE_KS

NETWORKS = ("pair", "femto", "routed", "abilene_destination")
TITLES = (
    "Pair access",
    "Spatial FemtoCaching",
    "Request-dependent routing",
    "Abilene destination routing",
)
# Labels used on the four-panel figures.  Keep the two routing names explicit
# when they fit on one line so the panel letters are self-identifying.
COMPOSITE_TITLES = (
    "Pair access",
    "Spatial FemtoCaching",
    "Request-dependent routing",
    "Destination-based routing",
)
BLUE = "#247f90"
ORANGE = "#c68139"
INK = "#273b48"
COLORS = ("#4688a5", "#b66a2d", "#725b97", "#628447")

CP_BOTTOM = 1e-9


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.14)
    ax.set_axisbelow(True)


def k_axis(ax, ks):
    ax.set_xscale("log", base=2)
    ticks = [k for k in (8, 32, 128, 512, 2048) if k in ks]
    ax.set_xticks(ticks, labels=ticks)
    ax.minorticks_off()
    ax.set_xlim(min(ks) / 1.15, max(ks) * 1.15)
    ax.set_xlabel("Catalog size K")
    style(ax)


def frame(legend):
    legend.get_frame().set_edgecolor("#bfc3c6")
    legend.get_frame().set_linewidth(0.8)


def topology(ax, key, t):
    pos = topo.graph_positions(t["pair"])
    if key == "pair":
        topo.draw_pair(ax, t[key], pos)
    elif key == "femto":
        topo.draw_femto(ax, t[key])
    elif key == "routed":
        topo.draw_routed(ax, t[key], pos)
    else:
        base = template()
        positions = {
            0: (0.07, 0.86),
            1: (0.07, 0.57),
            2: (0.12, 0.30),
            3: (0.31, 0.68),
            4: (0.48, 0.54),
            5: (0.43, 0.19),
            6: (0.74, 0.29),
            7: (0.65, 0.58),
            8: (0.64, 0.79),
            9: (0.87, 0.55),
            10: (0.86, 0.82),
            11: (0.94, 0.955),
        }
        topo.panel(ax, "", "")
        topo.links(ax, base["graph_edges"], positions)
        topo.links(ax, [(10, 11)], positions)
        for v, w in base["next_hop"].items():
            topo.route(ax, [int(v), w], positions, ORANGE)
        topo.route(ax, [10, 11], positions, ORANGE)
        topo.cache_nodes(ax, {v: positions[v] for v in range(11)}, size=250)
        topo.source(ax, positions, 11)
        ax.legend(
            handles=[
                Line2D([], [], color=topo.GRAY, label="Backbone"),
                Line2D([], [], color=ORANGE, label="Forwarding"),
            ],
            loc="lower right",
            fontsize=10,
            frameon=False,
        )
    if ax.get_legend():
        leg = ax.get_legend()
        leg.set_bbox_to_anchor((1.0, -0.07))
        leg._loc = 4
        for text in leg.get_texts():
            text.set_fontsize(10)
    for text in ax.texts:
        if text.get_text() == "Origin":
            text.set_text("Content source")
            if key == "abilene_destination":
                text.set_ha("right")
        text.set_fontsize(10)


def topologies():
    t = topo.load_templates()
    topo.audit_templates(t)
    fig, axes = plt.subplots(1, 4, figsize=(12.8, 3.8))
    fig.subplots_adjust(left=0.02, right=0.985, top=0.92, bottom=0.26, wspace=0.20)
    for j, (ax, key) in enumerate(zip(axes, NETWORKS)):
        title = (
            TITLES[j]
            .replace("Request-dependent routing", "Request-dependent\nrouting")
            .replace("Abilene destination routing", "Abilene destination\nrouting")
        )
        topology(ax, key, t)
        ax.text(
            0.5,
            -0.18,
            f"({chr(97 + j)}) {title}",
            ha="center",
            va="top",
            transform=ax.transAxes,
            fontsize=12,
        )

    return fig


def cells_for(cells, key, ks):
    return [next(r for r in cells if r["network"] == key and r["K"] == k) for k in ks]


def cp_panel(ax, cells, key, show_legend=False):
    rows = cells_for(cells, key, CP_KS)
    ks = np.array(CP_KS)
    c = np.array([r["c"]["mean"] for r in rows])
    p = np.array([r["p"]["mean"] for r in rows])
    if key != "abilene_destination":
        ax.plot(
            ks,
            np.where(c > 1e-12, c, np.nan),
            "o-",
            color=BLUE,
            lw=1.8,
            ms=4,
            label="C-gap",
        )
    else:
        ax.text(
            0.5,
            0.87,
            "Exact C-gap = 0",
            ha="center",
            transform=ax.transAxes,
            color=BLUE,
            fontsize=11,
        )
    ax.plot(
        ks,
        np.where(p > 1e-12, p, np.nan),
        "s-",
        color=ORANGE,
        lw=1.8,
        ms=4,
        label="P-gap",
    )
    for k, y in zip(ks, p):
        if y <= 1e-12:
            ax.plot(
                k,
                -0.13,
                "x",
                color=ORANGE,
                transform=ax.get_xaxis_transform(),
                clip_on=False,
                ms=5,
            )
    ax.set_yscale("log")
    ax.set_ylim(CP_BOTTOM, 0.04)
    k_axis(ax, CP_KS)
    ax.xaxis.labelpad = 15
    if show_legend:
        frame(
            ax.legend(
                loc="lower left",
                framealpha=1,
                facecolor="white",
                fancybox=True,
                fontsize=11,
            )
        )


def cp(cells):
    fig, axes = plt.subplots(1, 4, figsize=(12.8, 3.8), sharey=True)
    fig.subplots_adjust(left=0.066, right=0.987, top=0.84, bottom=0.28, wspace=0.24)
    for j, (ax, key) in enumerate(zip(axes, NETWORKS)):
        cp_panel(ax, cells, key)
        ax.set_title(f"({chr(97 + j)}) {COMPOSITE_TITLES[j]}", loc="left", fontsize=12)
    axes[0].set_ylabel("Mean relative gap")
    handles = [
        Line2D([], [], color=BLUE, marker="o", label="C-gap"),
        Line2D([], [], color=ORANGE, marker="s", label="P-gap"),
        Line2D(
            [], [], color=ORANGE, marker="x", ls="", label="Numerical zero (off-axis)"
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=11,
        bbox_to_anchor=(0.51, 1.0),
    )

    return fig


def d_panel(ax, cells, key):
    rows = cells_for(cells, key, CURVE_KS)
    ks = np.array(CURVE_KS)
    s = [r["d"] for r in rows]
    if key == "abilene_destination":
        ax.plot(ks, np.zeros(len(ks)), "o-", color=BLUE, lw=1.8, ms=4)
        ax.set_ylim(-0.00005, 0.001)
        ax.text(
            0.5,
            0.72,
            "Exact C-gap = 0",
            ha="center",
            transform=ax.transAxes,
            color=BLUE,
            fontsize=11,
        )
        ax.set_yticks([0, 0.0005, 0.001])
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3), useMathText=True)
    else:
        ax.fill_between(
            ks,
            [r["q10"] for r in s],
            [r["q90"] for r in s],
            color=BLUE,
            alpha=0.10,
            lw=0,
        )
        ax.fill_between(
            ks,
            [r["q25"] for r in s],
            [r["q75"] for r in s],
            color=BLUE,
            alpha=0.23,
            lw=0,
        )
        ax.errorbar(
            ks,
            [r["mean"] for r in s],
            yerr=[r["ci95_half"] for r in s],
            fmt="o-",
            color=BLUE,
            lw=1.8,
            ms=4,
            capsize=2,
        )
        ax.set_ylim(0, max(r["q90"] for r in s) * 1.18)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3), useMathText=True)
    k_axis(ax, CURVE_KS)


def convergence(cells):
    handles = [
        Patch(color=BLUE, alpha=0.10, label="10-90% catalogs"),
        Patch(color=BLUE, alpha=0.23, label="Interquartile range"),
        Line2D([], [], color=BLUE, marker="o", label="Mean + 95% CI"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(12.8, 3.8))
    fig.subplots_adjust(left=0.073, right=0.987, top=0.80, bottom=0.21, wspace=0.40)
    for j, (ax, key) in enumerate(zip(axes, NETWORKS)):
        d_panel(ax, cells, key)
        ax.set_title(
            f"({chr(97 + j)}) {COMPOSITE_TITLES[j]}", loc="left", fontsize=12, pad=15
        )
    axes[0].set_ylabel(r"$\widehat d_K=K^{\alpha-1}(U-C)$")
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=11)

    return fig


def heat_panel(ax, data):
    im = ax.imshow(
        data["normalized"],
        origin="lower",
        aspect="auto",
        interpolation="none",
        cmap="magma",
        vmin=0,
        vmax=1,
        extent=(1 / 32, 31 / 32, -0.5, 8.5),
    )
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75], labels=["0", "0.25", "0.5", "0.75"])
    ax.set_yticks(
        range(9), labels=[f"{a:g}" if j % 2 == 0 else "" for j, a in enumerate(ALPHAS)]
    )
    ax.set_xlabel(r"Capacity fraction $\rho$")
    ax.set_ylabel(r"Zipf parameter $\alpha$")
    ax.set_box_aspect(1)
    ax.tick_params(length=2.5)
    return im


def routing_panel(ax, routing_rows, xlim=None):
    rows = routing_rows
    if xlim is not None:
        rows = [r for r in rows if xlim[0] <= r["p"] <= xlim[1]]
    x = np.array([r["p"] for r in rows])
    y = np.array([r["mean_d_hat"] for r in rows])
    ci = np.array([[r["ci95_low"], r["ci95_high"]] for r in rows])
    errors = ax.errorbar(
        x,
        y,
        yerr=np.array([y - ci[:, 0], ci[:, 1] - y]),
        fmt="o-",
        color=BLUE,
        lw=1.8,
        ms=4,
        capsize=2,
    )
    # Keep endpoint error-bar caps whole without changing the exact x limits
    # or the clipping of the curve and its markers.
    for artist in (*errors.lines[1], *errors.lines[2]):
        artist.set_clip_on(False)
    ax.plot(0, 0, marker="D", ms=5, mfc="white", mec=INK, zorder=5)
    ax.set_xlim((-0.025, 1.025) if xlim is None else xlim)
    ax.set_ylim(0, float(ci.max() * 1.16))
    ticks = [0, 0.25, 0.5, 0.75, 1]
    if xlim is not None:
        ticks = [p for p in ticks if xlim[0] <= p <= xlim[1]]
    ax.set_xticks(ticks)
    ax.set_xlabel(r"Routing deviation probability $p$")
    ax.set_ylabel(r"Mean $\widehat d_K$")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3), useMathText=True)
    ax.set_box_aspect(1)
    style(ax)


def operating_heatmap_figure(maps):
    fig = plt.figure(figsize=(13.5, 3.8))
    axes = [fig.add_axes([0.055 + j * 0.228, 0.22, 0.177, 0.62]) for j in range(3)]
    for j, (ax, data) in enumerate(zip(axes, maps)):
        im = heat_panel(ax, data)
        ax.set_title(
            f"({chr(97 + j)}) {COMPOSITE_TITLES[j]}", loc="left", fontsize=12, pad=12
        )
    cb = fig.colorbar(
        im, cax=fig.add_axes([0.704, 0.24, 0.012, 0.59]), ticks=[0, 0.5, 1]
    )
    cb.set_label("Mean / row maximum", fontsize=10)
    cb.ax.tick_params(labelsize=9)
    return fig


def operating(maps, routing_rows):
    fig = operating_heatmap_figure(maps)
    ax = fig.add_axes([0.807, 0.22, 0.177, 0.62])
    routing_panel(ax, routing_rows, xlim=(0, 0.5))
    ax.set_title(f"(d) {COMPOSITE_TITLES[3]}", loc="left", fontsize=12, pad=12)

    return fig
