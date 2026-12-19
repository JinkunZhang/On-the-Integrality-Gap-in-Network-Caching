import hashlib
import json

import networkx as nx
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

from .four_network_catalog_study import ROOT, SOURCES

INK = "#273b48"
TEAL = "#247f90"
NODE_EDGE = "#8b2332"
NODE_FACE = "#fff1f1"
ORANGE = "#d68b43"
PURPLE = "#8963a5"
GRAY = "#bbc5ca"


def load_templates():
    return {key: json.loads((ROOT / path).read_text()) for key, path in SOURCES.items()}


def audit_templates(templates):
    pair, femto, routed, abilene = (templates[k] for k in SOURCES)
    graph = nx.Graph(pair["graph_edges"])
    assert len(graph) == 8 and graph.number_of_edges() == 12
    assert nx.is_connected(graph) and all(d == 3 for _, d in graph.degree())
    assert len(pair["requests"]) == 12
    assert {tuple(sorted(r["access"])) for r in pair["requests"]} == {
        tuple(sorted(e)) for e in graph.edges()
    }
    assert routed["graph_edges"] == pair["graph_edges"]
    assert routed["k_access"] == 1 and routed["delta"] == 3
    assert femto["N"] == 8 and len(femto["users"]) == 160 and femto["radius"] == 100
    helpers = np.array(femto["helpers"])
    for user, request in zip(femto["users"], femto["requests"]):
        expected = np.flatnonzero(
            np.sum((helpers - user) ** 2, axis=1) <= 100**2
        ).tolist()
        assert request["access"] == expected
    assert abilene["N"] == 11 and len(abilene["graph_edges"]) == 14
    assert abilene["k_access"] == 3 and abilene["delta"] == 3
    audit = {}
    for key, template in templates.items():
        if key in {"routed", "abilene"}:
            physical = nx.Graph(template["graph_edges"])
            physical.add_edge(template["egress"], template["external_source"])
            for u, request in enumerate(template["requests"]):
                path = request["path"]
                assert path[0] == u and path[-1] == template["external_source"]
                assert len(path) == len(set(path))
                assert all(physical.has_edge(a, b) for a, b in zip(path, path[1:]))
                assert (
                    len(path) - 1
                    <= nx.shortest_path_length(physical, u, path[-1])
                    + template["delta"]
                )
                assert request["supports"] == [
                    sorted(set(request["access"]) | set(path[: j + 1]))
                    for j in range(len(path) - 1)
                ]
                if key == "routed":
                    assert request["access"] == [u]
            if key == "abilene":
                coordinates = np.array(template["coordinates"])
                for u, request in enumerate(template["requests"]):
                    nearest = sorted(
                        np.argsort(
                            np.sum((coordinates - coordinates[u]) ** 2, axis=1),
                            kind="stable",
                        )[:3].tolist()
                    )
                    assert request["access"] == nearest
        audit[key] = {
            "source": SOURCES[key],
            "source_file_sha256": hashlib.sha256(
                (ROOT / SOURCES[key]).read_bytes()
            ).hexdigest(),
            "template_sha256": template["template_sha256"],
            "N": template["N"],
            "physical_requesters": len(template["requests"]),
            "relations_from_frozen_template": True,
            "drawing_coordinates_define_access": key == "femto",
        }
    return audit


def graph_positions(template):
    """One fixed schematic layout, shared by panels (a) and (c)."""
    graph = nx.Graph(template["graph_edges"])
    positions = nx.spring_layout(graph, seed=26, iterations=300, scale=1)
    xy = np.array([positions[v] for v in range(template["N"])])
    xy -= (xy.min(axis=0) + xy.max(axis=0)) / 2
    xy /= np.max(np.ptp(xy, axis=0))
    xy = xy * 0.70 + np.array([0.47, 0.46])
    return {v: xy[v] for v in range(template["N"])}


def cache_nodes(ax, positions, *, labels=None, size=310):
    xy = np.array(list(positions.values()))
    ax.scatter(
        xy[:, 0],
        xy[:, 1],
        s=size,
        facecolors=NODE_FACE,
        edgecolors=NODE_EDGE,
        linewidths=1.8,
        zorder=6,
    )
    for node, point in positions.items():
        ax.text(
            *point,
            str(node) if labels is None else labels[node],
            ha="center",
            va="center",
            fontsize=9,
            color=INK,
            zorder=7,
        )


def links(ax, edges, positions):
    for a, b in edges:
        xy = np.array([positions[a], positions[b]])
        ax.plot(xy[:, 0], xy[:, 1], color=GRAY, lw=1.25, zorder=1)


def route(ax, path, positions, color, bend=0):
    for a, b in zip(path, path[1:]):
        ax.add_patch(
            FancyArrowPatch(
                positions[a],
                positions[b],
                arrowstyle="-|>",
                mutation_scale=10,
                shrinkA=9,
                shrinkB=10,
                linewidth=1.8,
                color=color,
                connectionstyle=f"arc3,rad={bend}",
                zorder=4,
            )
        )


def source(ax, positions, node):
    ax.scatter(
        *positions[node],
        marker="s",
        s=180,
        facecolors="white",
        edgecolors=INK,
        linewidths=1.8,
        zorder=8,
    )
    ax.text(
        positions[node][0],
        positions[node][1] + 0.050,
        "Origin",
        ha="center",
        va="bottom",
        color=INK,
        fontsize=8,
    )


def panel(ax, title, subtitle):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.axis("off")


def legend(ax, handles):
    item = ax.legend(
        handles=handles,
        loc="lower right",
        bbox_to_anchor=(1, -0.18),
        frameon=False,
        fontsize=9,
        handlelength=1.7,
        handletextpad=0.5,
        borderpad=0,
        labelspacing=0.35,
    )
    item.set_draggable(True)
    return item


def draw_pair(ax, template, positions):
    panel(ax, "(a) Pair-access", "Synthetic | 8 caches, 12 user groups")
    for a, b in template["graph_edges"]:
        xy = np.array([positions[a], positions[b]])
        ax.plot(
            xy[:, 0],
            xy[:, 1],
            color=TEAL,
            ls=(0, (3, 2)),
            lw=1.25,
            alpha=0.65,
            zorder=1,
        )
        mid = xy.mean(axis=0)
        ax.scatter(
            *mid,
            marker="D",
            s=28,
            facecolors=ORANGE,
            edgecolors="white",
            linewidths=0.5,
            zorder=5,
        )
    cache_nodes(ax, positions)
    legend(
        ax,
        [
            Line2D([], [], color=TEAL, ls="--", label="Access"),
            Line2D([], [], color=ORANGE, marker="D", ls="", ms=5, label="Users"),
        ],
    )


def draw_femto(ax, template):
    panel(ax, "(b) Spatial FemtoCaching", "Synthetic | 8 helpers, 160 users | R = 100")
    lo, span = 0.07, 0.84
    domain = Rectangle(
        (lo, lo),
        span,
        span,
        facecolor="#fbfcfd",
        edgecolor="#d8e0e4",
        linewidth=0.9,
        zorder=0,
    )
    ax.add_patch(domain)
    helpers = lo + np.array(template["helpers"]) / 250 * span
    users = lo + np.array(template["users"]) / 250 * span
    for h in helpers:
        disk = Circle(
            h,
            template["radius"] / 250 * span,
            facecolor=TEAL,
            edgecolor=TEAL,
            lw=0.75,
            alpha=0.09,
            zorder=1,
        )
        ax.add_patch(disk)
        disk.set_clip_path(domain)
    ax.scatter(
        users[:, 0], users[:, 1], s=8, color=ORANGE, alpha=0.68, linewidths=0, zorder=3
    )
    cache_nodes(ax, dict(enumerate(helpers)), size=245)
    legend(
        ax,
        [
            Line2D([], [], color=ORANGE, marker="o", ls="", ms=3.5, label="Users"),
            Line2D([], [], color=TEAL, alpha=0.55, lw=5, label="Coverage"),
        ],
    )


def draw_routed(ax, template, base_positions):
    panel(
        ax, "(c) Request-dependent routing", "Synthetic | 8 caches | Detour budget = 3"
    )
    positions = dict(base_positions)
    positions[template["external_source"]] = np.array([0.86, 0.91])
    links(ax, template["graph_edges"], positions)
    links(ax, [(template["egress"], template["external_source"])], positions)
    route(ax, template["requests"][1]["path"], positions, ORANGE, bend=0.035)
    route(ax, template["requests"][5]["path"], positions, PURPLE, bend=-0.035)
    cache_nodes(ax, {v: positions[v] for v in range(template["N"])})
    source(ax, positions, template["external_source"])
    legend(
        ax,
        [
            Line2D([], [], color=GRAY, lw=1.3, label="Backbone"),
            Line2D([], [], color=ORANGE, lw=1.8, label="Route 1"),
            Line2D([], [], color=PURPLE, lw=1.8, label="Route 5"),
        ],
    )
