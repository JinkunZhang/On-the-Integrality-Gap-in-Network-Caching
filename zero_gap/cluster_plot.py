"""Draw a simplified, regular N32 partition schematic; no experiments.

This is an abstract multi-access incidence schematic, not a physical backbone.
All cache labels and block membership are retained, but display coordinates
are deliberately changed. Local users follow a regular near-cache access
template on a 2-4-2 mesh, rather than the full experimental incidence graph.
Four illustrative users per interface connect nearby, facing caches in both
blocks. Their display-only supports deliberately differ from the experiment.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerPatch
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

INK = "#273b48"
NODE_EDGE = "#8b2332"
NODE_FACE = "#fff1f1"
TEAL = "#247f90"
ORANGE = "#d68b43"
PURPLE = "#8963a5"
GRAY = "#bbc5ca"
CLUSTER_STYLE = dict(
    facecolor="#a7adb2", edgecolor="#a7adb2", alpha=0.26, linewidth=0.7
)
SLOT_ORDERS = [
    ["TR", "MR", "TL", "MCR", "BL", "BR", "ML", "MCL"],
    ["BL", "BR", "MCL", "MCR", "TL", "ML", "TR", "MR"],
    ["ML", "BL", "MCL", "MCR", "TL", "TR", "MR", "BR"],
    ["TL", "TR", "MCL", "MCR", "MR", "BR", "ML", "BL"],
]
BLOCK_CENTERS = np.array([[-1.6, 1.4], [1.6, 1.4], [1.6, -1.4], [-1.6, -1.4]])
# Each display user accesses its two or three nearest caches in the block.
# Twenty central users plus one additional user near each corner per block.
# Fifteen three-cache and nine two-cache supports keep the prior ratio close.
LOCAL_ACCESS_TEMPLATE = [
    ((-0.55, 0.24), ("TL", "ML", "MCL")),
    ((-0.12, 0.45), ("TL", "TR", "MCL")),
    ((0.55, 0.24), ("TR", "MCR", "MR")),
    ((0.12, 0.24), ("TR", "MCL", "MCR")),
    ((-0.12, 0.24), ("TL", "MCL", "MCR")),
    ((-0.55, -0.24), ("BL", "ML", "MCL")),
    ((0.12, -0.45), ("BL", "BR", "MCR")),
    ((0.12, -0.24), ("BR", "MCL", "MCR")),
    ((-0.12, -0.24), ("BL", "MCL", "MCR")),
    ((0.0, 0.65), ("TL", "TR")),
    ((0.0, -0.65), ("BL", "BR")),
    ((0.335, 0.325), ("TR", "MCR")),
    ((-0.335, -0.325), ("BL", "MCL")),
    ((0.335, -0.325), ("BR", "MCR")),
    ((0.12, 0.45), ("TL", "TR", "MCR")),
    ((-0.12, -0.45), ("BL", "BR", "MCL")),
    ((0.55, -0.24), ("BR", "MCR", "MR")),
    ((-0.79, 0.24), ("TL", "ML", "MCL")),
    ((-0.655, 0.0), ("ML", "MCL")),
    ((0.655, 0.0), ("MCR", "MR")),
    ((-0.825, 0.35), ("TL", "ML")),
    ((0.825, 0.35), ("TR", "MR", "MCR")),
    ((-0.825, -0.35), ("BL", "ML")),
    ((0.825, -0.35), ("BR", "MR", "MCR")),
]


def geometry():
    from .partition_totalgap_scaling import generate

    n, p = generate(32)
    assert n["N"] == 32 and len(p["blocks"]) == 4
    assert sorted(v for b in p["blocks"] for v in b) == list(range(32))
    assert all(len(b) == 8 for b in p["blocks"])
    owner = {v: j for j, b in enumerate(p["blocks"]) for v in b}
    crossing = {
        f for f, s in enumerate(n["supports"]) if len({owner[v] for v in s}) > 1
    }
    assert crossing == set(p["crossing_factors"]) and len(crossing) == 16
    assert len(n["supports"]) == 156
    assert sum(len(s) == 3 for s in n["supports"]) == 28
    assert (
        sum(len(s) == 2 and f not in crossing for f, s in enumerate(n["supports"]))
        == 112
    )
    xy = np.asarray(n["coordinates"])
    users = np.asarray([xy[s].mean(axis=0) for s in n["supports"]])
    return n, p, xy, users, crossing


def schematic():
    """Three-row 2-4-2 blocks with four illustrative users per interface."""
    n, p, _, _, crossing = geometry()
    centers = BLOCK_CENTERS.copy()
    slots = dict(
        TL=(-0.34, 0.65),
        TR=(0.34, 0.65),
        ML=(-0.98, 0),
        MCL=(-0.33, 0),
        MCR=(0.33, 0),
        MR=(0.98, 0),
        BL=(-0.34, -0.65),
        BR=(0.34, -0.65),
    )
    orders = SLOT_ORDERS
    xy = np.array(
        [centers[j] + slots[slot] for j, order in enumerate(orders) for slot in order]
    )
    lookup = {tuple(s): f for f, s in enumerate(n["supports"])}
    selected = []
    for j, block in enumerate(p["blocks"]):
        # Retain the previous fourteen local display-user IDs. Their actual
        # drawing supports and positions come from local_display below.
        node = {slot: block[k] for k, slot in enumerate(orders[j])}
        edges = [
            ("TL", "TR"),
            ("ML", "MCL"),
            ("MCL", "MCR"),
            ("MCR", "MR"),
            ("BL", "BR"),
            ("TL", "ML"),
            ("TL", "MCL"),
            ("TR", "MCR"),
            ("TR", "MR"),
            ("BL", "ML"),
            ("BL", "MCL"),
            ("BR", "MCR"),
            ("BR", "MR"),
        ]
        for left, right in edges:
            a, b = node[left], node[right]
            selected.append(lookup[tuple(sorted((a, b)))])
        selected.append(lookup[(block[0], block[1], block[7])])
        # Add ten display-user identities from the same block. Their diagram
        # endpoints are supplied by the expanded regular template, not by
        # their experimental factor supports.
        extras = [
            f
            for f, s in enumerate(n["supports"])
            if set(s) <= set(block) and f not in selected
        ]
        selected.extend(extras[:10])
    # Original crossing IDs identify sixteen display users, not exact supports.
    selected += sorted(crossing)
    selected = sorted(selected)
    _, users = local_display(n, selected)
    users.update(crossing_users(centers))
    return n, p, xy, users, crossing, centers, selected


def local_display(n, selected):
    """Regular straight-line local schematic; no frozen support is edited.

    Original factor IDs are retained as display-user identifiers only. The
    schematic incidence template need not match those factors.
    """
    supports = {}
    users = {}
    for j, order in enumerate(SLOT_ORDERS):
        fs = sorted(f for f in selected if all(v // 8 == j for v in n["supports"][f]))
        assert len(fs) == len(LOCAL_ACCESS_TEMPLATE)
        node = {slot: 8 * j + k for k, slot in enumerate(order)}
        for f, (point, slots) in zip(fs, LOCAL_ACCESS_TEMPLATE):
            supports[f] = [node[slot] for slot in slots]
            users[f] = BLOCK_CENTERS[j] + np.array(point)
    return supports, users


def crossing_users(centers):
    """Staggered interface layers keep shared-endpoint access fans apart."""
    cx, cy = centers[1]
    lanes = {
        140: ("h", cy + 0.65),
        141: ("h", cy + 0.14),
        142: ("h", cy - 0.2),
        143: ("h", cy - 0.65),
        148: ("h", -cy),
        149: ("h", -cy - 0.65),
        150: ("h", -cy + 0.65),
        151: ("h", -cy + 0.32),
        144: ("v", cx - 0.34),
        145: ("v", cx + 0.34),
        146: ("v", cx + 0.70),
        147: ("v", cx + 1.24),
        152: ("v", -cx - 0.34),
        153: ("v", -cx + 0.34),
        154: ("v", -cx - 1.24),
        155: ("v", -cx - 0.70),
    }
    users = {}
    for f, (axis, lane) in lanes.items():
        users[f] = np.array([0.0, lane] if axis == "h" else [lane, 0.0])
    users[145] = np.array([cx + 0.34, 0.08])
    users[146] = np.array([cx + 0.66, -0.15])
    return users


def display_supports(n, selected):
    """Display-only access enrichment; the frozen experiment is untouched.

    Pick the facing row/side near each user rather than remote experimental
    endpoints. Different users may access the same pair, as in multi-access
    systems; no unique-pair constraint is imposed on this illustration.
    """
    supports, _ = local_display(n, selected)
    supports.update(
        {
            140: [0, 12],
            141: [1, 13],
            142: [1, 13],
            143: [5, 8],
            144: [8, 20],
            145: [9, 21],
            146: [9, 22],
            147: [15, 22],
            148: [16, 28],
            149: [17, 29],
            150: [20, 25],
            151: [25, 16],
            152: [4, 24],
            153: [5, 25],
            154: [6, 30],
            155: [6, 30],
        }
    )
    return supports


def access_paths(xy, users, supports):
    """Each dashed branch starts exactly at its user, not at a cache.

    Starting each branch separately resets the dash phase at the user.
    All local supports are compact nearest-cache fans, so straight branches
    suffice. Moderate crossings are permitted; icon interceptions are not.
    """
    paths = {
        f: [np.array([users[f], xy[v]]) for v in support]
        for f, support in supports.items()
    }
    return paths


def visible_crossing_pairs(paths, xy):
    """Geometric layout proxy: proper crossings outside cache icons.

    Counts distinct branch pairs, not shared cache endpoints or intersections
    within the approximate icon footprint (.195 display-coordinate units).
    This is a drawing-quality diagnostic, not a network-theoretic quantity.
    """
    segments = [
        (f, k, a, b)
        for f, branches in paths.items()
        for k, path in enumerate(branches)
        for a, b in zip(path, path[1:])
    ]
    factors = np.array([s[0] for s in segments])
    branches = np.array([s[1] for s in segments])
    a = np.array([s[2] for s in segments])
    b = np.array([s[3] for s in segments])
    cross = lambda x, y: x[..., 0] * y[..., 1] - x[..., 1] * y[..., 0]
    r = (b - a)[:, None, :]
    s = (b - a)[None, :, :]
    delta = a[None, :, :] - a[:, None, :]
    den = cross(r, s)
    safe = np.where(abs(den) > 1e-10, den, 1.0)
    t = cross(delta, s) / safe
    u = cross(delta, r) / safe
    hit = (abs(den) > 1e-10) & (t > 1e-8) & (t < 1 - 1e-8) & (u > 1e-8) & (u < 1 - 1e-8)
    hit &= (factors[:, None] != factors[None, :]) & np.triu(
        np.ones(den.shape, dtype=bool), 1
    )
    i, j = np.where(hit)
    points = a[i] + t[i, j, None] * (b[i] - a[i])
    visible = (
        np.min(np.linalg.norm(points[:, None, :] - xy[None, :, :], axis=-1), axis=1)
        > 0.195
    )
    return {
        ((int(factors[ii]), int(branches[ii])), (int(factors[jj]), int(branches[jj])))
        for ii, jj in zip(i[visible], j[visible])
    }


def cluster_patch(center):
    return FancyBboxPatch(
        (center[0] - 1.15, center[1] - 0.85),
        2.3,
        1.7,
        boxstyle="round,pad=0,rounding_size=.13",
        zorder=0,
        **CLUSTER_STYLE,
    )


def rounded_legend_patch(
    legend, orig_handle, xdescent, ydescent, width, height, fontsize
):
    return FancyBboxPatch(
        (-xdescent, -ydescent),
        width,
        height,
        boxstyle=f"round,pad=0,rounding_size={height * 0.25}",
    )


def legend_handles():
    return [
        Line2D([], [], color=TEAL, ls="--", lw=1.25, label="Local access"),
        Line2D([], [], color=PURPLE, ls="--", lw=1.25, label="Cross-block access"),
        Line2D([], [], color=ORANGE, marker="D", ls="", ms=4, label="Users"),
        FancyBboxPatch(
            (0, 0),
            1,
            1,
            boxstyle="round,pad=0,rounding_size=.13",
            label="Block",
            **CLUSTER_STYLE,
        ),
    ]


def draw():
    n, p, xy, users, crossing, centers, selected = schematic()
    supports = display_supports(n, selected)
    paths = access_paths(xy, users, supports)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig, ax = plt.subplots(figsize=(3.9, 3.55))
    fig.subplots_adjust(left=0.025, right=0.975, bottom=0.02, top=0.98)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-2.94, 2.94)
    ax.set_ylim(-3.0, 2.63)
    for j, block in enumerate(p["blocks"]):
        center = centers[j]
        ax.add_patch(cluster_patch(center))
        dx, dy = [(-0.89, 0.66), (0.89, 0.66), (0.89, -0.66), (-0.89, -0.66)][j]
        ax.text(
            center[0] + dx,
            center[1] + dy,
            rf"$V_{{{j + 1}}}$",
            ha="center",
            va="center",
            fontsize=9.5,
            color=INK,
        )
    for f in selected:
        external = f in crossing
        for path in paths[f]:
            ax.plot(
                path[:, 0],
                path[:, 1],
                color=PURPLE if external else TEAL,
                ls=(0, (3, 2)),
                lw=1.1 if external else 1.0,
                alpha=0.85 if external else 0.7,
                dash_capstyle="round",
                zorder=1,
            )
    user_xy = np.array(list(users.values()))
    ax.scatter(
        user_xy[:, 0],
        user_xy[:, 1],
        s=14,
        marker="D",
        facecolors=ORANGE,
        edgecolors="white",
        linewidths=0.4,
        zorder=3,
    )
    ax.scatter(
        xy[:, 0],
        xy[:, 1],
        s=255,
        facecolors=NODE_FACE,
        edgecolors=NODE_EDGE,
        linewidths=1.5,
        zorder=5,
    )
    for v, point in enumerate(xy):
        ax.text(
            *point, str(v), ha="center", va="center", fontsize=10.5, color=INK, zorder=6
        )
    ax.legend(
        handles=legend_handles(),
        loc="lower center",
        frameon=False,
        fontsize=8.5,
        ncol=4,
        handlelength=0.9,
        handletextpad=0.4,
        borderpad=0,
        columnspacing=0.55,
        handler_map={FancyBboxPatch: HandlerPatch(patch_func=rounded_legend_patch)},
    )

    return fig
