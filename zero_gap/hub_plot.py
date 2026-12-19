import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, PathPatch
from matplotlib.path import Path as VectorPath

INK = "#33414a"
LINK = "#879198"
EDGES = {"T": "#8b2332", "S": "#327894"}
FILLS = {"T": "#ffd2cf", "S": "#d7e9f2"}
USER_SCALE = 2.15
ACCESS_WIDTH = 2.7
# Leaf row above a shallow a,h,b triangle; users sit slightly off its sides.
CACHES = {
    "a": (4, -1.4),
    "h": (10.25, 0.9),
    "b": (16.5, -1.4),
    **{f"l{j}": (2 + 5.5 * j, 5) for j in range(4)},
}
CAPACITIES = {name: 3 if name == "h" else 1 for name in CACHES}
TERMS = [
    (f"T{i}", support, 3)
    for support in (("h", "a"), ("h", "b"), ("a", "b"))
    for i in range(2)
]
USERS = [
    (6.7, -0.90),
    (8, -0.90),
    (12.5, -0.90),
    (13.8, -0.90),
    (9.5, -1.90),
    (11, -1.90),
]
for leaf in range(4):
    for index, item in enumerate(j for j in range(4) if j != leaf):
        TERMS.append((f"S{item}", ("h", f"l{leaf}"), 2))
        # One separated, horizontal user group below each leaf.
        USERS.append((CACHES[f"l{leaf}"][0] + 0.85 * (index - 1), 2.7))

GROUPS = [
    (tuple(f"T{i}" for i in range(2)), support, 3)
    for support in (("h", "a"), ("h", "b"), ("a", "b"))
]
GROUP_USERS = [(7.1, -0.85), (13.4, -0.85), (10.25, -1.90)]
for leaf in range(4):
    GROUPS.append((tuple(f"S{j}" for j in range(4) if j != leaf), ("h", f"l{leaf}"), 2))
    GROUP_USERS.append((CACHES[f"l{leaf}"][0], 2.7))


def user_icon(ax, xy, family, scale=1.40):
    """Same head/body silhouette and palette as the C/P-gap triptychs."""
    x, y = xy
    head = Circle(
        (x, y + 0.16 * scale),
        0.105 * scale,
        facecolor=FILLS[family],
        edgecolor=EDGES[family],
        lw=2.7,
        zorder=5,
    )
    offsets = [
        (-0.19, -0.23),
        (-0.19, -0.09),
        (-0.15, 0.025),
        (-0.08, 0.025),
        (-0.045, -0.014),
        (0.045, -0.014),
        (0.08, 0.025),
        (0.15, 0.025),
        (0.19, -0.09),
        (0.19, -0.23),
        (-0.19, -0.23),
    ]
    body = PathPatch(
        VectorPath(
            [(x + dx * scale, y + dy * scale) for dx, dy in offsets],
            [VectorPath.MOVETO] + [VectorPath.CURVE4] * 9 + [VectorPath.CLOSEPOLY],
        ),
        facecolor=FILLS[family],
        edgecolor=EDGES[family],
        lw=2.7,
        zorder=5,
    )
    ax.add_patch(head)
    ax.add_patch(body)
    return head, body


def cache_icon(ax, xy, radius=0.78):
    x, y = xy
    r = radius
    verts = [
        (x - r, y + 0.55 * r),
        (x - r, y - 0.55 * r),
        (x - r, y - 0.95 * r),
        (x + r, y - 0.95 * r),
        (x + r, y - 0.55 * r),
        (x + r, y + 0.55 * r),
        (x - r, y + 0.55 * r),
    ]
    body = PathPatch(
        VectorPath(
            verts,
            [
                VectorPath.MOVETO,
                VectorPath.LINETO,
                VectorPath.CURVE4,
                VectorPath.CURVE4,
                VectorPath.CURVE4,
                VectorPath.LINETO,
                VectorPath.CLOSEPOLY,
            ],
        ),
        facecolor="#d1d6da",
        edgecolor=INK,
        lw=2.7,
        zorder=7,
    )
    ax.add_patch(body)
    ax.add_patch(
        Ellipse(
            (x, y + 0.55 * r),
            2 * r,
            0.60 * r,
            facecolor="#eef0f2",
            edgecolor=INK,
            lw=2.7,
            zorder=8,
        )
    )


def make_figure(detailed=False):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "font.size": 16,
        }
    )
    fig = plt.figure(figsize=(16, 8))
    ax = fig.add_axes((0.02, 0.15, 0.96, 0.82))
    ax.set(xlim=(-0.4, 21), ylim=(-3.2, 6.45), aspect="equal")
    ax.axis("off")
    entries = (
        [((content,), support, gain) for content, support, gain in TERMS]
        if detailed
        else GROUPS
    )
    locations = USERS if detailed else GROUP_USERS
    for index, ((contents, support, gain), xy) in enumerate(zip(entries, locations)):
        family = contents[0][0]
        for cache in support:
            target = CACHES[cache]
            (line,) = ax.plot(
                (xy[0], target[0]),
                (xy[1], target[1]),
                color=LINK,
                lw=ACCESS_WIDTH,
                linestyle=(0, (3.5, 2.5)),
                zorder=1,
            )
            line.set_gid(f"access_{index}_{cache}")
        head, body = user_icon(ax, xy, family, scale=1.75 if detailed else USER_SCALE)
        head.set_gid(f"user_head_{index}_{'_'.join(contents)}")
        body.set_gid(f"user_body_{index}_{'_'.join(contents)}")
        label_xy = (xy[0], xy[1] + 0.87)
        content_label = ",".join(f"{content[0]}_{content[1]}" for content in contents)
        ax.text(
            *label_xy,
            f"${content_label}$",
            ha="center",
            va="center",
            fontsize=23,
            color=EDGES[family],
            zorder=10,
            gid=f"label_{index}",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
        )
    for name, xy in CACHES.items():
        cache_icon(ax, xy)
        label = rf"$\ell_{name[1]}$" if name.startswith("l") else name
        name_xy = (xy[0], xy[1] + 1.12)
        capacity_xy = (
            (xy[0] - 1.62, xy[1]) if name.startswith("l") else (xy[0], xy[1] - 1.17)
        )
        ax.text(
            *name_xy,
            label,
            ha="center",
            va="center",
            fontsize=27,
            fontweight="bold",
            color=INK,
        )
        ax.text(
            *capacity_xy,
            rf"$c={CAPACITIES[name]}$",
            ha="center",
            va="center",
            fontsize=22,
            color=INK,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
        )
    legend = fig.add_axes((0.06, 0.015, 0.88, 0.10))
    legend.set(xlim=(0, 26), ylim=(0, 1), aspect="equal")
    legend.axis("off")
    user_icon(legend, (0.4, 0.45), "T", scale=1.45)
    legend.text(
        0.9,
        0.45,
        "T requests" if detailed else "T-user group",
        fontsize=21,
        va="center",
        color=INK,
    )
    user_icon(legend, (8.5, 0.45), "S", scale=1.45)
    legend.text(
        9,
        0.45,
        "S requests" if detailed else "S-user group",
        fontsize=21,
        va="center",
        color=INK,
    )
    cache_icon(legend, (18, 0.45), radius=0.35)
    legend.text(18.6, 0.45, "Cache", fontsize=21, va="center", color=INK)
    legend.plot(
        (22.4, 23.1),
        (0.45, 0.45),
        color=LINK,
        lw=ACCESS_WIDTH,
        linestyle=(0, (3.5, 2.5)),
    )
    legend.text(23.4, 0.45, "Access", fontsize=21, va="center", color=INK)
    return fig
