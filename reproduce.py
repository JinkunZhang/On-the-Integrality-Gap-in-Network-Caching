"""Rebuild the paper's numerical figures and table using the released observations."""

import csv
import json
import warnings
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as student_t

from zero_gap import (
    absolute_plot,
    catalog_plot,
    chunking,
    cluster_plot,
    hub_plot,
    plots,
    repair,
    triangle,
)
from zero_gap.four_network_catalog_study import (
    ALPHAS,
    CP_KS,
    CURVE_KS,
    NETWORKS,
    RHOS,
    ROOT,
)

DATA = ROOT / "data"
OUT = ROOT / "output"


def number(x):
    if not x:
        return None
    try:
        return int(x)
    except ValueError:
        try:
            return float(x)
        except ValueError:
            return x


def read(name):
    with (DATA / name).open(encoding="utf8") as f:
        if name.endswith(".json"):
            return json.load(f)
        return [{k: number(v) for k, v in row.items()} for row in csv.DictReader(f)]


def stats(x):
    a = np.asarray(x, dtype=float)
    assert len(a) == 32
    q = np.quantile(a, [0.1, 0.25, 0.75, 0.9])
    return dict(
        mean=a.mean(),
        ci95_half=student_t.ppf(0.975, 31) * a.std(ddof=1) / np.sqrt(32),
        q10=q[0],
        q25=q[1],
        q75=q[2],
        q90=q[3],
    )


def catalog_data():
    groups = defaultdict(list)
    for r in read("catalogs.csv"):
        groups[r["network"], r["phase"], r["K"], r["alpha"], r["rho"]].append(r)

    def cell(net, k, a=0, rho=0.25, phase="curve"):
        group = groups[net, phase, k, a, rho]
        assert [r["seed"] for r in group] == list(range(8 if phase == "heat" else 32))
        u, c, i = (np.array([r[key] for r in group], float) for key in ("U", "C", "I"))
        assert np.all(u >= c - 1e-6)
        return u, c, i

    curves = []
    for net in catalog_plot.NETWORKS:
        for k in CURVE_KS:
            u, c, i = cell(net, k)
            gap = np.maximum(0, u - c)
            row = dict(network=net, K=k, c=stats(gap / u), d=stats(gap / k))
            if k in CP_KS:
                assert np.all(c >= i - 1e-6)
                row["p"] = stats(np.maximum(0, c - i) / c)
            curves.append(row)
    absolute = []
    for j, net in enumerate(NETWORKS):
        for k in CP_KS:
            _, c, i = cell(net, k)
            estimates = absolute_plot.mean_interval(
                np.where(c - i > 1e-9, c - i, 0.0), [20261009, j, k]
            )
            absolute.append(dict(network=net, K=k, **estimates))
    maps = []
    table = []
    for net in NETWORKS[:3]:
        means = np.zeros((len(ALPHAS), len(RHOS)))
        relative = []
        for j, a in enumerate(ALPHAS):
            for l, rho in enumerate(RHOS):
                u, c, _ = cell(net, 512, a, rho, "heat")
                gap = np.maximum(0, u - c)
                means[j, l] = 512 ** (a - 1) * gap.mean()
                if a in (0.0, 0.5, 1.0) and rho in (0.0625, 0.25, 0.5):
                    relative.append(100 * np.mean(gap / u))
        maps.append(
            dict(
                network=net,
                means=means,
                normalized=means / means.max(axis=1, keepdims=True),
            )
        )
        table.append([net, *relative])
    table.append(["abilene_destination", *([0.0] * 9)])
    return curves, absolute, maps, table


def check_summaries():
    routing = read("routing.csv")
    templates = read("routing_templates.csv")
    for row in routing:
        p = row["p"]
        vals = np.array([r["mean_d_hat"] for r in templates if r["p"] == p])
        assert len(vals) == 100
        rng = np.random.default_rng(
            np.random.SeedSequence([20261009, 903, round(10 * p)])
        )
        boot = vals[rng.integers(100, size=(20000, 100))].mean(axis=1)
        np.testing.assert_allclose(
            [vals.mean(), *np.quantile(boot, [0.025, 0.975])],
            [row["mean_d_hat"], row["ci95_low"], row["ci95_high"]],
            atol=1e-12,
        )
    supply = read("repair.json")
    cohort = read("repair_cohort.csv")
    assert [r["seed"] for r in cohort] == supply["conditional_seeds"]
    x = np.array(
        [
            [r["M" + str(m)] for m in repair.FACTORS]
            + [r["uniform"], r["P"], r["full"]]
            for r in cohort
        ]
    )
    summary, _ = repair.paired_bootstrap(x, seed=(20261009, 122))
    for i, row in enumerate(supply["rows"]):
        for j, key in ((i, "repair"), (-3, "uniform")):
            np.testing.assert_allclose(
                [summary[k][j] for k in ("mean", "ci95_low", "ci95_high")],
                [row[key + "_mean"], *row[key + "_ci95"]],
                atol=1e-12,
            )
    np.testing.assert_allclose(summary["mean"][-2], supply["true_P"]["mean"])
    points = read("triangle.csv")
    for a in (0.0, 0.56):
        coefficient = triangle.compute(a)["d"]
        for row in points:
            if row["alpha"] != a:
                continue
            np.testing.assert_allclose(
                [
                    coefficient,
                    coefficient * row["K"] ** (1 - a),
                    row["mean_U"] - row["mean_I"],
                ],
                [row["analytical_d"], row["prediction"], row["mean_total_gap"]],
                atol=1e-10,
            )
    series = read("partition.json")
    for spec in series:
        for point in spec["points"]:
            x = [
                r["accuracy_percent"]
                for r in point["catalogs"]
                if r["accuracy_percent"] is not None
            ]
            draws = (
                np.random.default_rng(1901)
                .choice(x, size=(2000, len(x)), replace=True)
                .mean(axis=1)
            )
            np.testing.assert_allclose(
                [np.mean(x), *np.quantile(draws, [0.025, 0.975])],
                [point["mean_accuracy_percent"], *point["ci95_percent"]],
                atol=1e-9,
            )
    return routing, supply, points, series


def main():
    OUT.mkdir(exist_ok=True)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options")
        chunking.check_primal_dual()
    curves, absolute, maps, table = catalog_data()
    routing, supply, points, series = check_summaries()
    header = ["network"] + [
        f"alpha={a} rho={rho}" for a in (0, 0.5, 1) for rho in ("1/16", "1/4", "1/2")
    ]
    with (OUT / "relative_cgap_percent.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(table)
    for name, *values in table:
        print(
            name,
            *[
                "0"
                if name == "abilene_destination"
                else "<0.001"
                if v < 0.001
                else f"{v:.3f}"
                for v in values
            ],
        )
    jobs = [
        ("Figure_Asymptotic_Demo_Topo", hub_plot.make_figure, ()),
        ("Figure_Asymptotic_Demo_Plot", plots.chunk_plot, ()),
        ("Topo", catalog_plot.topologies, ()),
        ("cp_decompose", catalog_plot.cp, (curves,)),
        ("d_convergence", catalog_plot.convergence, (curves,)),
        ("heatmap", catalog_plot.operating, (maps, routing)),
        ("four_topology_absolute_p_gap", absolute_plot.make_figure, (absolute,)),
        ("abilene_shortest_path_repair_supply", plots.repair_plot, (supply,)),
        ("triangle_total_gap_prediction", plots.triangle_plot, (points,)),
        ("partition_N32_topology", cluster_plot.draw, ()),
        ("partition_accuracy_combined", plots.combined_plot, (series,)),
        (
            "partition_coupling_totalgap_N32",
            plots.coupling_plot,
            (read("coupling.csv"),),
        ),
    ]
    for name, draw, args in jobs:
        with plt.rc_context(
            {
                "font.family": "DejaVu Sans",
                "font.size": 12,
                "pdf.fonttype": 42,
                "axes.labelsize": 12,
                "xtick.labelsize": 10,
                "ytick.labelsize": 10,
            }
        ):
            fig = draw(*args)
            fig.savefig(OUT / (name + ".pdf"), facecolor="white")
            plt.close(fig)
    print(
        f"Checked aggregates and wrote {len(jobs)} figures and the table in {OUT.name}/"
    )


if __name__ == "__main__":
    main()
