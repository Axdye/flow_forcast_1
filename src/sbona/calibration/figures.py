"""Publication plots. Data provenance is retained beside every exported figure."""

import csv

import numpy as np

COLORS = {
    "horizon": "#777777",
    "node": "#4477AA",
    "audit": "#228833",
    "validation_wis_guarded": "#AA3377",
    "node_horizon": "#228833",
    "raw_node_horizon": "#EE7733",
    "node_horizon_guarded": "#228833",
}
LABELS = {
    "horizon": "Horizon",
    "node": "Node",
    "audit": "Audit",
    "validation_wis_guarded": "WIS selection + guards",
    "node_horizon": "Node × Horizon",
    "raw_node_horizon": "Raw residuals",
    "node_horizon_guarded": "Joint + guards",
}


def setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 220,
        }
    )
    return plt


def save(fig, path):
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def plot_exports(folder, output):
    plt = setup()
    output.mkdir(parents=True, exist_ok=False)
    folders = (
        [folder]
        if (folder / "node_picp90.csv").exists()
        else [
            folder / name
            for name in ("dev", "test")
            if (folder / name / "node_picp90.csv").exists()
        ]
    )
    if not folders:
        raise ValueError("no node/daily/sensitivity CSVs in input")
    node, daily, sweep = [], [], []
    for directory in folders:
        rows = read(directory / "node_picp90.csv")
        segment = rows[0]["segment"]
        node.extend(rows)
        daily.extend(read(directory / "daily_picp90_width.csv"))
        sweep.extend(
            {**row, "segment": segment} for row in read(directory / "min_count_sensitivity.csv")
        )
    methods = list(dict.fromkeys(r["method"] for r in node))
    segments = list(dict.fromkeys(r["segment"] for r in node))
    fig, axes = plt.subplots(1, len(segments), figsize=(5.4 * len(segments), 3.7), squeeze=False)
    for ax, segment in zip(axes[0], segments, strict=True):
        for method in methods:
            values = np.sort(
                [
                    float(r["picp90"])
                    for r in node
                    if r["method"] == method and r["segment"] == segment and r["picp90"] != ""
                ]
            )
            if not len(values):
                continue
            ax.step(
                values,
                np.arange(1, len(values) + 1) / len(values),
                where="post",
                label=LABELS.get(method, method),
                color=COLORS.get(method),
            )
        ax.axvline(0.9, color="black", ls="--", lw=1, label="Nominal 90%")
        ax.set(
            xlabel="Node PICP90",
            ylabel="Fraction of nodes",
            ylim=(0, 1.02),
            xlim=(0, 1),
            title=segment,
        )
        ax.grid(alpha=0.15)
        ax.legend(fontsize=8, loc="upper left")
    save(fig, output / "node_picp90_ecdf")
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True)
    for segment in segments:
        for method in methods:
            subset = [r for r in daily if r["method"] == method and r["segment"] == segment]
            if not subset:
                continue
            days = [int(r["relative_day"]) for r in subset]
            style = "--" if segment == "dev" else "-"
            label = LABELS.get(method, method) + " (" + segment + ")"
            axes[0].plot(
                days,
                [float(r["picp90"]) for r in subset],
                marker="o",
                ms=3,
                ls=style,
                label=label,
                color=COLORS.get(method),
            )
            axes[1].plot(
                days,
                [float(r["mpiw90"]) for r in subset],
                marker="o",
                ms=3,
                ls=style,
                color=COLORS.get(method),
            )
    axes[0].axhline(0.9, color="black", ls=":", lw=1)
    axes[0].set(ylabel="Daily PICP90", ylim=(0, 1.03))
    axes[1].set(ylabel="Daily MPIW90", xlabel="Relative target day (5-minute data)")
    axes[0].legend(fontsize=7, ncol=2)
    for ax in axes:
        ax.grid(alpha=0.15)
    save(fig, output / "daily_picp90_width")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    for i, segment in enumerate(segments):
        subset = [r for r in sweep if r["segment"] == segment]
        minimum = [int(r["min_count"]) for r in subset]
        color = [COLORS["node"], COLORS["audit"]][i % 2]
        axes[0].plot(minimum, [float(r["wis"]) for r in subset], "-o", color=color, label=segment)
        axes[1].plot(
            minimum, [float(r["picp90"]) for r in subset], "-o", color=color, label=segment
        )
    axes[1].axhline(0.9, color="black", ls="--", lw=1)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("Minimum cell count")
        ax.grid(alpha=0.15)
        ax.legend()
    axes[0].set_ylabel("WIS")
    axes[1].set_ylabel("PICP90")
    save(fig, output / "min_count_sensitivity")
    plt.close(fig)
    (output / "PROVENANCE.txt").write_text(
        "Inputs are prediction-cache-derived CSVs in "
        + str(folder.resolve())
        + "\nNo node/day distributions inferred from report aggregates.\n"
    )


def plot_report(rows, output):
    plt = setup()
    configs = list(
        dict.fromkeys(
            (r["dataset"], r["backbone"])
            for r in rows
            if r["segment"] == "test" and r["dictionary"] == "learned" and r["group"] == "matrix"
        )
    )
    lookup = {
        (r["dataset"], r["backbone"], r["method"]): r
        for r in rows
        if r["segment"] == "test" and r["dictionary"] == "learned" and r["group"] == "matrix"
    }
    fig, axes = plt.subplots(1, 3, figsize=(13.3, 3.9))
    x = np.arange(len(configs))
    names = ["horizon", "node", "audit"]
    for ax, metric, title in zip(
        axes, ("crps", "wis", "mpiw90"), ("CRPS ↓", "WIS ↓", "MPIW90 ↓"), strict=True
    ):
        for j, method in enumerate(names):
            ax.bar(
                x + (j - 1) * 0.25,
                [lookup[(*config, method)][metric] for config in configs],
                width=0.23,
                color=COLORS[method],
                label=LABELS[method],
            )
        ax.set_xticks(
            x,
            [
                d + "\n" + {"staeformer": "STAE", "graph_wavenet": "GWNet", "stid": "STID"}[b]
                for d, b in configs
            ],
            fontsize=8,
        )
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.15)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, 0.95))
    fig.suptitle("Reported test results · seed 11 · rounded source values", y=1.01, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    save(fig, output / "reported_test_scores")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for ax, metric, title in zip(
        axes,
        ("node_gap90", "worst10_90"),
        ("Mean node coverage gap ↓", "Worst 10% node PICP90 ↑"),
        strict=True,
    ):
        for j, method in enumerate(names):
            ax.bar(
                x + (j - 1) * 0.25,
                [lookup[(*config, method)][metric] for config in configs],
                width=0.23,
                color=COLORS[method],
                label=LABELS[method],
            )
        ax.set_xticks(
            x,
            [
                d + "\n" + {"staeformer": "STAE", "graph_wavenet": "GWNet", "stid": "STID"}[b]
                for d, b in configs
            ],
            fontsize=8,
        )
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.15)
        ax.set_axisbelow(True)
    axes[1].axhline(0.9, color="black", ls="--", lw=0.8)
    axes[0].legend(fontsize=8)
    fig.suptitle(
        "Reported node-level aggregates · individual-node distributions unavailable",
        y=1.04,
        fontsize=10,
    )
    fig.tight_layout()
    save(fig, output / "reported_node_coverage_aggregates")
    plt.close(fig)
