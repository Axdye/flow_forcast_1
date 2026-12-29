"""Plot only tabulated report aggregates. No node/day distributions are invented."""

import argparse
import re
from pathlib import Path

from sbona.calibration.figures import plot_report
from sbona.calibration.forensics import write_csv


def extract(text):
    rows = []
    for match in re.finditer(r"^### (.+)\n([\s\S]*?)(?=^### |^## |\Z)", text, re.M):
        title, body = match.groups()
        parts = title.split(" · ")
        if len(parts) < 4:
            continue
        dataset, backbone, dictionary = parts[:3]
        segment = "test" if ("外层测试集" in title or "（test）" in title) else "dev"
        for line in body.splitlines():
            values = [v.strip().replace("**", "") for v in line.strip("|").split("|")]
            if len(values) != 8:
                continue
            try:
                crps, wis = float(values[1]), float(values[2])
                picp = list(map(float, values[3].split("/")))
                width, winkler, gap, worst = map(float, values[4:])
            except ValueError:
                continue
            method = "audit" if values[0] == "audit（本文）" else values[0]
            rows.append(
                dict(
                    dataset=dataset,
                    backbone=backbone,
                    dictionary=dictionary,
                    segment=segment,
                    group="external" if "外部基线" in title else "matrix",
                    method=method,
                    crps=crps,
                    wis=wis,
                    picp50=picp[0],
                    picp80=picp[1],
                    picp90=picp[2],
                    picp95=picp[3],
                    mpiw90=width,
                    winkler90=winkler,
                    node_gap90=gap,
                    worst10_90=worst,
                    rounded_source=True,
                )
            )
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if args.output.exists():
        p.error("choose fresh output")
    rows = extract(args.report.read_text())
    if not rows:
        raise ValueError("no result tables parsed")
    args.output.mkdir(parents=True)
    write_csv(args.output / "report_values_rounded.csv", rows)
    plot_report(rows, args.output)
    (args.output / "PROVENANCE.txt").write_text(
        "Source "
        + str(args.report.resolve())
        + "\nValues are rounded report values. No significance, per-node distribution or daily data inferred.\n"
    )


if __name__ == "__main__":
    main()
