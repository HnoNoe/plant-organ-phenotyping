"""株级汇总：plants.csv -> 每株一行 + 株型散点图。

单株编号批次（plantNN_vM）约定：每段 rank1（最大连通簇）即目标株；
同一株多段跨视角取均值作为株级表型，同时保留每段可标定比例。
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from organ_phenotyping.quality.qc import plantbatch_table  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("plants_csv")
    ap.add_argument("--out-csv", default="plantbatch_summary.csv")
    ap.add_argument("--out-png", default="plantbatch_scatter.png")
    args = ap.parse_args()

    table = plantbatch_table(args.plants_csv, args.out_csv)
    n_cal = sum(1 for t in table if t["height_cm"] != "")
    print(f"plants: {len(table)}, with ruler scale: {n_cal}")

    xs = [t["height_cm"] for t in table if t["height_cm"] != ""]
    ys = [t["canopy_cm2"] for t in table if t["height_cm"] != ""]
    ns = [t["plant"] for t in table if t["height_cm"] != ""]
    if xs:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.scatter(xs, ys, s=70, c=range(len(xs)), cmap="viridis")
        for x, y, n in zip(xs, ys, ns):
            ax.annotate(n.replace("plant", ""), (x, y), fontsize=8, alpha=0.75)
        ax.set_xlabel("plant height (cm)")
        ax.set_ylabel("canopy area (cm^2)")
        ax.set_title("plantbatch: target plant (rank1) height vs canopy")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(args.out_png, dpi=150)
        print(f"saved {args.out_png}")


if __name__ == "__main__":
    main()
