"""器官级标签渲染：把 propagate/postprocess 后的标签点云画成 PNG（俯视+侧视）。

用法：python tools/render_labels.py --points dense.npy --labels labels.npy \
          --out organ_cloud.png [--max-points 300000]
labels.npy 由 scripts/pipeline.py 的产物生成（--save-labels 时写入 outputs/<name>/）。
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load(path: str, key: str) -> np.ndarray:
    d = np.load(path)
    if isinstance(d, np.lib.npyio.NpzFile):
        return d[key]
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cloud", required=True,
                    help="labeled_cloud.npz（含 points/labels）或分开的 .npy")
    ap.add_argument("--labels", default=None, help="labels.npy（cloud 为 points 数组时用）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-points", type=int, default=300000)
    args = ap.parse_args()

    pts = np.asarray(_load(args.cloud, "points"))[:, :3]
    labels = np.asarray(_load(args.labels, "labels") if args.labels
                        else _load(args.cloud, "labels"))
    assert len(pts) == len(labels)
    n = len(pts)
    if n > args.max_points:
        idx = np.random.RandomState(0).choice(n, args.max_points, replace=False)
        pts, labels = pts[idx], labels[idx]

    rng = np.random.RandomState(7)
    ids = sorted(set(labels.tolist()) - {-1})
    colors = {i: rng.rand(3) for i in ids}
    colors[-1] = np.array([0.85, 0.85, 0.85])
    rgb = np.array([colors[l] for l in labels])

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    for ax, (a, b), title in ((axes[0], (0, 1), "top (x-y)"),
                              (axes[1], (0, 2), "side (x-z)")):
        ax.scatter(pts[:, a], pts[:, b], s=0.5, c=rgb, alpha=0.7)
        ax.set_aspect("equal"); ax.set_title(f"{title}, {len(ids)} organs")
        ax.set_xlabel("m"); ax.set_ylabel("m")
    ax_leg = axes[1]
    for i in ids:
        ax_leg.scatter([], [], c=[colors[i]], label=f"organ {i}")
    ax_leg.legend(fontsize=7, loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(args.out, dpi=140)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
