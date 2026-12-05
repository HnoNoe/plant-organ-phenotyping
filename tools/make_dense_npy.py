"""fused.ply -> 稠密 npy（scripts/pipeline.py 的 propagate 输入，实测数据无 GT 标签列）。

用法：python tools/make_dense_npy.py --ply <fused.ply> --out dense.npy [--max-points 800000]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from organ_phenotyping.geometry.point_cloud import read_ply  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-points", type=int, default=800000,
                    help="超限随机降采样（固定种子，可复现）")
    args = ap.parse_args()

    d = read_ply(args.ply)
    xyz = np.stack([d["x"], d["y"], d["z"]], axis=1).astype("f4")
    if len(xyz) > args.max_points:
        idx = np.random.RandomState(0).choice(len(xyz), args.max_points, replace=False)
        xyz = xyz[idx]
    np.save(args.out, xyz)
    print(f"saved {args.out}: {len(xyz)} points")


if __name__ == "__main__":
    main()
