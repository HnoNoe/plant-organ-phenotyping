"""fused.ply -> 稠密 npy（scripts/pipeline.py 的 propagate 输入，实测数据无 GT 标签列）。

可选尺子锚点裁剪：读表型阶段的段级 json（单一事实源），以基部锚点为圆心、
--anchor-radius-m 为半径的竖直圆柱内点云才写入 npy——杂草在身份传播前被裁掉。

用法：
  python tools/make_dense_npy.py --ply <fused.ply> --out dense.npy [--max-points 800000]
  python tools/make_dense_npy.py --ply fused.ply --out dense.npy \
      --anchor-json pheno_out/plant01_v1.json --anchor-radius-m 0.25
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from organ_phenotyping.geometry.point_cloud import read_ply  # noqa: E402


def load_anchor(anchor_json: str) -> tuple[list, float] | None:
    """段级 json -> (anchor_xyz 原始单位, scale_m_per_unit)；无锚点返回 None。"""
    with open(anchor_json, encoding="utf-8") as f:
        d = json.load(f)
    anchor = (d.get("ruler") or {}).get("anchor_xyz")
    scale = d.get("scale_m_per_unit")
    if not anchor or not scale:
        return None
    return anchor, float(scale)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-points", type=int, default=800000,
                    help="超限随机降采样（固定种子，可复现）")
    ap.add_argument("--anchor-json", default=None,
                    help="pheno_out/<seg>.json，含尺子锚点与尺度因子")
    ap.add_argument("--anchor-radius-m", type=float, default=0.25)
    args = ap.parse_args()

    d = read_ply(args.ply)
    xyz = np.stack([d["x"], d["y"], d["z"]], axis=1).astype("f8")

    n_raw = len(xyz)
    note = "no anchor crop"
    if args.anchor_json:
        anchor_scale = load_anchor(os.path.expanduser(args.anchor_json))
        if anchor_scale:
            anchor, scale = anchor_scale
            r = args.anchor_radius_m / scale          # 米 -> 原始单位
            z_floor = anchor[2] - 0.02 / scale        # 锚点略下方，留住基部
            m = ((xyz[:, 0] - anchor[0]) ** 2 + (xyz[:, 1] - anchor[1]) ** 2 <= r * r) \
                & (xyz[:, 2] >= z_floor)
            xyz = xyz[m]
            note = f"anchor crop {n_raw}->{len(xyz)} (r={args.anchor_radius_m}m)"
        else:
            note = "anchor-json has no anchor/scale, no crop"
    xyz = xyz.astype("f4")
    if len(xyz) > args.max_points:
        idx = np.random.RandomState(0).choice(len(xyz), args.max_points, replace=False)
        xyz = xyz[idx]
    np.save(args.out, xyz)
    print(f"saved {args.out}: {len(xyz)} points ({note})")


if __name__ == "__main__":
    main()
