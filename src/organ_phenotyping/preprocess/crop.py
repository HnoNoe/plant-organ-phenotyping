"""尺子锚点圆柱裁剪：重建融合后第一步，只留中心植株。

数据流中的位置（流程化前处理，不是一次性脚本）：

  视频 -> COLMAP -> fused.ply -> [本模块] -> fused_cropped.ply -> 一切下游
                                                    （株级分割复检 / 器官级管线 /
                                                     查看器 / 数据集导出）

锚点来自标定模块的共识交点（calibration.ruler.RulerResult.anchor_xyz），
裁剪准则与 tools/make_dense_npy.py 一致：锚点上方半径 r 的竖直圆柱，
底面在锚点下方 2 cm（留住基部）。下游任何环节不再重复实现裁剪逻辑。
"""
from __future__ import annotations

import os

import numpy as np

from ..geometry.point_cloud import read_ply, write_ply

Z_FLOOR_MARGIN_M = 0.02   # 圆柱底面低于锚点的高度（留住基部）


def anchor_cylinder_mask(xyz: np.ndarray, anchor, scale_m_per_unit: float,
                         radius_m: float) -> np.ndarray:
    """锚点圆柱布尔掩码。xyz 原始单位；anchor 原始单位；scale 米/单位。"""
    a = np.asarray(anchor, dtype="f8")
    r = radius_m / scale_m_per_unit
    z_floor = a[2] - Z_FLOOR_MARGIN_M / scale_m_per_unit
    return (((xyz[:, 0] - a[0]) ** 2 + (xyz[:, 1] - a[1]) ** 2 <= r * r)
            & (xyz[:, 2] >= z_floor))


def crop_cloud_file(ply_path: str, anchor, scale_m_per_unit: float,
                    radius_m: float,
                    out_path: str | None = None) -> dict | None:
    """fused.ply -> 锚点圆柱裁剪的 fused_cropped.ply（含 RGB）。

    返回裁剪统计 dict；锚点/尺度非法返回 None（不产出文件，由调用方决定回退）。
    """
    if not anchor or not scale_m_per_unit or scale_m_per_unit <= 0:
        return None
    d = read_ply(ply_path)
    xyz = np.stack([d["x"], d["y"], d["z"]], axis=1).astype("f8")
    m = anchor_cylinder_mask(xyz, anchor, scale_m_per_unit, radius_m)
    out = d[m]
    if out_path is None:
        root, ext = os.path.splitext(ply_path)
        out_path = root + "_cropped" + ext
    write_ply(out_path, out)
    return dict(file=os.path.basename(out_path), radius_m=radius_m,
                n_in=int(len(d)), n_out=int(len(out)))
