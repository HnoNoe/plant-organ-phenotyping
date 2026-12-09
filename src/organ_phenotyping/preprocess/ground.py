"""地面/盆土剥离：锚点圆柱裁剪之后、下游一切环节之前（流程化，非一次性脚本）。

数据流中的位置：

  fused.ply -> crop.anchor_cylinder_mask（圆柱裁掉杂草/邻株）
            -> [本模块] fused_clean.ply + fused_clean.meta.json（含 up 向量）
            -> make_dense_npy -> 器官管线 / 查看器 / 数据集导出

原理：RANSAC 平面拟合。地面/桌面/盆土表面是场景里最大的近水平面；
拟合出的法向量即竖直方向（重力），内簇 + 平面以下 margin 一并删除。
下游任何环节不再重复实现地面剥离逻辑。
"""
from __future__ import annotations

import json
import os

import numpy as np

from ..geometry.point_cloud import read_ply, write_ply

RANSAC_ITERS = 1000
SUBSAMPLE = 80000
BOTTOM_FRAC_MIN = 0.85      # 平面至少要在 85% 点云的"下方"才算地面
MARGIN_M_DEFAULT = 0.015    # 平面以下再削掉的厚度（留住基部）


def ground_plane(xyz: np.ndarray, iters: int = RANSAC_ITERS, seed: int = 0):
    """RANSAC 地面平面。返回 (n, centroid, info) 或 None。

    n: 单位法向量，方向保证 >= BOTTOM_FRAC_MIN 的点在其正侧；
    centroid: 平面上一点；info: 内点数/阈值等统计。
    """
    rng = np.random.RandomState(seed)
    P = xyz if len(xyz) <= SUBSAMPLE else xyz[rng.choice(len(xyz), SUBSAMPLE, replace=False)]
    diag = float(np.linalg.norm(P.max(0) - P.min(0)))
    if diag <= 0:
        return None
    thr = diag * 0.008
    cands = []           # [(inl, n, c)]，保留法向互异的前若干个
    for _ in range(iters):
        i, j, k = rng.randint(0, len(P), 3)
        v1, v2 = P[j] - P[i], P[k] - P[i]
        nrm = np.cross(v1, v2)
        ln = np.linalg.norm(nrm)
        if ln < 1e-12:
            continue
        n = nrm / ln
        inl = int((np.abs((P - P[i]) @ n) < thr).sum())
        if inl < len(P) * 0.05:
            continue
        # 与已有候选法向太接近的只更新更优内点数
        dup = False
        for idx, (e_in, e_n, e_c) in enumerate(cands):
            if abs(float(n @ e_n)) > 0.95:
                dup = True
                if inl > e_in:
                    cands[idx] = (inl, n, P[i])
                break
        if not dup:
            cands.append((inl, n, P[i]))
            cands.sort(key=lambda t: -t[0])
            del cands[8:]
    # 选优：内点数多 AND 平面在点云底部（两个方向取"多数在上方"的朝向）
    best = None          # (score, n, c, frac_above)
    for inl, n, c in cands:
        f = float(((xyz - c) @ n > 0).mean())
        if f < 0.5:
            n, f = -n, 1.0 - f
        if f < BOTTOM_FRAC_MIN:
            continue
        score = inl * f
        if best is None or score > best[0]:
            best = (score, n, c, f)
    if best is None:
        return None
    _score, n, c, frac_above = best
    # PCA 精化
    d = np.abs((P - c) @ n)
    Q = P[d < thr * 2]
    if len(Q) >= 100:
        _w, V = np.linalg.eigh(np.cov((Q - Q.mean(0)).T))
        nn = V[:, 0]
        if ((xyz - Q.mean(0)) @ nn > 0).mean() >= 0.5:
            n, c = nn, Q.mean(0)
    return n, c, {"inliers": int(_score / frac_above), "thr": thr, "frac_above": frac_above}


def ground_mask(xyz: np.ndarray, n, c, thr_extra: float = 2.0,
                margin_m: float = MARGIN_M_DEFAULT,
                scale_m_per_unit: float | None = None):
    """要删除的点（地面内簇 + 平面以下 margin）。返回布尔掩码。"""
    thr = float(np.linalg.norm(xyz.max(0) - xyz.min(0))) * 0.008 * thr_extra
    margin = margin_m / scale_m_per_unit if scale_m_per_unit else thr
    d = (xyz - c) @ n
    return (np.abs(d) < thr) | (d < -margin)


def clean_cloud_file(ply_path: str, out_path: str | None = None,
                     meta_path: str | None = None,
                     scale_m_per_unit: float | None = None) -> dict | None:
    """fused*.ply -> fused_clean.ply（去地面）+ meta json（up 向量等）。

    返回统计 dict；地面拟合失败返回 None（不产出文件，由调用方决定回退）。
    """
    d = read_ply(ply_path)
    xyz = np.stack([d["x"], d["y"], d["z"]], axis=1).astype("f8")
    gp = ground_plane(xyz)
    if gp is None:
        return None
    n, c, info = gp
    rm = ground_mask(xyz, n, c, scale_m_per_unit=scale_m_per_unit)
    keep = ~rm
    if keep.sum() < 1000:
        return None
    out_path = out_path or ply_path.replace(".ply", "_clean.ply")
    meta_path = meta_path or out_path.replace(".ply", ".meta.json")
    dt = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if "red" in d.dtype.names:
        dt += [("red", "|u1"), ("green", "|u1"), ("blue", "|u1")]
    arr = np.empty(int(keep.sum()), dtype=dt)
    for k in ("x", "y", "z"):
        arr[k] = xyz[keep, "xyz".index(k)]
    if "red" in d.dtype.names:
        arr["red"] = d["red"][keep]; arr["green"] = d["green"][keep]
        arr["blue"] = d["blue"][keep]
    write_ply(out_path, arr)
    meta = {
        "up": [float(v) for v in n],
        "ground_point": [float(v) for v in c],
        "scale_m_per_unit": scale_m_per_unit,
        **info,
        "n_in": int(len(xyz)),
        "n_out": int(keep.sum()),
        "n_ground_removed": int(rm.sum()),
        "src": os.path.basename(ply_path),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta
