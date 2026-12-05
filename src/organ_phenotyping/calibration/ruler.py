"""尺子标定：场景内橙色木折尺的解析几何测尺法。

场景约定（田间批次）：植株基部交叉摆放 3 把橙色木折尺。
管线：橙色掩码 -> 分位数去飞点 -> 最小二乘平面投影 2D
      -> 顺序 RANSAC 提线 -> 双法标定（宽度法为主，长度法校验）。

宽度法对遮挡不敏感（各尺宽度一致），length 法要求最长线可见全长；
width_agreement 为两法相对偏差，是标定质量的核心 QC 指标。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..geometry.point_cloud import read_ply


@dataclass
class RulerConfig:
    ruler_length_m: float = 1.0     # 单把折尺拉直全长
    ruler_width_m: float = 0.023    # 尺面宽度
    min_orange: int = 200           # 橙色点下限
    max_points: int = 6000          # 拟合下采样上限
    n_lines: int = 5                # RANSAC 顺序提线数
    ransac_iter: int = 300
    tol_ratio: float = 0.02         # 线内距阈值 = 场景范围 * 此比例
    min_inlier: int = 40
    agreement_gate: float = 0.2     # 双法一致性质检门限（相对偏差）


@dataclass
class RulerResult:
    ok: bool
    reason: str = ""
    n_orange: int = 0
    scale_m_per_unit: float | None = None
    scale_width: float | None = None
    scale_extent: float | None = None
    width_agreement: float | None = None   # 双法相对偏差；None = 无法交叉验证
    n_lines: int = 0
    lines: list = field(default_factory=list)
    plane_normal: list | None = None
    anchor_xyz: list | None = None     # 基部锚点（3D，原始单位），None = 无共识
    anchor_support: int = 0            # 支持锚点的尺线数
    anchor_spread: float | None = None # 支持线到锚点的距离中位数

    @property
    def qc_pass(self) -> bool:
        return (self.ok and self.width_agreement is not None
                and self.width_agreement < 0.2)


def orange_mask(r: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
    """亮橙色木折尺：高饱和、r>>b、g 明显高于 b；泥土暗黄被 g-b>40 排除。"""
    return (r > 150) & (r - b > 80) & (g - b > 40) & (r > g + 15) & (g > b + 10)


def fit_plane(points: np.ndarray):
    """最小二乘拟合平面，返回 (origin, base_u, base_v, normal)。"""
    c = points.mean(axis=0)
    _, _, vh = np.linalg.svd(points - c)
    normal = vh[2]
    u = vh[0]
    v = np.cross(normal, u)
    return c, u, v, normal


def ransac_lines(pts2d: np.ndarray, cfg: RulerConfig, rng=None) -> list:
    """从 2D 点顺序提取直线，返回 [dict(dir/extent/width/n_inlier), ...]。"""
    rng = rng or np.random.RandomState(0)
    remaining = np.arange(len(pts2d))
    extent_all = np.linalg.norm(pts2d.max(axis=0) - pts2d.min(axis=0))
    tol = max(extent_all * cfg.tol_ratio, 1e-6)
    lines = []
    for _ in range(cfg.n_lines):
        if len(remaining) < cfg.min_inlier:
            break
        P = pts2d[remaining]
        best_inl, best_dir, best_p0 = None, None, None
        for _ in range(cfg.ransac_iter):
            i, j = rng.choice(len(P), 2, replace=False)
            d = P[j] - P[i]
            L = np.hypot(d[0], d[1])
            if L < 1e-9:
                continue
            d = d / L
            dist = np.abs(-(P[:, 0] - P[i, 0]) * d[1] + (P[:, 1] - P[i, 1]) * d[0])
            inl = dist < tol
            if best_inl is None or inl.sum() > best_inl.sum():
                best_inl, best_dir, best_p0 = inl, d, P[i]
        if best_inl is None or best_inl.sum() < cfg.min_inlier:
            break
        idx = remaining[best_inl]
        rel = pts2d[idx] - best_p0
        t = rel @ best_dir
        extent = float(t.max() - t.min())
        width = float(np.abs(-rel[:, 0] * best_dir[1] + rel[:, 1] * best_dir[0]).max())
        if extent < 4 * max(width, tol):   # 排除点状/块状伪线
            remaining = np.setdiff1d(remaining, idx[:1])
            continue
        lines.append(dict(dir=best_dir.tolist(), p0=best_p0.tolist(),
                          extent=round(extent, 4),
                          width=round(width, 4), n_inlier=int(len(idx))))
        remaining = np.setdiff1d(remaining, idx)
    return lines


def _cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def consensus_anchor(lines: list, tol_ratio: float = 0.03,
                     min_support: int = 2):
    """尺子线共识交点（植株基部锚点）。

    田间约定 3 把尺在基部交叉：两两求交后找"被最多线支持的点"。
    返回 dict(anchor2d, support, spread_median) 或 None（线不足/无共识）。
    tol = 场景范围 * tol_ratio；spread = 支持线到锚点的距离中位数。
    """
    cand = []
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            di = np.asarray(lines[i]["dir"])
            dj = np.asarray(lines[j]["dir"])
            denom = _cross2(di, dj)
            if abs(denom) < 1e-6:      # 近平行：同一把尺的两条边之类，跳过
                continue
            t = _cross2(np.asarray(lines[j]["p0"]) - np.asarray(lines[i]["p0"]), dj) / denom
            if abs(t) > 3 * lines[i]["extent"]:   # 交点落在尺外太远，伪交
                continue
            cand.append(np.asarray(lines[i]["p0"]) + t * di)
    if not cand:
        return None
    cand = np.array(cand)
    extent_all = max(l["extent"] for l in lines)
    tol = max(extent_all * tol_ratio, 1e-6)

    best = None
    for c in cand:
        d = np.abs(_cross2(np.array([l["p0"] for l in lines]) - c,
                           np.array([l["dir"] for l in lines]))) \
            / np.array([max(np.hypot(*l["dir"]), 1e-9) for l in lines])
        support = int((d < tol).sum())
        if best is None or support > best[0]:
            best = (support, c.copy(), d)
    support, _, d = best
    if support < min_support:
        return None
    inl = np.where(d < tol)[0]
    # 最小二乘重估：最小化 Σ((x-p_k)·n_k)^2，n_k 为线单位法向
    A = np.zeros((2, 2))
    b = np.zeros(2)
    for k in inl:
        n = np.array([-lines[k]["dir"][1], lines[k]["dir"][0]])
        A += np.outer(n, n)
        b += np.dot(np.asarray(lines[k]["p0"]), n) * n
    anchor2d = np.linalg.solve(A, b)
    dinl = np.abs(_cross2(np.array([lines[k]["p0"] for k in inl]) - anchor2d,
                          np.array([lines[k]["dir"] for k in inl])))
    return dict(anchor2d=anchor2d.tolist(), support=int(len(inl)),
                spread=float(np.median(dinl)))


def calibrate_cloud(xyz: np.ndarray, cfg: RulerConfig) -> RulerResult:
    """对已是尺子候选的 3D 点做标定（calibrate 的点云入口）。"""
    pts = np.asarray(xyz, dtype="f8")
    if len(pts) < cfg.min_orange:
        return RulerResult(ok=False, reason="orange points too few",
                           n_orange=int(len(pts)))
    keep = np.ones(len(pts), bool)
    for k in range(3):
        lo, hi = np.percentile(pts[:, k], [1, 99])
        keep &= (pts[:, k] >= lo) & (pts[:, k] <= hi)
    pts = pts[keep]
    if len(pts) < cfg.min_orange:
        return RulerResult(ok=False, reason="orange points too few after filter",
                           n_orange=int(len(pts)))
    n_orange = int(len(pts))
    if n_orange > cfg.max_points:
        sel = np.random.RandomState(0).choice(n_orange, cfg.max_points, replace=False)
        pts = pts[sel]

    c, u, v, n_ = fit_plane(pts)
    pts2d = np.stack([(pts - c) @ u, (pts - c) @ v], axis=1)
    lines = ransac_lines(pts2d, cfg)
    if not lines:
        return RulerResult(ok=False, reason="no line found", n_orange=n_orange)

    for L in lines:
        L["scale_extent"] = round(cfg.ruler_length_m / L["extent"], 6)
    widths = np.array([L["width"] for L in lines if L["n_inlier"] >= 300])
    longest = max(lines, key=lambda L: L["extent"])
    scale_width = float(cfg.ruler_width_m / np.median(widths)) if len(widths) else None
    scale_extent = float(longest["scale_extent"])
    if scale_width:
        agree = float(abs(scale_width - scale_extent) / np.mean([scale_width, scale_extent]))
    else:
        agree = None
    anchor = consensus_anchor(lines, tol_ratio=cfg.tol_ratio)
    anchor_xyz = None
    if anchor:
        a = np.asarray(anchor["anchor2d"])
        anchor_xyz = (c + a[0] * u + a[1] * v).tolist()
    return RulerResult(
        ok=True, n_orange=n_orange, n_lines=len(lines), lines=lines,
        scale_m_per_unit=scale_width or scale_extent,
        scale_width=scale_width, scale_extent=scale_extent,
        width_agreement=agree, plane_normal=[round(float(v), 4) for v in n_],
        anchor_xyz=[round(float(v), 4) for v in anchor_xyz] if anchor_xyz else None,
        anchor_support=anchor["support"] if anchor else 0,
        anchor_spread=anchor["spread"] if anchor else None,
    )


def calibrate(ply_path: str, cfg: RulerConfig | None = None) -> RulerResult:
    """从 fused.ply 全量标定入口：橙色掩码 -> calibrate_cloud。"""
    cfg = cfg or RulerConfig()
    d = read_ply(ply_path)
    r = d["red"].astype("f8")
    g = d["green"].astype("f8")
    b = d["blue"].astype("f8")
    m = orange_mask(r, g, b)
    xyz = np.stack([d["x"][m], d["y"][m], d["z"][m]], axis=1)
    return calibrate_cloud(xyz, cfg)
