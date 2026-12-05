"""单段点云表型分析：绿色掩码 -> 聚株 -> 尺子标定 -> 物理量换算。

流程（与 tools/batch_field_pheno.py 的分株逻辑一致，增加尺子标定与缓存）：
  1. 绿色掩码分离植株与土壤背景，分位数去飞点
  2. 2 cm 俯视网格（>=3 点/格）+ 8 连通域聚株，<20 cm^2 的碎块丢弃
  3. 每株性状：点数、 footprint 面积、质心、P95-P5 株高
  4. 尺子标定（calibration.ruler），通过 QC 门限后换算物理单位
  5. 段级 JSON 缓存（断点续跑）+ summary.csv / plants.csv 全量重写
"""
from __future__ import annotations

import csv
import glob
import json
import os
from dataclasses import dataclass

import numpy as np

from ..calibration.ruler import RulerConfig, calibrate
from ..geometry.point_cloud import read_ply
from ..preprocess.crop import crop_cloud_file


@dataclass
class BatchConfig:
    out_dir: str                      # 结果目录（json/csv/png）
    cell_m: float = 0.02              # 俯视网格边长
    min_cell_pts: int = 3             # 每格最少点数
    min_plant_m2: float = 0.002       # 碎块丢弃门限（20 cm^2）
    min_green: int = 5000             # 绿色点下限（少于视为重建失败）
    ruler: RulerConfig | None = None  # None = 不标定
    max_anchor_dist_m: float = 0.15   # 簇心距锚点多远还算目标株
    anchor_min_support: int = 2       # 锚点最少线支持
    anchor_radius_m: float = 0.25     # 前处理裁剪圆柱半径（米）


def green_mask(r: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (g > r * 1.15) & (g > b * 1.15) & (g > 40)


def segment_name(ply_path: str) -> str:
    """recon_<seg>/dense/fused.ply -> <seg>；其他命名回退为文件名。"""
    parts = ply_path.replace("\\", "/").split("/")
    for i, p in enumerate(parts):
        if p.startswith("recon_") and i + 2 < len(parts):
            return p[len("recon_"):]
    return os.path.splitext(os.path.basename(ply_path))[0]


def analyze(ply_path: str, cfg: BatchConfig, png_path: str | None = None) -> dict | None:
    d = read_ply(ply_path)
    x, y, z = (d["x"].astype("f8"), d["y"].astype("f8"), d["z"].astype("f8"))
    r, g, b = (d["red"].astype("f8"), d["green"].astype("f8"), d["blue"].astype("f8"))
    green = green_mask(r, g, b)
    xs, ys, zs = x[green], y[green], z[green]
    if len(xs) < cfg.min_green:
        return None
    keep = ((xs > np.percentile(xs, 1)) & (xs < np.percentile(xs, 99))
            & (ys > np.percentile(ys, 1)) & (ys < np.percentile(ys, 99))
            & (zs > np.percentile(zs, 0.5)) & (zs < np.percentile(zs, 99.5)))
    xs, ys, zs = xs[keep], ys[keep], zs[keep]

    cell = cfg.cell_m
    x0, y0 = xs.min(), ys.min()
    gx = ((xs - x0) / cell).astype(int)
    gy = ((ys - y0) / cell).astype(int)
    H = np.zeros((gx.max() + 1, gy.max() + 1), dtype=np.int32)
    np.add.at(H, (gx, gy), 1)
    occ = H >= cfg.min_cell_pts
    from scipy import ndimage
    lab, nlab = ndimage.label(occ, structure=np.ones((3, 3)))
    sizes = ndimage.sum(occ, lab, range(1, nlab + 1))
    plants = []
    for i in range(1, nlab + 1):
        if sizes[i - 1] * cell * cell < cfg.min_plant_m2:
            continue
        m = lab[gx, gy] == i
        px, py, pz = xs[m], ys[m], zs[m]
        plants.append(dict(
            n_pts=int(m.sum()),
            area_cm2=round(float(sizes[i - 1]) * cell * cell * 1e4, 1),
            cx=round(float(px.mean()), 3), cy=round(float(py.mean()), 3),
            h_min=round(float(pz.min()), 3), h_max=round(float(pz.max()), 3),
            height=round(float(np.percentile(pz, 95) - np.percentile(pz, 5)), 3)))
    plants.sort(key=lambda p: -p["n_pts"])
    cover = float(occ.sum()) * cell * cell

    if png_path:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        n = len(xs)
        idx = np.random.RandomState(0).choice(n, min(80000, n), replace=False)
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.scatter(xs[idx], ys[idx], s=0.5, c="g", alpha=0.4)
        for p in plants:
            ax.plot(p["cx"], p["cy"], "r+", ms=8)
        ax.set_aspect("equal")
        ax.set_title(f"{segment_name(ply_path)}: {len(plants)} plants")
        ax.set_xlabel("m"); ax.set_ylabel("m")
        fig.tight_layout(); fig.savefig(png_path, dpi=100); plt.close(fig)

    return dict(segment=segment_name(ply_path), green_pts=int(green.sum()),
                kept_pts=len(xs), n_plants=len(plants), cover_m2=round(cover, 2),
                z_range=round(float(zs.max() - zs.min()), 3), plants=plants)


def process(ply_path: str, cfg: BatchConfig) -> dict | None:
    """分析 + 标定 + 缓存。已有缓存则跳过返回 None。"""
    seg = segment_name(ply_path)
    os.makedirs(cfg.out_dir, exist_ok=True)
    cache = os.path.join(cfg.out_dir, f"{seg}.json")
    if os.path.exists(cache):
        try:
            old = json.load(open(cache, encoding="utf-8"))
            if "target_reason" in old and "crop" in old:  # 旧版无锚点/裁剪字段 -> 重算
                return None
        except Exception:
            pass
    print("analyzing", seg, flush=True)
    res = analyze(ply_path, cfg, os.path.join(cfg.out_dir, f"{seg}_top.png"))
    if not res:
        return None
    if cfg.ruler is not None:
        cal = calibrate(ply_path, cfg.ruler)
        res["ruler"] = cal.__dict__
        if cal.qc_pass:
            s = cal.scale_m_per_unit
            res["scale_m_per_unit"] = round(s, 5)
            for p in res["plants"]:
                p["height_cm"] = round(p["height"] * s * 100, 1)
                p["area_cm2_true"] = round(p["area_cm2"] * s * s, 1)
        else:
            res["scale_m_per_unit"] = None
        # 目标株选定：尺子基部锚点最近的簇；失败显式回退 rank1 并留审计痕迹
        anchor = cal.anchor_xyz
        s = res["scale_m_per_unit"]
        res["target_rank"] = 1
        res["target_reason"] = "fallback_rank1"
        if (anchor and s and cal.anchor_support >= cfg.anchor_min_support
                and res["plants"]):
            ax, ay = anchor[0], anchor[1]
            dists = [float(np.hypot(p["cx"] - ax, p["cy"] - ay)) * s
                     for p in res["plants"]]
            k = int(np.argmin(dists))
            res["target_anchor_dist_m"] = round(dists[k], 3)
            if dists[k] <= cfg.max_anchor_dist_m:
                res["target_rank"] = k + 1          # plants 按 n_pts 降序
                res["target_reason"] = "anchor"
                res["plants"][k]["is_target"] = 1
            else:
                res["target_reason"] = "anchor_too_far"
        # 前处理：锚点有效则产出 fused_cropped.ply，下游一律吃裁剪云
        if anchor and s and cal.anchor_support >= cfg.anchor_min_support:
            res["crop"] = crop_cloud_file(ply_path, anchor, s, cfg.anchor_radius_m)
        else:
            res["crop"] = None
    with open(cache, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False)
    return res


def rewrite_csvs(out_dir: str) -> tuple[int, int]:
    """从全部段级 JSON 重写 summary.csv / plants.csv（幂等全量重写）。"""
    rows, pl = [], []
    for jf in sorted(set(glob.glob(os.path.join(out_dir, "*.json")))):
        try:
            res = json.load(open(jf, encoding="utf-8"))
        except Exception:
            continue
        rows.append({k: res.get(k) for k in
                     ("segment", "green_pts", "kept_pts", "n_plants", "cover_m2",
                      "z_range", "scale_m_per_unit")})
        for rank, p in enumerate(res.get("plants", []), 1):
            pl.append(dict(segment=res["segment"], rank=rank, **p))
    with open(os.path.join(out_dir, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["segment", "green_pts", "kept_pts",
                                          "n_plants", "cover_m2", "z_range",
                                          "scale_m_per_unit"])
        w.writeheader(); w.writerows(rows)
    pf = ["segment", "rank", "n_pts", "area_cm2", "cx", "cy", "h_min", "h_max",
          "height", "height_cm", "area_cm2_true"]
    with open(os.path.join(out_dir, "plants.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=pf, extrasaction="ignore")
        w.writeheader(); w.writerows(pl)
    return len(rows), len(pl)
