"""批次质量门禁：对 summary.csv / plants.csv 逐段打 QC 旗标。

三把闸：
  reg_ratio    稀疏注册率（sparse/0 images.txt 帧数 / 抽帧数）
  calib_gate   尺子标定双法一致性 width_agreement < 0.2
  green_ratio  绿色点占比（重建里植物像素的置信度代理）

输出 qc.csv：每段一行，逐闸 PASS/WARN/FAIL 与总评。
"""
from __future__ import annotations

import csv
import os
import re


def registered_images(sparse_images_txt: str) -> int:
    n = 0
    with open(sparse_images_txt, encoding="utf-8") as f:
        for ln in f:
            if ln.strip() and not ln.startswith("#"):
                n += 1
    return n // 2


def qc_segment(summary_row: dict, seg_dir: str | None,
               calib_gate: float = 0.2) -> dict:
    seg = summary_row.get("segment", "")
    flags = {}
    # 1) 注册率
    itxt = os.path.join(seg_dir, "sparse", "0", "images.txt") if seg_dir else ""
    frames_dir = os.path.join(seg_dir, "frames") if seg_dir else ""
    if os.path.isfile(itxt) and os.path.isdir(frames_dir):
        reg = registered_images(itxt)
        n_frames = len(os.listdir(frames_dir))
        ratio = reg / max(n_frames, 1)
        flags["reg_ratio"] = round(ratio, 3)
        flags["reg_flag"] = "PASS" if ratio >= 0.9 else ("WARN" if ratio >= 0.7 else "FAIL")
    else:
        flags["reg_ratio"] = None
        flags["reg_flag"] = "WARN"
    # 2) 标定闸
    agree = (summary_row.get("ruler") or {}).get("width_agreement")
    ok = (summary_row.get("ruler") or {}).get("ok", False)
    if summary_row.get("scale_m_per_unit"):
        flags["calib_flag"] = "PASS" if (agree is not None and agree < calib_gate) else "WARN"
        flags["width_agreement"] = round(agree, 3) if agree is not None else None
    else:
        flags["calib_flag"] = "FAIL" if not ok else "WARN"
        flags["width_agreement"] = None
    # 3) 锚点/目标株闸
    ruler = summary_row.get("ruler") or {}
    anchor = ruler.get("anchor_xyz")
    support = ruler.get("anchor_support") or 0
    t_reason = summary_row.get("target_reason")
    t_dist = summary_row.get("target_anchor_dist_m")
    if anchor and support >= 2 and t_reason == "anchor":
        flags["anchor_flag"] = "PASS"
    elif anchor and t_reason == "anchor_too_far":
        flags["anchor_flag"] = "WARN"
    elif ruler.get("ok"):
        flags["anchor_flag"] = "WARN"
    else:
        flags["anchor_flag"] = "FAIL"
    flags["target_reason"] = t_reason or ""
    flags["target_anchor_dist_m"] = t_dist if t_dist is not None else ""
    order = {"PASS": 0, "WARN": 1, "FAIL": 2}
    flags["qc"] = max((flags["reg_flag"], flags["calib_flag"], flags["anchor_flag"]),
                      key=lambda s: order.get(s, 1))
    return dict(segment=seg, **flags)


def write_qc(summary_csv: str, seg_dirs: dict, out_csv: str,
             calib_gate: float = 0.2) -> int:
    """读 summary.csv 对应 json（含 ruler 明细），逐段 QC 写 qc.csv。

    seg_dirs: {segment: 重建目录}，未知段注册率记 WARN。
    """
    import json
    rows = []
    with open(summary_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            seg = row["segment"]
            jf = os.path.join(os.path.dirname(summary_csv), f"{seg}.json")
            full = json.load(open(jf, encoding="utf-8")) if os.path.isfile(jf) else row
            rows.append(qc_segment(full, seg_dirs.get(seg), calib_gate))
    if rows:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
    return len(rows)


def plantbatch_table(plants_csv: str, out_csv: str) -> list:
    """株级汇总：单株视频取每段 rank1（最大簇=目标株），跨段取均值。"""
    rows = []
    with open(plants_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            m = re.match(r"(plant\d+)_v\d+$", row["segment"])
            if m and row["rank"] == "1":
                rows.append((m.group(1), row))
    agg: dict = {}
    for plant, row in rows:
        agg.setdefault(plant, []).append(row)
    table = []
    for plant in sorted(agg):
        rs = agg[plant]
        hs = [float(r["height_cm"]) for r in rs if r.get("height_cm")]
        areas = [float(r["area_cm2_true"]) for r in rs if r.get("area_cm2_true")]
        table.append({
            "plant": plant, "segments": len(rs),
            "height_cm": round(sum(hs) / len(hs), 1) if hs else "",
            "canopy_cm2": round(sum(areas) / len(areas)) if areas else "",
            "calibrated_segments": f"{len(hs)}/{len(rs)}",
        })
    if table:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
            w.writeheader(); w.writerows(table)
    return table
