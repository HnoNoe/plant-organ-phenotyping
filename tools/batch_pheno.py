"""批量表型守护：对重建结果目录轮询分析（断点缓存 + CSV 重写 + QC）。

用法：
  python tools/batch_pheno.py --config configs/plantbatch.toml --once   # 跑一轮
  python tools/batch_pheno.py --config configs/plantbatch.toml --watch  # 循环守护

重建侧（视频 -> fused.ply）由 tools/run_batch_recon.py 负责，本工具只管
fused.ply 之后的表型分析与质量报告，两者通过 recon 目录解耦。
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib

from organ_phenotyping.batch import BatchConfig, process, rewrite_csvs
from organ_phenotyping.calibration import RulerConfig
from organ_phenotyping.quality.qc import write_qc


def load_config(path: str) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def run_once(cfg: dict) -> None:
    pc = cfg.get("pheno", {})
    rc = cfg.get("ruler", {})
    tc = cfg.get("target", {})
    out_dir = os.path.expanduser(pc.get("out_dir", "results/pheno_out"))
    batch = BatchConfig(
        out_dir=out_dir,
        cell_m=pc.get("cell_m", 0.02),
        min_cell_pts=pc.get("min_cell_pts", 3),
        min_plant_m2=pc.get("min_plant_m2", 0.002),
        min_green=pc.get("min_green", 5000),
        ruler=RulerConfig(
            ruler_length_m=rc.get("length_m", 1.0),
            ruler_width_m=rc.get("width_m", 0.023),
            agreement_gate=rc.get("agreement_gate", 0.2),
        ) if rc.get("enabled", True) else None,
        max_anchor_dist_m=tc.get("max_anchor_dist_m", 0.15),
        anchor_min_support=tc.get("anchor_min_support", 2),
        anchor_radius_m=tc.get("anchor_radius_m", 0.25),
    )
    seg_dirs = {}
    for pat in cfg.get("recon", {}).get("patterns", []):
        for ply in sorted(glob.glob(os.path.expanduser(pat))):
            if os.path.islink(os.path.dirname(os.path.dirname(ply))):
                continue  # 跳过兼容软链接，避免重复分析
            seg_dirs[os.path.basename(os.path.dirname(os.path.dirname(ply)))[6:]] = \
                os.path.dirname(os.path.dirname(ply))
            process(ply, batch)
    n, m = rewrite_csvs(out_dir)
    print(f"round done: {n} segments, {m} plants", flush=True)
    qc_csv = os.path.join(out_dir, "qc.csv")
    n_qc = write_qc(os.path.join(out_dir, "summary.csv"), seg_dirs, qc_csv,
                    rc.get("agreement_gate", 0.2))
    print(f"qc written: {n_qc} segments -> {qc_csv}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/plantbatch.toml")
    ap.add_argument("--once", action="store_true", help="跑一轮退出（默认）")
    ap.add_argument("--watch", action="store_true", help="循环守护")
    ap.add_argument("--interval", type=int, default=None, help="覆盖轮询秒数")
    args = ap.parse_args()

    cfg = load_config(args.config)
    interval = args.interval or cfg.get("pheno", {}).get("interval_s", 300)
    while True:
        run_once(cfg)
        if not args.watch:
            break
        time.sleep(interval)


if __name__ == "__main__":
    main()
