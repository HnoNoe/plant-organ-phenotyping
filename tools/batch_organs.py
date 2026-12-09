"""器官级批量：每段 fused_cropped.ply 过完整器官管线，聚合全批次叶表。

流程化位置：batch_pheno.py（株级 + 前处理裁剪）之后：
  recon_<seg>/dense/fused_cropped.ply -> [本工具]
      -> 帧先验 masks -> dense.npy -> dataset 配置 -> scripts/pipeline.py
      -> outputs/<seg>/traits.csv -> results/organs_batch/ 聚合

断点续跑：每段产物（masks/dense.npy/traits.csv）齐全即跳过；
单段失败记 FAIL 继续下一段，最后汇总。

用法：
  python tools/batch_organs.py --recon-dir ~/plantbatch --pheno-dir ~/pheno_out \
      --run-dir ~/organ_runs [--only plant01_v1,plant07_v1] [--stride 2]
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

DATASET_CFG_DIR = os.path.join(ROOT, "configs", "datasets")


def load_scale(pheno_dir: str, seg: str):
    jf = os.path.join(pheno_dir, f"{seg}.json")
    if not os.path.exists(jf):
        return None
    try:
        return json.load(open(jf, encoding="utf-8")).get("scale_m_per_unit")
    except Exception:
        return None


def seg_done(run_dir: str, seg: str) -> bool:
    o = os.path.join(ROOT, "outputs", seg)
    return (os.path.isdir(os.path.join(run_dir, seg, "masks"))
            and os.path.exists(os.path.join(run_dir, seg, "dense.npy"))
            and os.path.exists(os.path.join(o, "traits.csv")))


def run_segment(seg, recon, run_root, pheno_dir, stride, max_instances):
    """单段：masks -> dense.npy -> dataset 配置 -> pipeline -> 聚合行。"""
    t0 = time.time()
    run_dir = os.path.join(run_root, seg)
    os.makedirs(run_dir, exist_ok=True)
    crops = os.path.join(recon, "dense", "fused_cropped.ply")
    masks = os.path.join(run_dir, "masks")
    dense = os.path.join(run_dir, "dense.npy")

    if not os.path.isdir(masks) or not os.listdir(masks):
        subprocess.run([sys.executable, os.path.join(HERE, "make_frame_priors.py"),
                        "--frames", os.path.join(recon, "frames"),
                        "--out", masks, "--stride", str(stride),
                        "--max-instances", str(max_instances)], check=True)
    if not os.path.exists(dense):
        subprocess.run([sys.executable, os.path.join(HERE, "make_dense_npy.py"),
                        "--ply", crops, "--out", dense], check=True)
    scale = load_scale(pheno_dir, seg)
    with open(os.path.join(DATASET_CFG_DIR, f"{seg}.toml"), "w") as f:
        f.write('[dataset]\nname = "%s"\n'
                'masks_dir = "%s"\n'
                'sparse_dir = "%s"\n'
                'dense_path = "%s"\ndense_gt = false\nstem_label = 0\n'
                % (seg, masks, os.path.join(recon, "sparse", "0"), dense))
        if scale:
            f.write("scale_m_per_unit = %s\n" % scale)
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "pipeline.py"),
                    "--dataset", seg], check=True,
                   cwd=ROOT, stdout=subprocess.DEVNULL)

    out_dir = os.path.join(ROOT, "outputs", seg)
    pt = json.load(open(os.path.join(out_dir, "plant_traits.json")))
    row = dict(segment=seg, scale=scale,
               organs=pt.get("n_organs"), height_cm=pt.get("height"),
               total_leaf_area=pt.get("total_leaf_area"),
               stem_diameter=pt.get("stem_diameter"),
               views=pt.get("n_views"), secs=round(time.time() - t0, 1))
    for fn in ("traits.csv", "plant_traits.json", "labeled_cloud.npz"):
        src = os.path.join(out_dir, fn)
        if os.path.exists(src):
            subprocess.run(["cp", src, os.path.join(run_dir, fn)], check=False)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recon-dir", default="~/plantbatch")
    ap.add_argument("--pheno-dir", default="~/pheno_out")
    ap.add_argument("--run-dir", default="~/organ_runs")
    ap.add_argument("--only", default=None, help="逗号分隔段名白名单")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--max-instances", type=int, default=20)
    ap.add_argument("--summary-out", default=None,
                    help="聚合 csv（默认 results/organs_batch_summary.csv）")
    args = ap.parse_args()

    recon_dir = os.path.expanduser(args.recon_dir)
    run_root = os.path.expanduser(args.run_dir)
    pheno_dir = os.path.expanduser(args.pheno_dir)
    only = set(args.only.split(",")) if args.only else None

    segs = []
    for d in sorted(glob.glob(os.path.join(recon_dir, "recon_*"))):
        seg = os.path.basename(d)[len("recon_"):]
        if only and seg not in only:
            continue
        if os.path.exists(os.path.join(d, "dense", "fused_cropped.ply")):
            segs.append((seg, d))
    print("%d segments with fused_cropped.ply" % len(segs), flush=True)

    os.makedirs(DATASET_CFG_DIR, exist_ok=True)
    rows, fails = [], []
    for seg, d in segs:
        if seg_done(run_root, seg):
            print("skip %s (done)" % seg, flush=True)
            continue
        print("=== %s ===" % seg, flush=True)
        try:
            rows.append(run_segment(seg, d, run_root, pheno_dir,
                                    args.stride, args.max_instances))
            print("ok %s: %s" % (seg, rows[-1]), flush=True)
        except Exception as e:  # 单段失败不阻塞批次
            fails.append((seg, "%s: %s" % (type(e).__name__, e)))
            print("FAIL %s: %s" % (seg, e), flush=True)

    out = os.path.expanduser(args.summary_out) if args.summary_out else \
        os.path.join(ROOT, "results", "organs_batch_summary.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["segment", "scale", "organs", "height_cm",
                                          "total_leaf_area", "stem_diameter",
                                          "views", "secs"])
        w.writeheader()
        for r in sorted(rows, key=lambda r: r["segment"]):
            w.writerow(r)
    print("summary -> %s  (%d ok, %d fail)" % (out, len(rows), len(fails)),
          flush=True)
    for seg, err in fails:
        print("  FAIL %s: %s" % (seg, err), flush=True)


if __name__ == "__main__":
    main()
