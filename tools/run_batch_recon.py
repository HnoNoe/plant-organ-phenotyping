"""批量重建调度：视频目录自动发现段 -> 断点续跑 -> 失败自动修复。

替代原先每株一个的 run_plantNN.sh + master_runner.sh 手工脚本群。段命名约定：
  <video_dir>/plantNN_vM.mp4  ->  <recon_dir>/recon_plantNN_vM/

每段流程（fused.ply 已存在则 SKIP）：
  1. scan-anything-3d/scan.py 全量重建（抽帧 -> SfM -> PatchMatch -> 融合）
  2. 修复路径 A：SfM 退化（注册率 < remap_reg_ratio）-> 复制 db 换穷举匹配重配
  3. 修复路径 B：PatchMatch 崩溃 -> 用已有稀疏模型直接稠密，降分辨率重试一次

全部以 argv 子进程执行，不走 shell 字符串拼接。
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib

SEG_RE = re.compile(r"^([A-Za-z]+\d+_v\d+)\.mp4$")


def run(argv: list, log_path: str) -> bool:
    with open(log_path, "w", encoding="utf-8") as log:
        return subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT).returncode == 0


def registered_ratio(sparse0: str, frames_dir: str) -> float:
    itxt = os.path.join(sparse0, "images.txt")
    if not (os.path.isfile(itxt) and os.path.isdir(frames_dir)):
        return 0.0
    n = sum(1 for ln in open(itxt, encoding="utf-8")
            if ln.strip() and not ln.startswith("#")) // 2
    return n / max(len(os.listdir(frames_dir)), 1)


def remap_exhaustive(recon: str, colmap: str) -> bool:
    """修复路径 A：穷举匹配 + 重新建图（特征库复用，不重提特征）。"""
    db2 = os.path.join(recon, "db2.db")
    sparse_re = os.path.join(recon, "sparse_re")
    shutil.copyfile(os.path.join(recon, "db.db"), db2)
    if not run([colmap, "exhaustive_matcher", "--database_path", db2],
               os.path.join(recon, "log_match2.txt")):
        return False
    os.makedirs(sparse_re, exist_ok=True)
    if not run([colmap, "mapper", "--database_path", db2,
                "--image_path", os.path.join(recon, "frames"),
                "--output_path", sparse_re], os.path.join(recon, "log_map2.txt")):
        return False
    if not os.path.isdir(os.path.join(sparse_re, "0")):
        return False
    run([colmap, "model_converter", "--input_path", os.path.join(sparse_re, "0"),
         "--output_path", os.path.join(sparse_re, "0"), "--output_type", "TXT"],
        os.path.join(recon, "log_map2.txt"))
    return True


def dense_from_sparse(recon: str, colmap: str, max_image_size: int | None) -> bool:
    """修复路径 B：已有稀疏模型直接走 undistort -> PatchMatch -> 融合。"""
    dense = os.path.join(recon, "dense")
    sparse0 = os.path.join(recon, "sparse", "0")
    shutil.rmtree(os.path.join(dense, "stereo"), ignore_errors=True)
    argv = [colmap, "image_undistorter", "--image_path", os.path.join(recon, "frames"),
            "--input_path", sparse0, "--output_path", dense]
    if not run(argv, os.path.join(recon, "log_undist2.txt")):
        return False
    pm = [colmap, "patch_match_stereo", "--workspace_path", dense]
    if max_image_size:
        pm.append(f"--PatchMatchStereo.max_image_size={max_image_size}")
    if not run(pm, os.path.join(recon, "log_pm2.txt")):
        return False
    fused = os.path.join(dense, "fused.ply")
    return run([colmap, "stereo_fusion", "--workspace_path", dense,
                "--output_path", fused], os.path.join(recon, "log_fuse2.txt"))


def process_segment(video: str, seg: str, cfg: dict) -> str:
    rc = cfg.get("recon", {})
    video_dir = os.path.expanduser(rc["dir"]).replace("\\", "/")
    recon = os.path.join(video_dir, f"recon_{seg}")
    fused = os.path.join(recon, "dense", "fused.ply")
    if os.path.isfile(fused):
        return "SKIP"
    print(f"===== START {seg} =====", flush=True)

    scan_py = os.path.expanduser(rc["scan_py"])
    colmap = os.path.expanduser(rc["colmap_bin"])
    ok = run([sys.executable, scan_py, "--video", video, "--out", recon,
              "--fps", str(rc.get("fps", 4)),
              "--max-frames", str(rc.get("max_frames", 120))],
             os.path.join(recon, "log_scan.txt")) and os.path.isfile(fused)

    # 修复路径 A：SfM 注册退化 -> 穷举匹配重配
    ratio = registered_ratio(os.path.join(recon, "sparse", "0"),
                             os.path.join(recon, "frames"))
    if not ok and ratio < rc.get("remap_reg_ratio", 0.7):
        print(f"----- REMAP {seg} (reg {ratio:.2f}) -----", flush=True)
        if remap_exhaustive(recon, colmap):
            # 重配成功：以新稀疏模型直接稠密
            dense_re = os.path.join(recon, "dense_re")
            if dense_from_sparse(recon, colmap, None):
                shutil.rmtree(os.path.join(recon, "dense_bak"), ignore_errors=True)
                if os.path.isdir(os.path.join(recon, "dense")):
                    os.rename(os.path.join(recon, "dense"),
                              os.path.join(recon, "dense_bak"))
                os.rename(dense_re, os.path.join(recon, "dense"))
            elif os.path.isfile(os.path.join(dense_re, "fused.ply")):
                os.rename(dense_re, os.path.join(recon, "dense"))

    # 修复路径 B：PatchMatch 崩溃 -> 已有稀疏直接稠密（含降分辨率重试）
    if not os.path.isfile(fused) and os.path.isdir(os.path.join(recon, "sparse", "0")):
        print(f"----- DENSE-DIRECT {seg} -----", flush=True)
        dense_from_sparse(recon, colmap, None) or dense_from_sparse(recon, colmap, 1440)

    return "OK" if os.path.isfile(fused) else "FAIL"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/plantbatch.toml")
    ap.add_argument("--only", default=None, help="逗号分隔段名，只跑这些（默认全部）")
    args = ap.parse_args()

    with open(args.config, "rb") as f:
        cfg = tomllib.load(f)
    rc = cfg.get("recon", {})
    video_dir = os.path.expanduser(rc["dir"])
    only = set(args.only.split(",")) if args.only else None

    results = {}
    for fn in sorted(os.listdir(video_dir)):
        m = SEG_RE.match(fn)
        if not m or (only and m.group(1) not in only):
            continue
        results[m.group(1)] = process_segment(
            os.path.join(video_dir, fn), m.group(1), cfg)
        print(f"===== {results[m.group(1)]} {m.group(1)} =====", flush=True)
    n_ok = sum(1 for v in results.values() if v in ("OK", "SKIP"))
    print(f"##### BATCH_DONE {n_ok}/{len(results)} ready #####", flush=True)


if __name__ == "__main__":
    main()
