"""从实拍帧生成"冻结 2D 先验"（逐视图叶片实例掩码，npz 载体）。

无网络、无训练：绿色掩码 -> 距离变换 -> 局部峰值（叶心候选）
-> Voronoi 最近峰值划分，把粘连的冠层切成单叶实例。

输出文件名约定 <image_name>.npz（image_name 保留 .jpg 扩展名），
与 scripts/pipeline.py 的 load_masks 键（去一层扩展名）对齐：
  文件 f_0001.jpg.npz -> 键 "f_0001.jpg" == sparse images.txt 名。

用法：
  python tools/make_frame_priors.py --frames <recon_seg>/frames \
      --out <masks_dir> --stride 2 --max-instances 20
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from organ_phenotyping.batch.segment_pheno import green_mask  # 同款绿色掩码


def find_peaks(dist: np.ndarray, min_dist_px: float, window: int,
               max_peaks: int) -> np.ndarray:
    """距离变换的局部极大值（叶心候选），按峰高取前 max_peaks。返回 (K,2) 坐标。"""
    mx = ndimage.maximum_filter(dist, size=window)
    cand = (dist == mx) & (dist >= min_dist_px)
    lab, n = ndimage.label(cand)
    if n == 0:
        return np.zeros((0, 2), dtype=int)
    peaks = []
    for i in range(1, n + 1):
        ys, xs = np.where(lab == i)
        k = np.argmax(dist[ys, xs])
        peaks.append((ys[k], xs[k], dist[ys[k], xs[k]]))
    peaks.sort(key=lambda p: -p[2])          # 峰高降序：大叶优先
    peaks = peaks[:max_peaks]
    return np.array([(y, x) for y, x, _ in peaks], dtype=int)


def segment_instances(img_rgb: np.ndarray, min_pixels: int, min_dist_px: float,
                      window: int, max_instances: int) -> dict[int, np.ndarray]:
    """单帧 -> {instance_id: bool (H,W)}，id 从 1 开始（0 留给茎，实拍暂不产茎）。"""
    r, g, b = (img_rgb[..., i].astype("f8") for i in range(3))
    green = ndimage.binary_opening(green_mask(r, g, b), iterations=2)
    green = ndimage.binary_fill_holes(green)
    if green.sum() < min_pixels:
        return {}
    dist = ndimage.distance_transform_edt(green)
    peaks = find_peaks(dist, min_dist_px, window, max_instances)
    if len(peaks) < 2:
        # 单峰或无需分裂：整坨一个实例
        return {1: green}
    tree = cKDTree(peaks)
    ys, xs = np.where(green)
    _, assign = tree.query(np.stack([ys, xs], axis=1))
    out = {}
    for k in range(len(peaks)):
        m = np.zeros_like(green)
        sel = assign == k
        if sel.sum() < min_pixels:
            continue
        m[ys[sel], xs[sel]] = True
        out[len(out) + 1] = m
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=2, help="隔几帧取一帧")
    ap.add_argument("--min-pixels", type=int, default=800)
    ap.add_argument("--min-dist-px", type=float, default=5.0,
                    help="叶心候选的最小距离变换值（像素）")
    ap.add_argument("--window", type=int, default=15, help="局部极大值窗口")
    ap.add_argument("--max-instances", type=int, default=20)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    frames = sorted(f for f in os.listdir(args.frames)
                    if f.lower().endswith((".jpg", ".png")))
    n_done, n_skip = 0, 0
    for i, fn in enumerate(frames):
        if i % args.stride:
            continue
        out_path = os.path.join(args.out, fn + ".npz")
        if os.path.exists(out_path):
            n_skip += 1
            continue
        img = np.array(Image.open(os.path.join(args.frames, fn)).convert("RGB"))
        inst = segment_instances(img, args.min_pixels, args.min_dist_px,
                                 args.window, args.max_instances)
        if not inst:
            continue
        np.savez_compressed(out_path, **{str(k): v for k, v in inst.items()})
        n_done += 1
        print(f"{fn}: {len(inst)} instances", flush=True)
    print(f"priors done: {n_done} written, {n_skip} cached, "
          f"{len(frames)} frames total", flush=True)


if __name__ == "__main__":
    main()
