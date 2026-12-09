"""同株多段跳变误差归因：plant02/14/15 对比分析。

对比维度：注册视图数、每帧叶实例先验数、可信叶(面积>=100cm2)数与分布、
株高、标签点云俯视渲染。判断跳变来源：视角遮挡 / 先验欠分割 / 器官碎裂。
"""
import os, sys, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/mnt/d/桌面/04_项目开发/workplace/plant-organ-phenotyping/src")
from organ_phenotyping.geometry.colmap_io import load_sparse_model

RUN = os.path.expanduser("~/organ_runs")
RECON = os.path.expanduser("~/plantbatch")
REPO = "/mnt/d/桌面/04_项目开发/workplace/plant-organ-phenotyping"

PAIRS = {"plant02": ["plant02_v1", "plant02_v2"],
         "plant14": ["plant14_v1", "plant14_v2"],
         "plant15": ["plant15_v1", "plant15_v2"]}

def seg_stats(seg):
    s = dict(seg=seg)
    _, imgs, pts3d = load_sparse_model(f"{RECON}/recon_{seg}/sparse/0")
    s["reg_views"] = len(imgs)
    s["sparse_pts"] = len(pts3d)
    mfiles = sorted(glob.glob(f"{RUN}/{seg}/masks/*.npz"))
    inst = [len(np.load(f).files) for f in mfiles]
    s["prior_views"] = len(mfiles)
    s["inst_mean"] = float(np.mean(inst)) if inst else 0
    s["inst_max"] = max(inst) if inst else 0
    tr = pd.read_csv(f"{RUN}/{seg}/traits.csv")
    leaves = tr[(tr.type == "leaf") & (tr.area >= 100)]
    s["organs"] = int((tr.type == "leaf").sum())
    s["credible_leaves"] = int(len(leaves))
    s["mean_leaf_area"] = float(leaves.area.mean()) if len(leaves) else 0
    s["max_leaf_area"] = float(leaves.area.max()) if len(leaves) else 0
    s["big_leaf_area_sum"] = float(leaves.area.sum())
    return s

rows = []
for plant, segs in PAIRS.items():
    for seg in segs:
        rows.append(seg_stats(seg))
df = pd.DataFrame(rows)
df.to_csv(f"{REPO}/results/error_attribution_stats.csv", index=False)
print(df.round(2).to_string())

# 6 面板俯视渲染
fig, axes = plt.subplots(3, 2, figsize=(13, 15))
rng = np.random.RandomState(0)
for r, (plant, segs) in enumerate(PAIRS.items()):
    for c, seg in enumerate(segs):
        ax = axes[r][c]
        d = np.load(f"{RUN}/{seg}/labeled_cloud.npz")
        p, lab = d["points"], d["labels"]
        m = rng.choice(len(p), min(120000, len(p)), replace=False)
        ax.scatter(p[m, 0], p[m, 1], s=0.4, c=lab[m], cmap="tab20", alpha=0.7)
        ax.set_aspect("equal")
        row = df[df.seg == seg].iloc[0]
        ax.set_title(f"{seg}  h={row.reg_views}v/{row.credible_leaves}leaves")
        ax.set_xlabel("x"); ax.set_ylabel("y")
fig.suptitle("same-plant segment pairs: labeled cloud top view")
fig.tight_layout()
fig.savefig(f"{REPO}/results/error_attribution_clouds.png", dpi=180)
plt.close(fig)
print("\nfigure + csv written")
