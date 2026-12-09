"""器官批次 QC 过滤 + 论文级图表。"""
import json, glob, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = "/mnt/d/桌面/04_项目开发/workplace/plant-organ-phenotyping"
PHENO = os.path.expanduser("~/pheno_out")

df = pd.read_csv(f"{REPO}/results/organs_batch_summary.csv")

# 段级 QC 信号并入
qc = []
for seg in df["segment"]:
    jf = f"{PHENO}/{seg}.json"
    d = json.load(open(jf)) if os.path.exists(jf) else {}
    qc.append(dict(segment=seg,
                   target_reason=d.get("target_reason"),
                   anchor_support=(d.get("ruler") or {}).get("anchor_support"),
                   n_plants=d.get("n_plants")))
df = df.merge(pd.DataFrame(qc), on="segment")

# QC 过滤规则（诚实可复现）
df["qc_ok"] = (
    (df["target_reason"] == "anchor") &          # 锚点选中目标株
    (df["anchor_support"] >= 2) &
    (df["organs"] >= 5) & (df["organs"] <= 100) &  # 器官数合理带
    (df["secs"] >= 30) &                           # 17s 异常段排除
    (df["stem_diameter"] <= 10)                    # 茎径拟合虚高排除
)
print(df[["segment","organs","height_cm","total_leaf_area","target_reason","qc_ok"]].to_string())
print(f"\nkept {df.qc_ok.sum()} / {len(df)}")

# 同株多段一致性：plantXX 前缀分组
df["plant"] = df["segment"].str.extract(r"(plant\d+)")
ok = df[df.qc_ok]
grp = ok.groupby("plant").agg(n=("segment","count"),
                              h_mean=("height_cm","mean"),
                              h_cv=("height_cm", lambda s: s.std()/s.mean() if len(s)>1 else np.nan),
                              la_mean=("total_leaf_area","mean"),
                              la_cv=("total_leaf_area", lambda s: s.std()/s.mean() if len(s)>1 else np.nan))
multi = grp[grp.n >= 2].dropna(subset=["h_cv"])
print("\nmulti-segment plants:")
print(grp[grp.n>=2].round(3).to_string())
print(f"\nheight CV median: {multi.h_cv.median():.3f}  leaf-area CV median: {multi.la_cv.median():.3f}")

ok.to_csv(f"{REPO}/results/organs_batch_filtered.csv", index=False)
grp.round(3).to_csv(f"{REPO}/results/organs_batch_per_plant.csv")

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 图1 株高-叶面积散点（全部灰色，QC 通过彩色按株连线）
fig, ax = plt.subplots(figsize=(7.5, 5.5))
bad = df[~df.qc_ok]
ax.scatter(bad.height_cm, bad.total_leaf_area, c="lightgray", s=45, alpha=0.6,
           label=f"filtered out (n={len(bad)})", zorder=1)
for plant, g in ok.groupby("plant"):
    ax.scatter(g.height_cm, g.total_leaf_area, s=60, zorder=3)
    if len(g) > 1:
        ax.plot(g.height_cm, g.total_leaf_area, "-", alpha=0.45, zorder=2)
ax.set_xlabel("plant height (cm)"); ax.set_ylabel("total leaf area (cm$^2$)")
ax.set_title(f"GeoProMatch organ-level batch (QC-passed n={len(ok)}, multi-segment plants linked)")
ax.legend(); fig.tight_layout()
fig.savefig(f"{REPO}/results/organs_batch_height_area.png", dpi=200); plt.close(fig)

# 图2 同株多段一致性：每株多段的株高/叶面积范围
mp = grp[grp.n >= 2]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, col, ttl in zip(axes, ["h_mean", "la_mean"], ["height (cm)", "leaf area (cm$^2$)"]):
    sub = ok[ok.plant.isin(mp.index)]
    order = mp.sort_values(col).index
    data = [sub[sub.plant == p][{"h_mean":"height_cm","la_mean":"total_leaf_area"}[col]].values for p in order]
    ax.boxplot(data, labels=[p.replace("plant","") for p in order], showmeans=True)
    ax.set_title(f"same-plant across segments: {ttl}")
    ax.set_xlabel("plant #"); ax.set_ylabel(ttl)
fig.tight_layout()
fig.savefig(f"{REPO}/results/organs_batch_consistency.png", dpi=200); plt.close(fig)
print("\nfigures + filtered csv written")
