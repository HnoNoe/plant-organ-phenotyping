# 批量重建与表型系统（plantnew 田块批次 + plantbatch 单株编号批次）

本文档说明"手机绕拍视频 -> 稠密点云 -> 器官级表型"的批量生产系统：
工具入口、配置、质量控制与调度。方法与可信度论证见 [EVALUATION.md](EVALUATION.md)，
拍摄规范见 [VIDEO.md](VIDEO.md)。

## 系统组成

```
视频目录 (<recon.dir>/plantNN_vM.mp4)
  │  tools/run_batch_recon.py     批量重建调度（断点续跑 + 两条自动修复路径）
  ▼
recon_<seg>/{frames, sparse/0, dense/fused.ply}
  │  tools/batch_pheno.py         表型守护（--once 单轮 / --watch 常驻）
  ▼
pheno_out/{<seg>.json, summary.csv, plants.csv, qc.csv, <seg>_top.png}
  │  tools/aggregate_plants.py    株级汇总 + 株型散点图
  ▼
results/plantbatch/{plantbatch_summary.csv, plantbatch_scatter.png}
```

代码分层（与 README 设计原则一致）：

| 层 | 模块 | 职责 |
|---|---|---|
| 数据 | `src/organ_phenotyping/geometry/point_cloud.py` | fused.ply 读取 |
| 标定 | `src/organ_phenotyping/calibration/ruler.py` | 橙色折尺解析几何标定（双法 + QC 门限） |
| 分析 | `src/organ_phenotyping/batch/segment_pheno.py` | 绿色掩码 / 聚株 / 性状 / 缓存 / CSV |
| 质检 | `src/organ_phenotyping/quality/qc.py` | 注册率、标定一致性、株级汇总 |

## 快速开始

```bash
# 1. 重建（新视频丢进配置里 recon.dir 即可，已完成的段自动 SKIP）
python tools/run_batch_recon.py --config configs/plantbatch.toml
python tools/run_batch_recon.py --config configs/plantbatch.toml --only plant36_v1,plant36_v2

# 2. 表型（单轮或常驻守护）
python tools/batch_pheno.py --config configs/plantbatch.toml --once
python tools/batch_pheno.py --config configs/plantbatch.toml --watch   # 每 interval_s 一轮

# 3. 株级汇总
python tools/aggregate_plants.py <pheno_out>/plants.csv \
    --out-csv results/plantbatch/plantbatch_summary.csv \
    --out-png results/plantbatch/plantbatch_scatter.png

# 4. 单株交互查看器
python tools/gen_viewer.py plant07.html "plant07" ~/plantbatch/recon_plant07_v1/dense/fused.ply \
    ~/plantbatch/recon_plant07_v2/dense/fused.ply
```

Windows 定时（系统级，不依赖任何客户端）：任务计划程序建每日任务，命令
`wsl -d Ubuntu-24.04 -e bash -lc "python tools/run_batch_recon.py --config configs/plantbatch.toml && python tools/batch_pheno.py --config configs/plantbatch.toml --once"`。

## 重建调度的两条自动修复路径

逐段执行 scan.py（视频->稠密全管线）；失败时按序尝试：

- **修复 A（SfM 退化）**：注册率 < `recon.remap_reg_ratio`（默认 0.7）时，
  复制特征库换 `exhaustive_matcher` 重配 + 重新建图（不重提特征）。
- **修复 B（PatchMatch 崩溃）**：已有稀疏模型直接 undistort -> PatchMatch -> 融合；
  仍失败降分辨率（max_image_size 1440）重试一次。

注意：scan.py 重跑会清理 db 并从头建图，修复 B 故意绕开它，保住已注册模型。

## 尺子标定与 QC 门限

场景约定：植株基部交叉摆放 3 把橙色木折尺（`ruler.length_m` × `ruler.width_m`，
默认 1 m × 2.3 cm）。`calibration.ruler` 双法标定：

- **宽度法**（主）：RANSAC 提线取线宽中位数，对遮挡不敏感；
- **长度法**（校验）：最长线跨度 ÷ 全长；
- `width_agreement`（两法相对偏差）< `ruler.agreement_gate`（默认 0.2）才发物理尺度，
  否则 `scale_m_per_unit = None`，只保留像素值——**不静默给错数**。

`qc.csv` 逐段三闸：注册率（≥0.9 PASS / ≥0.7 WARN）、标定闸、总评取最差。
`tools/batch_field_pheno.py` 为标定功能加入前的早期版本，保留作对照。

## 数据字典

`summary.csv`（每段一行）：segment, green_pts, kept_pts, n_plants, cover_m2,
z_range, scale_m_per_unit。

`plants.csv`（每株候选一行）：segment, rank（按点数降序）, n_pts, area_cm2（像素尺度）,
cx, cy, h_min, h_max, height（P95-P5）, height_cm, area_cm2_true（尺子标定后）。

单株编号批次约定：目标株 = **离尺子锚点最近的簇**（见下节）；rank1 仅在
锚点不可用时作为显式回退（`target_reason=fallback_rank1`）。
同株多段跨视角取均值，见 `quality.qc.plantbatch_table`。

## 目标株锚定与前处理裁剪（ruler anchor，2026-12-05）

数据流：标定 → 裁剪（前处理，重建后第一步）→ 段级 json → QC 闸 → 器官管线。

```
视频 -> COLMAP -> fused.ply -> [① 标定 + ② 裁剪] -> fused_cropped.ply -> 一切下游
                                                              （株级分割复检 /
                                                               器官级管线 / 查看器）
```

1. **标定**（`calibration/ruler.py`）：多条检测到的尺线两两求交，
   取支持线数最多的共识交点（`consensus_anchor`，容差内最小二乘重估），
   输出 `anchor_xyz / anchor_support / anchor_spread`。
2. **前处理裁剪**（`preprocess/crop.py`，流程化阶段，不是一次性脚本）：
   `batch/segment_pheno.py` 的 `process()` 在标定后自动执行——
   锚点上方圆柱（半径 `[target] anchor_radius_m`，默认 0.25 m，底面锚点下 2 cm）
   内的点写入 `<seg>/dense/fused_cropped.ply`（含 RGB），
   裁剪统计（n_in/n_out）记入段级 json 的 `crop` 字段。
   锚点无效段不产出裁剪云（`crop=null`），下游显式吃原始云或跳过。
   `tools/make_dense_npy.py` 与器官管线共用同一 `anchor_cylinder_mask`。
3. **目标株选定**（`batch/segment_pheno.py`）：选离锚点最近的簇为目标株，
   json 写入 `target_rank / target_reason / target_anchor_dist_m`；
   超距（`[target] max_anchor_dist_m`，默认 0.15 m）或尺子弱检测时
   显式回退 rank1 并留审计痕迹。缓存 schema 门禁保证旧 json 自动重算。
4. **QC 新闸**（`quality/qc.py`）：`anchor_flag` = PASS（anchor 且 support≥2）/
   WARN（too_far 或尺子弱）/ FAIL（尺子未检出）；总评取三闸最差。
5. **器官管线**：`tools/make_dense_npy.py --anchor-json` 仍可直接从段级 json
   裁剪（同一准则）；若 `fused_cropped.ply` 已存在，直接吃它即可。

配置：`configs/plantbatch.toml` 的 `[target]` 段
（`max_anchor_dist_m`、`anchor_min_support`、`anchor_radius_m`）。

88 段全量刷新分布：38 段 anchor 选中 / 18 段 anchor_too_far / 32 段
fallback_rank1（多为田块素材与无尺子段）。plant01_v1：support=3、
锚点 spread 0.067、目标株距锚点 0.077 m、anchor_flag=PASS。

## 已知限制（诚实清单）

1. 18 段 `anchor_too_far` 根因未查（疑似多株田块场景尺子靠近邻株或锚点算偏），
   已在 qc.csv 标记，回退 rank1 仅供参考。
2. plant01_v2 / plant09_v2 的锚点 support=2 且 spread≈0（<1e-15），
   疑似两把尺/伪线恰交于一点，可信度存疑，待观察。
3. 复现性：同株多段 rank1 株高中位偏差约 42%（2026-12 批次实测），
   株间排序可信，单株绝对值误差可达 ±30%。
4. 24/88 段无有效尺子标定（遮挡或未入镜），只有像素值。
5. PatchMatch 偶发 CUDA 崩溃（修复 B 兜底）；plant25_v2 穷举重配后注册率仍 0.27，
   已在 qc.csv 标 FAIL。

## 复现验证

```bash
python tests/test_ruler_scale.py    # 合成尺标定（长度法 <3%）
python tests/test_matching.py       # 跨视图身份匹配（先跑 examples/make_synthetic_dataset.py）
```
