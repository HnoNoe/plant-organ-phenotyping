# 实拍数据上的器官级表型（跨视图叶片身份匹配首次落地真实点云）

本文档记录把 GeoProMatch 器官级管线（projection_hungarian 跨视图叶片身份匹配
→ 稠密标签传播 → 器官性状）从合成数据搬到实拍手机视频重建结果的过程：
数据契约、两处真实数据适配、2D 先验生成器与实测运行结果。

## 与合成演示的差异 / 真实数据适配

| 适配点 | 合成数据 | 实拍数据 | 改动 |
|---|---|---|---|
| 相机模型 | PINHOLE | SIMPLE_RADIAL（手机镜头） | `matching/projection_hungarian.py: project_points` 增加径向畸变投影 |
| images.txt 2D 点 | 数量为偶数的玩具数据 | 真实轨迹（可为奇数） | `geometry/colmap_io.py: read_images` 修正 xys 构造（原为 reshape 错误且触发奇数崩溃） |
| 稠密点云 GT 标签 | dense.npy 带真值列 | 无真值 | `scripts/pipeline.py` propagate 阶段 `dense_gt=false` 时跳过精度评估 |
| 2D 先验 | 程序生成 | **无监督生成器** | 新增 `tools/make_frame_priors.py` |
| 标签点云落盘 | 无 | 渲染/审计需要 | `scripts/pipeline.py` postprocess 阶段写 `labeled_cloud.npz` |

## 无监督 2D 先验生成（tools/make_frame_priors.py）

不训练网络：绿色掩码（与批量表型同款）→ 开运算去毛刺 + 填洞
→ 距离变换 → 局部极大值窗口找叶心候选（峰高降序、大叶优先、上限 --max-instances）
→ 最近叶心 Voronoi 划分粘连冠层 → 每实例一张 bool 掩码，npz 压缩。

文件名约定 `<image_name>.npz`（保留 .jpg），经 `load_masks` 去一层扩展名后
与 `images.txt` 的图像名精确对齐；`--stride` 隔帧抽取以控制内存。

## 运行方法

```bash
R=~/plantbatch/recon_plant01_v1
O=~/organ_runs/plant01_v1
python tools/make_frame_priors.py --frames $R/frames --out $O/masks --stride 2
python tools/make_dense_npy.py --ply $R/dense/fused.ply --out $O/dense.npy
# 写 configs/datasets/plant01_v1.toml（masks_dir/sparse_dir/dense_path/dense_gt=false）
python scripts/pipeline.py --dataset plant01_v1
python tools/render_labels.py --points outputs/plant01_v1/labeled_cloud.npz \
    --labels outputs/plant01_v1/labeled_cloud.npz --out organs.png   # 见 --help，实际读 npz 内数组
```

## 实测结果（plant01_v1，51 帧重建 / 26 视图先验 / 80 万稠密点）

**前处理裁剪版（2026-12-05，`fused_cropped.ply` → `dense_from_cropped.npy`）**：
数据源为批次流水线的自动前处理产物（`preprocess/crop.py`，锚点圆柱 r=0.25 m），
与 `--anchor-json` 手动裁剪逐一核验一致（32 / 27.05 / 5631.5 完全相同）。

| 阶段 | 结果 |
|---|---|
| 尺子锚点 | 共识交点 support=3、spread 0.067、目标株距锚点 0.077 m、anchor_flag=PASS |
| 测量云 | 411k 点（前处理圆柱裁剪：264 万 → 41 万） |
| 器官性状 | **32 个叶器官**；茎径 5.5 mm；株高 27.1 cm；渲染见 `results/plant01_v1_organ/organs_anchored.png` |
| 叶面积合计 | 5631.5 cm²（均叶 ≈176 cm²，对 18 cm 莲座苗合理） |

裁剪前对照（全点云直跑，含周边杂草，仅方法链路验证）：

| 阶段 | 结果 |
|---|---|
| 跨视图匹配 | 99 个全局叶实例（26 视图，projection_hungarian） |
| 标签传播 | 800k 稠密点中 470k 进入测量云（测量/可视化分离） |
| 器官性状 | 86 个叶器官；茎径 1.3 cm；渲染见 `organs_top_side.png`（同色块跨视角连贯，身份传播工作正常） |
| 叶面积合计 | 40570 cm² —— 凸包代理量 + 田间杂草混入，严重高估 |

对照：批量系统（PLANTBATCH）对同段给出的目标株株高 17.9 cm、冠层 310.8 cm²。
株高口径不同（全云 z 跨度 vs 目标簇 P95-P5），叶面积合计是单叶求和大于
水平投影冠层属正常，但对比可见：器官级性状必须在目标株隔离（锚点裁剪）后使用。

## 可信度说明

- 2D 先验是无监督分割，实例数偏保守（大叶优先），小叶片可能整片缺失；
  matching_diagnostics.json 会给出低支撑 warning，可逐实例审计。
- 器官性状（叶面积/叶长/叶宽/叶倾角）的物理单位依赖尺子标定
  （见 [PLANTBATCH.md](PLANTBATCH.md)）；rank1 目标株尺度因子经 QC 门限后可用。
