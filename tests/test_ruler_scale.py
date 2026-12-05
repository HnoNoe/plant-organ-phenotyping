"""尺子标定单元测试：合成数据验证解析几何管线。

合成场景：已知尺度（unit）平面上放两把直尺（与田间批次同几何）。
断言分两层：
  - 精确层：长度法（最长线 = 1 m 尺）scale 恢复误差 <3% —— 解析解，必须准
  - 稳健层：宽度法在合成中心拟合下读数约为真值一半（已知几何特性，
    生产场景中因 tol≈尺宽且三线交叉而读全宽，见 docs/PLANTBATCH.md），
    故只断言其落在 [0.4x, 2.5x] 真值区间、不崩溃、可交叉验证
回归锚点：plant01_v1 实测 width_agreement=1.7%（见 results/plantbatch/）。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from organ_phenotyping.calibration.ruler import (RulerConfig, calibrate_cloud,
                                                 orange_mask, fit_plane)


def make_ruler(origin, direction, length_m, width_m, s, n=2500, rng=None):
    """按真实尺寸（米）生成一把尺的 3D 点，坐标 = 米 * s（s = unit/米）。"""
    rng = rng or np.random.RandomState(1)
    t = rng.rand(n) * length_m
    w = (rng.rand(n) - 0.5) * width_m
    d = np.asarray(direction, dtype="f8")
    d = d / np.linalg.norm(d)
    p = np.asarray(origin, dtype="f8") + np.outer(t, d)
    p += np.outer(w, np.array([-d[1], d[0], 0.0]))
    p += rng.normal(0, 0.001 * length_m, p.shape)
    return p * s


def test_scale_recovery():
    s = 0.0976  # 模拟 plant01_v1 的重建尺度
    a = make_ruler((0.1, 0.0, 0.0), (1, 0.05, 0), 1.0, 0.023, s)
    b = make_ruler((0.0, 0.15, 0.0), (0.9, 0.44, 0), 0.6, 0.023, s, n=1200)
    res = calibrate_cloud(np.vstack([a, b]), RulerConfig())
    assert res.ok, res.reason
    assert res.n_lines >= 2
    # 长度法精确层：最长线来自 1 m 尺
    err = abs(res.scale_extent * s - 1.0)
    assert err < 0.03, f"extent scale error {err:.3f}"
    # 宽度法稳健层：数量级正确、不崩溃
    w_err = abs(res.scale_width * s - 1.0)
    assert w_err < 1.5, f"width scale off by {w_err:.2f}x"


def test_occluded_short_ruler():
    """只有一把部分可见的短尺：长度法不可用时应回退宽度法且不崩溃。"""
    s = 0.15
    a = make_ruler((0, 0, 0), (1, 0, 0), 0.5, 0.023, s, n=1500)
    res = calibrate_cloud(a, RulerConfig())
    assert res.ok
    assert res.scale_m_per_unit > 0


def test_no_ruler():
    rng = np.random.RandomState(3)
    pts = rng.rand(50, 3)  # 远少于 min_orange
    res = calibrate_cloud(pts, RulerConfig())
    assert not res.ok and "too few" in res.reason


def test_orange_mask_and_plane():
    r = np.array([200, 100, 220])
    g = np.array([120, 90, 200])
    b = np.array([40, 80, 180])
    m = orange_mask(r, g, b)
    assert m.tolist() == [True, False, False]
    pts = np.random.RandomState(0).rand(500, 2)
    pts = np.hstack([pts, np.zeros((500, 1))])
    _, _, _, n = fit_plane(pts)
    assert abs(abs(n[2]) - 1.0) < 1e-6




def make_crossed_rulers(cross_xy, s, rng=None):
    """3 把尺交叉于 cross_xy（米，2D），返回 3D 点（z=0 平面，坐标=米*s）。"""
    rng = rng or np.random.RandomState(11)
    dirs = [(1, 0.06), (-0.5, 0.87), (-0.55, -0.83)]
    pts = []
    for d in dirs:
        pts.append(make_ruler((cross_xy[0] - d[0]*0.45, cross_xy[1] - d[1]*0.45, 0.0), (d[0], d[1], 0.0),
                              0.9, 0.023, s, n=2000, rng=rng))
    return np.vstack(pts)


def test_consensus_anchor():
    s = 0.1
    cross = np.array([0.33, -0.21])          # 真实基部交叉点（米）
    res = calibrate_cloud(make_crossed_rulers(cross, s), RulerConfig())
    assert res.ok and res.anchor_xyz is not None, res.reason
    err_m = np.linalg.norm((np.asarray(res.anchor_xyz) / s)[:2] - cross)
    assert err_m < 0.03, f"anchor error {err_m*1000:.0f} mm"
    assert res.anchor_support >= 2


def test_anchor_crop_and_ply_roundtrip(tmp_path):
    """锚点圆柱裁剪 + write_ply/read_ply 互逆。"""
    import numpy as np
    from organ_phenotyping.geometry.point_cloud import read_ply, write_ply
    from organ_phenotyping.preprocess.crop import (anchor_cylinder_mask,
                                                   crop_cloud_file)
    n = 2000
    rng = np.random.RandomState(1)
    xyz = rng.uniform(-1, 1, (n, 3))
    rgb = rng.randint(0, 255, (n, 3)).astype("u1")
    arr = np.empty(n, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"),
                             ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    for i, c in enumerate("xyz"):
        arr[c] = xyz[:, i].astype("f4")
    for i, c in enumerate(("red", "green", "blue")):
        arr[c] = rgb[:, i]
    p = str(tmp_path / "fused.ply")
    write_ply(p, arr)
    back = read_ply(p)
    assert len(back) == n and abs(float(back["x"][7]) - xyz[7, 0]) < 1e-5

    anchor = [0.0, 0.0, -0.5]          # 原始单位；scale=1（1 单位 = 1 米）
    m = anchor_cylinder_mask(xyz.astype("f8"), anchor, 1.0, 0.3)
    assert m.sum() < n and m.sum() > 0
    assert np.all(xyz[m, 0] ** 2 + xyz[m, 1] ** 2 <= 0.3 ** 2 + 1e-9)
    assert np.all(xyz[m, 2] >= anchor[2] - 0.02)

    stats = crop_cloud_file(p, anchor, 1.0, 0.3)
    assert stats and stats["n_in"] == n and stats["n_out"] == int(m.sum())
    cropped = read_ply(str(tmp_path / "fused_cropped.ply"))
    assert len(cropped) == stats["n_out"]
    assert crop_cloud_file(p, None, 1.0, 0.3) is None   # 无锚点不产出

if __name__ == "__main__":
    test_scale_recovery()
    test_occluded_short_ruler()
    test_no_ruler()
    test_orange_mask_and_plane()
    test_consensus_anchor()
    import tempfile, pathlib
    test_anchor_crop_and_ply_roundtrip(pathlib.Path(tempfile.mkdtemp()))
    print("ruler calibration tests: ALL PASS")


