"""tools/make_frame_priors.py 的单元测试：合成叶片图像验证无监督实例分割。"""
import os
import sys

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))

from make_frame_priors import find_peaks, segment_instances  # noqa: E402


def make_leaf_img(n_leaves=3, size=300, rng=None):
    """黑底 + n 片绿色椭圆叶（H,W,3 uint8），返回图像与真值实例掩码列表。"""
    rng = rng or np.random.RandomState(0)
    img = np.zeros((size, size, 3), dtype="uint8")
    yy, xx = np.mgrid[:size, :size]
    truths = []
    for i in range(n_leaves):
        cx, cy = rng.randint(60, size - 60, 2)
        a, b = rng.randint(30, 60, 2)
        ang = rng.rand() * np.pi
        xr = (xx - cx) * np.cos(ang) + (yy - cy) * np.sin(ang)
        yr = -(xx - cx) * np.sin(ang) + (yy - cy) * np.cos(ang)
        m = (xr / a) ** 2 + (yr / b) ** 2 <= 1
        g = 120 + rng.randint(0, 80)
        img[..., 1][m] = g
        img[..., 0][m] = g // 3
        img[..., 2][m] = g // 4
        truths.append(m)
    return img, truths


def test_segment_instances_split():
    img, truths = make_leaf_img(3)
    inst = segment_instances(img, min_pixels=800, min_dist_px=5.0,
                             window=15, max_instances=10)
    assert len(inst) >= 3, f"expected >=3 instances, got {len(inst)}"
    total = sum(m.sum() for m in inst.values())
    union = np.logical_or.reduce(list(inst.values()))
    assert union.sum() == total          # 实例间不重叠
    assert total <= sum(t.sum() for t in truths) * 1.2


def test_single_blob_one_instance():
    img = np.zeros((200, 200, 3), dtype="uint8")
    yy, xx = np.mgrid[:200, :200]
    m = (xx - 100) ** 2 + (yy - 100) ** 2 < 40 ** 2
    img[..., 1][m] = 150
    img[..., 0][m] = 40
    img[..., 2][m] = 30
    inst = segment_instances(img, 800, 5.0, 15, 10)
    assert len(inst) == 1


def test_no_green_empty():
    img = np.zeros((100, 100, 3), dtype="uint8")
    assert segment_instances(img, 800, 5.0, 15, 10) == {}


def test_find_peaks_count():
    m = np.zeros((100, 100))
    m[30, 30] = 1
    m[70, 70] = 1
    dist = ndimage.distance_transform_edt(ndimage.binary_dilation(m, iterations=12))
    peaks = find_peaks(dist, min_dist_px=5, window=15, max_peaks=5)
    assert len(peaks) == 2


if __name__ == "__main__":
    test_segment_instances_split()
    test_single_blob_one_instance()
    test_no_green_empty()
    test_find_peaks_count()
    print("frame priors tests: ALL PASS")
