"""GeoProMatch 工作面板数据服务（Windows 常驻，开机自启任务注册见 tools/panel/install_autostart.bat）。

数据源：
  - WSL  株级表型/QC:  //wsl.localhost/Ubuntu-24.04/home/camevian/pheno_out/*.json
  - WSL  器官级产物:   //wsl.localhost/Ubuntu-24.04/home/camevian/organ_runs/<seg>/*
  - 仓库 聚合结果/图:   <repo>/results/*
面板页面: 同目录 index.html（Widget 工作区保存同一份副本）
"""
from __future__ import annotations

import csv
import io
import json
import os
import struct
import sys
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

HOME = os.path.expanduser("~")            # WSL 内运行：/home/<user>
PHENO = os.path.join(HOME, "pheno_out")
RUNS = os.path.join(HOME, "organ_runs")
RECON = os.path.join(HOME, "plantbatch")
RESULTS = "/mnt/d/桌面/04_项目开发/workplace/plant-organ-phenotyping/results"
PORT = 8613
CLOUD_CAP = 150_000

_cloud_cache: dict = {}


def read_json(p):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def load_traits(seg):
    p = os.path.join(RUNS, seg, "traits.csv")
    if not os.path.exists(p):
        return []
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def seg_row(seg, pheno, organ):
    crop = (pheno or {}).get("crop") or {}
    plants = (pheno or {}).get("plants") or []
    tgt = next((p for p in plants if p.get("is_target")), None)
    row = dict(
        segment=seg,
        qc_target=(pheno or {}).get("target_reason"),
        anchor_support=((pheno or {}).get("ruler") or {}).get("anchor_support"),
        scale=(pheno or {}).get("scale_m_per_unit"),
        n_plants=(pheno or {}).get("n_plants"),
        crop_in=crop.get("n_in"), crop_out=crop.get("n_out"),
        has_crop=bool(crop.get("n_out")),
        target_height_cm=(tgt or {}).get("height_cm"),
        target_area_cm2=(tgt or {}).get("area_cm2_true"),
    )
    if organ:
        row.update(organs=organ.get("organs"), height_cm=organ.get("height_cm"),
                   leaf_area=organ.get("total_leaf_area"),
                   stem_diam=organ.get("stem_diameter"), secs=organ.get("secs"))
    return row


def segments():
    organs = {}
    sp = os.path.join(RESULTS, "organs_batch_summary.csv")
    if os.path.exists(sp):
        with open(sp, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                organs[r["segment"]] = r
    rows = []
    for jf in sorted(os.listdir(PHENO)):
        if not jf.endswith(".json"):
            continue
        seg = jf[:-5]
        rows.append(seg_row(seg, read_json(os.path.join(PHENO, jf)), organs.get(seg)))
    # 有器官产物但无 pheno json 的段；organ_runs 内 plant_traits.json 兜底
    have = {r["segment"] for r in rows}
    for seg in sorted(os.listdir(RUNS)):
        tp = os.path.join(RUNS, seg, "plant_traits.json")
        if seg in have or not (os.path.exists(tp) or
                               os.path.exists(os.path.join(RUNS, seg, "traits.csv"))):
            continue
        pt = read_json(tp) or {}
        organ = organs.get(seg) or dict(
            organs=pt.get("n_organs"), height_cm=pt.get("height"),
            total_leaf_area=pt.get("total_leaf_area"),
            stem_diameter=pt.get("stem_diameter"))
        rows.append(seg_row(seg, None, organ))
    return rows


def qvec2rotmat(q):
    """COLMAP 四元数 (qw,qx,qy,qz) -> 3x3 旋转矩阵。"""
    w, x, y, z = q
    return np.array([
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*w*z,     2*x*z + 2*w*y],
        [2*x*y + 2*w*z,     1 - 2*x*x - 2*z*z, 2*y*z - 2*w*x],
        [2*x*z - 2*w*y,     2*y*z + 2*w*x,     1 - 2*x*x - 2*y*y]])


def _basis_from_up(n):
    """由单位上向量 n 构造正交行基 [e1,e2,n]。"""
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0.0, 1, 0])
    e1 = np.cross(n, a); e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return np.stack([e1, e2, n])


def ground_up_rotation(pts):
    """RANSAC 拟合地面/桌面平面，法向量即'上'。返回 R (行基) 或 None。"""
    rng = np.random.RandomState(0)
    P = pts if len(pts) <= 60000 else pts[rng.choice(len(pts), 60000, replace=False)]
    diag = float(np.linalg.norm(P.max(0) - P.min(0)))
    thr = max(diag * 0.01, 1e-4)
    best_n, best_inl = None, 0
    for _ in range(300):
        i, j, k = rng.randint(0, len(P), 3)
        v1, v2 = P[j] - P[i], P[k] - P[i]
        nrm = np.cross(v1, v2)
        ln = np.linalg.norm(nrm)
        if ln < 1e-12:
            continue
        n = nrm / ln
        d = np.abs((P - P[i]) @ n)
        inl = int((d < thr).sum())
        if inl > best_inl:
            best_inl, best_n, best_c = inl, n, P[i]
    if best_n is None or best_inl < len(P) * 0.05:
        return None
    # PCA 精化
    d = np.abs((P - best_c) @ best_n)
    Q = P[d < thr * 2]
    if len(Q) < 100:
        return None
    cov = np.cov((Q - Q.mean(0)).T)
    _w, V = np.linalg.eigh(cov)
    n = V[:, 0]
    # 方向：平面应在点云底部（沿 n 的 5 分位接近 0 且多数点在其上方）
    dist = (pts - Q.mean(0)) @ n
    if np.percentile(dist, 5) > 0 or (dist > 0).mean() < 0.5:
        n = -n
    return _basis_from_up(n)


def up_rotation(sparse_dir):
    """相机中心拟合轨道平面 -> 法向量即'上'。返回 (R, cam_z_mean) 或 None。

    R: 3x3 行基 [e1,e2,n]，xyz' = xyz @ R.T 后 z 轴竖直向上。
    """
    img_path = os.path.join(sparse_dir, "images.txt")
    if not os.path.exists(img_path):
        return None
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                        "..", "..", "src"))
        from organ_phenotyping.geometry.colmap_io import read_images
        imgs = read_images(img_path)
        if len(imgs) < 4:
            return None
        ts, qs = [], []
        for _name, (_cam, qvec, tvec, _p2d, _p3d) in imgs.items():
            ts.append(tvec); qs.append(qvec)
        Rs = np.stack([qvec2rotmat(q) for q in qs])
        Cs = np.einsum("nij,nj->ni", Rs.transpose(0, 2, 1), -np.stack(ts))  # C=-R^T t
        cov = np.cov(Cs.T)
        _w, V = np.linalg.eigh(cov)
        n = V[:, 0]
        a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0.0, 1, 0])
        e1 = np.cross(n, a); e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        R = np.stack([e1, e2, n])
        return R, float(Cs[:, 2] @ R[2]) if False else float((Cs @ R[2]).mean())
    except Exception:
        return None


def stem_up_rotation(pts, lab):
    """茎点 PCA 主轴 = 竖直方向（禾本科盆栽必然成立）。返回 R 或 None。"""
    stem = pts[lab == 0]
    leaf = pts[lab > 0]
    if len(stem) < 3000 or len(leaf) < 1000:
        return None
    sub = stem[np.random.RandomState(0).choice(len(stem), min(40000, len(stem)), replace=False)]
    cov = np.cov((sub - sub.mean(0)).T)
    _w, V = np.linalg.eigh(cov)
    n = V[:, -1]
    if (leaf.mean(0) - stem.mean(0)) @ n < 0:   # 叶片在茎上方
        n = -n
    return _basis_from_up(n)


def orient_up(pts, lab, seg):
    """综合茎主轴 / 地面 RANSAC / 相机轨道估计竖直方向。优先茎主轴。"""
    R = stem_up_rotation(pts, lab)
    if R is None:
        # 有标注时先裁掉标注 bbox 外的背景噪点，提高地面 RANSAC 信噪比
        p = pts; l = lab
        if (lab >= 0).sum() > 1000:
            Q = pts[lab >= 0]
            lo, hi = Q.min(0), Q.max(0)
            m = (hi - lo) * 0.35 + 0.02 * np.linalg.norm(hi - lo)
            keep = ((pts > lo - m) & (pts < hi + m)).all(1)
            p, l = pts[keep], lab[keep]
        R = ground_up_rotation(p)
    if R is None:
        rot = up_rotation(os.path.join(RECON, f"recon_{seg}", "sparse", "0"))
        if rot is not None:
            R, cam_z = rot
            if cam_z < np.median(pts[:, 2]):
                R = np.stack([R[0], -R[1], -R[2]])   # 翻转：保持右手系
    if R is None:
        return pts
    return pts @ R.T


def full_cloud_bytes(seg):
    """uint32 n + n*6 f32 (x,y,z,r,g,b)。完整 fused.ply，identity，无任何裁剪/旋转。

    原始 COLMAP 重建 z 即竖直（地面在 z 最低处），前端只需 y-up 换轴显示。
    """
    key = "full:" + seg
    ply = os.path.join(RECON, f"recon_{seg}", "dense", "fused.ply")
    if not os.path.exists(ply):
        return None
    mtime = os.path.getmtime(ply)
    if key in _cloud_cache and _cloud_cache[key][0] == mtime:
        return _cloud_cache[key][1]
    d = read_ply(ply)
    pts = np.stack([d["x"], d["y"], d["z"]], 1).astype("f4")
    if "red" in d.dtype.names:
        rgb = np.stack([d["red"], d["green"], d["blue"]], 1).astype("f4")
    else:
        rgb = np.full((len(pts), 3), 200.0, dtype="f4")
    if len(pts) > 400000:
        idx = np.random.RandomState(0).choice(len(pts), 400000, replace=False)
        pts, rgb = pts[idx], rgb[idx]
    buf = io.BytesIO()
    buf.write(struct.pack("<I", len(pts)))
    buf.write(np.concatenate([pts, rgb], 1).astype("f4").tobytes())
    out = buf.getvalue()
    _cloud_cache[key] = (mtime, out)
    return out


def mark_ground(pts, lab, span_frac: float = 0.06, margin_frac: float = 0.015,
                iters: int = 300, seed: int = 0):
    """把最低处 z 方向的地面/盆土平面内点标为未标注(label=-1)。

    原始重建 z 即竖直向上（51 段验证），地面必然在 z 最低处：
    取底部候选带做 RANSAC 平面，平面以上 margin 以下的点判为地面。
    """
    z = pts[:, 2]
    span = float(z.max() - z.min())
    if span <= 0:
        return
    zbot = np.percentile(z, 2)
    cand = pts[z < zbot + span * span_frac]
    if len(cand) < 500:
        return
    rng = np.random.RandomState(seed)
    P = cand if len(cand) <= 30000 else cand[rng.choice(len(cand), 30000, replace=False)]
    thr = span * 0.01
    best_n, best_c, best_inl = None, None, 0
    for _ in range(iters):
        i, j, k = rng.randint(0, len(P), 3)
        nrm = np.cross(P[j] - P[i], P[k] - P[i])
        ln = np.linalg.norm(nrm)
        if ln < 1e-12:
            continue
        n = nrm / ln
        if abs(n[2]) < 0.8:      # 地面近平水平（z-up 坐标系）
            continue
        inl = int((np.abs((P - P[i]) @ n) < thr).sum())
        if inl > best_inl:
            best_n, best_c, best_inl = n, P[i], inl
    if best_n is None or best_inl < len(P) * 0.2:
        return
    if best_n[2] < 0:            # 保证法向朝上
        best_n = -best_n
    z0 = float(np.median(P[np.abs((P - best_c) @ best_n) < thr * 2] @ best_n))
    ground = (pts @ best_n) < z0 + span * margin_frac
    lab[ground] = -1.0


def cloud_bytes(seg):
    """uint32 n + n*7 f32 (x,y,z,label,r,g,b)。已旋转至 z 轴竖直向上。

    label=-1 = 未标注；rgb 来自 fused_cropped.ply 原色（与器官点云同点序）。
    """
    key = seg
    npz = os.path.join(RUNS, seg, "labeled_cloud.npz")
    ply = os.path.join(RECON, f"recon_{seg}", "dense", "fused_cropped.ply")
    if not os.path.exists(ply):
        return None
    mtime = os.path.getmtime(npz if os.path.exists(npz) else ply)
    if key in _cloud_cache and _cloud_cache[key][0] == mtime:
        return _cloud_cache[key][1]
    d = read_ply(ply)                       # xyz + rgb 原色
    pts = np.stack([d["x"], d["y"], d["z"]], 1).astype("f8")
    rgb = np.stack([d["red"], d["green"], d["blue"]], 1).astype("f4")
    lab = np.full(len(pts), -1.0)
    if os.path.exists(npz):
        z = np.load(npz)
        p2, l2 = z["points"], z["labels"]
        if len(p2) == len(pts) and np.abs(p2[:200] - pts[:200]).max() < 1e-4:
            lab = l2.astype("f8")           # 同点序，直接按索引 join
        else:                               # 点序不同 -> 最近邻 join（距离过远视为背景）
            from scipy.spatial import cKDTree
            dist, idx = cKDTree(pts).query(p2, k=1, workers=-1)
            thr = np.linalg.norm(pts.max(0) - pts.min(0)) * 0.03 + 1e-9
            ok = dist < thr
            lab = np.full(len(pts), -1.0)
            lab[idx[ok]] = l2[ok]
    # 原始 COLMAP 重建即 z 轴竖直（地面在 z 最低处，全部 51 段已验证）：
    # 不做任何旋转，identity 显示。地面/盆土在最低 z 带 RANSAC 出来后标为未标注，
    # 默认"只看中心植株"即自动隐藏，原色模式全量查看时仍显示真实地面颜色。
    mark_ground(pts, lab)
    n = len(pts)
    if n > CLOUD_CAP:
        idx = np.random.RandomState(0).choice(n, CLOUD_CAP, replace=False)
        pts, lab, rgb = pts[idx], lab[idx], rgb[idx]
    buf = io.BytesIO()
    buf.write(struct.pack("<I", len(pts)))
    buf.write(np.stack([pts[:, 0], pts[:, 1], pts[:, 2], lab,
                        rgb[:, 0], rgb[:, 1], rgb[:, 2]], 1).astype("f4").tobytes())
    out = buf.getvalue()
    _cloud_cache[key] = (mtime, out)
    return out


def read_ply(path):
    with open(path, "rb") as f:
        props, n = None, None
        props, n = [], None
        while True:
            parts = f.readline().decode().strip().split()
            if not parts:
                continue
            if parts[0] == "element" and parts[1] == "vertex":
                n = int(parts[2])
            elif parts[0] == "property":
                props.append((parts[1], parts[2]))
            elif parts[0] == "end_header":
                break
        tmap = {"float": "f4", "uchar": "u1", "double": "f8"}
        return np.fromfile(f, dtype=np.dtype([(nm, tmap[ty]) for ty, nm in props]), count=n)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        path = urllib.parse.unquote(u.path)
        try:
            if path in ("/", "/index.html"):
                with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                       "index.html"), "rb") as f:
                    self._send(200, f.read(), "text/html; charset=utf-8")
                return
            if path == "/viewer.html":
                with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                       "viewer.html"), "rb") as f:
                    self._send(200, f.read(), "text/html; charset=utf-8")
                return
            if path.startswith("/api/fullcloud/"):
                seg = path.split("/")[-1]
                body = full_cloud_bytes(seg)
                if body is None:
                    self._send(404, b"{}")
                else:
                    self._send(200, body, "application/octet-stream")
                return
            if path == "/api/segments":
                self._send(200, json.dumps(segments(), ensure_ascii=False).encode())
                return
            if path.startswith("/api/segment/"):
                seg = path.split("/")[-1]
                self._send(200, json.dumps(dict(
                    segment=seg, pheno=read_json(os.path.join(PHENO, seg + ".json")),
                    traits=load_traits(seg)), ensure_ascii=False).encode())
                return
            if path.startswith("/api/anchor/"):
                seg = path.split("/")[-1]
                d = read_json(os.path.join(PHENO, seg + ".json")) or {}
                ruler = d.get("ruler") or {}
                anchor, scale = ruler.get("anchor_xyz"), d.get("scale_m_per_unit")
                if anchor and scale:
                    self._send(200, json.dumps({
                        "anchor": anchor, "scale_m_per_unit": scale,
                        "plane_normal": ruler.get("plane_normal"),
                    }).encode())
                else:
                    self._send(404, b"{}")
                return
            if path.startswith("/api/cloud/"):
                seg = path.split("/")[-1]
                body = cloud_bytes(seg)
                if body is None:
                    self._send(404, b"{}")
                else:
                    self._send(200, body, "application/octet-stream")
                return
            if path.startswith("/api/img/pheno/"):
                seg = path.split("/")[-1]
                p = os.path.join(PHENO, seg + "_top.png")
                self._img(p)
                return
            if path.startswith("/api/img/results/"):
                name = path.split("/")[-1]
                if not name.endswith(".png"):
                    self._send(403, b"{}")
                    return
                self._img(os.path.join(RESULTS, name))
                return
            if path.startswith("/api/summary/"):
                name = path.split("/")[-1]
                if not name.endswith(".csv"):
                    self._send(403, b"{}")
                    return
                with open(os.path.join(RESULTS, name), "rb") as f:
                    self._send(200, f.read(), "text/csv; charset=utf-8")
                return
            self._send(404, b"{}")
        except Exception as e:
            self._send(500, json.dumps({"error": str(e)}).encode())

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        try:
            if u.path == "/api/snap":
                n = int(self.headers.get("Content-Length") or 0)
                if n > 0:
                    body = self.rfile.read(n)
                else:   # chunked 传输：按 chunked 协议读
                    body = b""
                    while True:
                        line = self.rfile.readline().strip()
                        if not line:
                            continue
                        sz = int(line.split(b";")[0], 16)
                        if sz == 0:
                            self.rfile.readline()
                            break
                        body += self.rfile.read(sz)
                        self.rfile.readline()
                out = os.path.join(RESULTS, "_panel_snap.png")
                with open(out, "wb") as f:
                    f.write(body)
                self._send(200, json.dumps({"ok": True, "file": out}).encode())
                return
            self._send(404, b"{}")
        except Exception as e:
            self._send(500, json.dumps({"error": str(e)}).encode())

    def _img(self, p):
        if os.path.exists(p):
            with open(p, "rb") as f:
                self._send(200, f.read(), "image/png")
        else:
            self._send(404, b"{}")


def main():
    with ThreadingHTTPServer(("127.0.0.1", PORT), H) as srv:
        print(f"GeoProMatch panel: http://localhost:{PORT}  (panel)", flush=True)
        srv.serve_forever()


if __name__ == "__main__":
    main()
