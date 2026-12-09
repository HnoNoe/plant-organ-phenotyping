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


def cloud_bytes(seg):
    """uint32 n + n*4 f32 (x,y,z,label)；label=-1 表示未标注（无器官产物时）。"""
    key = seg
    npz = os.path.join(RUNS, seg, "labeled_cloud.npz")
    ply = os.path.join(RECON, f"recon_{seg}", "dense", "fused_cropped.ply")
    src = npz if os.path.exists(npz) else ply
    if not src:
        return None
    mtime = os.path.getmtime(src)
    if key in _cloud_cache and _cloud_cache[key][0] == mtime:
        return _cloud_cache[key][1]
    if src.endswith(".npz"):
        d = np.load(src)
        pts, lab = d["points"].astype("f4"), d["labels"].astype("f4")
    else:
        pts, lab = read_ply_xyz(src), None
    n = len(pts)
    if n > CLOUD_CAP:
        idx = np.random.RandomState(0).choice(n, CLOUD_CAP, replace=False)
        pts = pts[idx]
        lab = lab[idx] if lab is not None else None
    if lab is None:
        lab = np.full(len(pts), -1.0, dtype="f4")
    buf = io.BytesIO()
    buf.write(struct.pack("<I", len(pts)))
    buf.write(np.stack([pts[:, 0], pts[:, 1], pts[:, 2], lab], 1).tobytes())
    out = buf.getvalue()
    _cloud_cache[key] = (mtime, out)
    return out


def read_ply_xyz(path):
    import numpy as np
    with open(path, "rb") as f:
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
        arr = np.fromfile(f, dtype=np.dtype([(nm, tmap[ty]) for ty, nm in props]), count=n)
        return np.stack([arr["x"], arr["y"], arr["z"]], 1).astype("f4")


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
            if path == "/api/segments":
                self._send(200, json.dumps(segments(), ensure_ascii=False).encode())
                return
            if path.startswith("/api/segment/"):
                seg = path.split("/")[-1]
                self._send(200, json.dumps(dict(
                    segment=seg, pheno=read_json(os.path.join(PHENO, seg + ".json")),
                    traits=load_traits(seg)), ensure_ascii=False).encode())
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
                n = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(n)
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
