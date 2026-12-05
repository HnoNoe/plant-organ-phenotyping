"""生成交互式点云查看器 HTML（内嵌 base64 降采样数据，双击即开）。

用法：
  python tools/gen_viewer.py out.html "标题" fused1.ply [fused2.ply ...]

每朵云降采样到 12 万点，Three.js r128 + OrbitControls 走 CDN。
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np  # noqa: E402

from organ_phenotyping.geometry.point_cloud import read_ply  # noqa: E402

TEMPLATE = """<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8"><title>__TITLE__</title>
<style>body{margin:0;background:#111}#info{position:fixed;top:8px;left:8px;color:#7f7;font:13px monospace;white-space:pre}</style>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/build/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
</head><body><div id="info">__TITLE__\n左键旋转 / 右键平移 / 滚轮缩放</div><script>
const clouds = __DATA__;
const scene = new THREE.Scene();
const renderer = new THREE.WebGLRenderer({antialias:true});
renderer.setSize(innerWidth, innerHeight); document.body.appendChild(renderer.domElement);
const camera = new THREE.PerspectiveCamera(60, innerWidth/innerHeight, 0.01, 1000);
let cx=0, cy=0, cz=0, n=0;
for (const c of clouds){cx+=c.center[0]; cy+=c.center[1]; cz+=c.center[2]; n++;}
cx/=n; cy/=n; cz/=n;
camera.position.set(cx+2, cy+2, cz+2);
const controls = new THREE.OrbitControls(camera, renderer.domElement);
controls.target.set(cx, cy, cz);
for (const c of clouds){
  const pos = new Float32Array(Uint8Array.from(atob(c.pos), ch=>ch.charCodeAt(0)).buffer);
  const col = new Uint8Array(Uint8Array.from(atob(c.col), ch=>ch.charCodeAt(0)).buffer);
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('color', new THREE.BufferAttribute(col, 3, true));
  const m = new THREE.PointsMaterial({size:0.01, vertexColors:true});
  scene.add(new THREE.Points(g, m));
}
scene.add(new THREE.AxesHelper(0.5));
(function anim(){requestAnimationFrame(anim); controls.update(); renderer.render(scene, camera);})();
addEventListener('resize', ()=>{camera.aspect=innerWidth/innerHeight; camera.updateProjectionMatrix(); renderer.setSize(innerWidth, innerHeight);});
</script></body></html>"""


def embed(ply: str, n: int = 120000) -> dict:
    d = read_ply(ply)
    x, y, z = d["x"].astype("f4"), d["y"].astype("f4"), d["z"].astype("f4")
    r, g, b = d["red"], d["green"], d["blue"]
    n0 = len(x)
    if n0 > n:
        idx = np.random.RandomState(0).choice(n0, n, replace=False)
        x, y, z, r, g, b = x[idx], y[idx], z[idx], r[idx], g[idx], b[idx]
    pos = np.stack([x, y, z], axis=1).tobytes()
    col = np.stack([r, g, b], axis=1).tobytes()
    seg = os.path.basename(os.path.dirname(os.path.dirname(ply)))
    return dict(seg=seg, n=len(x),
                center=[float(x.mean()), float(y.mean()), float(z.mean())],
                pos=base64.b64encode(pos).decode(),
                col=base64.b64encode(col).decode())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("title")
    ap.add_argument("ply", nargs="+")
    args = ap.parse_args()

    clouds = [dict(**embed(p)) for p in args.ply]
    html = TEMPLATE.replace("__TITLE__", args.title).replace(
        "__DATA__", json.dumps(clouds))
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"saved {args.out} {len(html)/1e6:.1f} MB")


if __name__ == "__main__":
    main()
