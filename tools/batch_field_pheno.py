"""Batch population-level phenotyping for COLMAP fused point clouds.

For each fused.ply (RGB point cloud from tools/scan_video.py or scan-anything-3d):
  1. green mask isolates plant points from soil/background
  2. 2 cm top-view grid + connected components splits individual plants
  3. per-plant traits: point count, footprint area, centroid, height (P95-P5)
  4. per-segment traits: green point count, plant count, canopy cover, z span

Outputs: summary.csv (one row per segment), plants.csv (one row per plant),
and a top-view PNG with red crosses at detected plant centroids per segment.

Note: SfM scale is relative unless a scale bar is present in the scene;
treat absolute numbers as comparable within one reconstruction.

Usage:
  python tools/batch_field_pheno.py --pattern "recon_*/dense/fused.ply" --out results_field
"""
import argparse, glob, os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage


def read_ply(path):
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
        tmap = {"float": "f4", "uchar": "u1", "double": "f8",
                "int": "i4", "uint": "u4", "short": "i2"}
        return np.fromfile(f, dtype=np.dtype([(nm, tmap[ty]) for ty, nm in props]), count=n)


def analyze(ply, out_png, name, cell=0.02, min_area_m2=0.002):
    d = read_ply(ply)
    x, y, z = d["x"].astype("f8"), d["y"].astype("f8"), d["z"].astype("f8")
    r, g, b = d["red"].astype("f8"), d["green"].astype("f8"), d["blue"].astype("f8")
    green = (g > r * 1.15) & (g > b * 1.15) & (g > 40)
    xs, ys, zs = x[green], y[green], z[green]
    if len(xs) < 5000:
        return None
    keep = (xs > np.percentile(xs, 1)) & (xs < np.percentile(xs, 99)) & \
           (ys > np.percentile(ys, 1)) & (ys < np.percentile(ys, 99)) & \
           (zs > np.percentile(zs, 0.5)) & (zs < np.percentile(zs, 99.5))
    xs, ys, zs = xs[keep], ys[keep], zs[keep]

    x0, y0 = xs.min(), ys.min()
    gx = ((xs - x0) / cell).astype(int)
    gy = ((ys - y0) / cell).astype(int)
    H = np.zeros((gx.max() + 1, gy.max() + 1), dtype=np.int32)
    np.add.at(H, (gx, gy), 1)
    occ = H >= 3
    lab, nlab = ndimage.label(occ, structure=np.ones((3, 3)))
    sizes = ndimage.sum(occ, lab, range(1, nlab + 1))
    plants = []
    for i in range(1, nlab + 1):
        if sizes[i - 1] * cell * cell < min_area_m2:
            continue
        m = lab[gx, gy] == i
        px, py, pz = xs[m], ys[m], zs[m]
        plants.append(dict(
            n_pts=int(m.sum()),
            area_cm2=round(float(sizes[i - 1]) * cell * cell * 1e4, 1),
            cx=round(float(px.mean()), 3), cy=round(float(py.mean()), 3),
            h_min=round(float(pz.min()), 3), h_max=round(float(pz.max()), 3),
            height=round(float(np.percentile(pz, 95) - np.percentile(pz, 5)), 3)))
    plants.sort(key=lambda p: -p["n_pts"])
    cover = float(occ.sum()) * cell * cell

    n = len(xs)
    idx = np.random.RandomState(0).choice(n, min(80000, n), replace=False)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(xs[idx], ys[idx], s=0.5, c="g", alpha=0.4)
    for p in plants:
        ax.plot(p["cx"], p["cy"], "r+", ms=8)
    ax.set_aspect("equal"); ax.set_title(f"{name}: {len(plants)} plants")
    ax.set_xlabel("m"); ax.set_ylabel("m")
    fig.tight_layout(); fig.savefig(out_png, dpi=100); plt.close(fig)

    return dict(segment=name, green_pts=int(green.sum()), kept_pts=len(xs),
                n_plants=len(plants), cover_m2=round(cover, 2),
                z_range=round(float(zs.max() - zs.min()), 3), plants=plants)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", required=True,
                    help='glob, e.g. "recon_*/dense/fused.ply" (quote it)')
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip segments whose <name>_top.png already exists in out")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rows, all_plants = [], []
    for ply in sorted(glob.glob(os.path.expanduser(args.pattern))):
        seg = os.path.basename(os.path.dirname(os.path.dirname(ply)))
        png = os.path.join(args.out, f"{seg}_top.png")
        if args.skip_existing and os.path.exists(png):
            continue
        print("analyzing", seg, flush=True)
        res = analyze(ply, png, seg)
        if not res:
            continue
        rows.append({k: res[k] for k in
                     ("segment", "green_pts", "kept_pts", "n_plants", "cover_m2", "z_range")})
        for rank, p in enumerate(res["plants"], 1):
            all_plants.append(dict(segment=seg, rank=rank, **p))

    mode = "a" if args.skip_existing else "w"
    with open(os.path.join(args.out, "summary.csv"), mode, newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else
                           ["segment", "green_pts", "kept_pts", "n_plants", "cover_m2", "z_range"])
        if mode == "w":
            w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out, "plants.csv"), mode, newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_plants[0].keys()) if all_plants else
                           ["segment", "rank", "n_pts", "area_cm2", "cx", "cy",
                            "h_min", "h_max", "height"])
        if mode == "w":
            w.writeheader()
        w.writerows(all_plants)
    print(f"done: {len(rows)} segments, {len(all_plants)} plants")


if __name__ == "__main__":
    main()
