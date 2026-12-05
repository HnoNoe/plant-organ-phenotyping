"""稠密点云（COLMAP fused.ply）读取。

binary_little_endian PLY，属性表驱动解析，与 COLMAP stereo_fusion 输出兼容。
"""
from __future__ import annotations

import numpy as np

_TMAP = {"float": "f4", "uchar": "u1", "double": "f8",
         "int": "i4", "uint": "u4", "short": "i2", "char": "i1"}


def read_ply(path: str) -> np.ndarray:
    """读取 fused.ply，返回结构化数组（x/y/z/red/green/blue 等字段）。"""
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
        dtype = np.dtype([(nm, _TMAP[ty]) for ty, nm in props])
        return np.fromfile(f, dtype=dtype, count=n)


def vertex_count(path: str) -> int | None:
    """只读头部取顶点数（大文件快速统计用）。"""
    with open(path, "rb") as f:
        for _ in range(4000):
            parts = f.readline().decode().strip().split()
            if len(parts) == 3 and parts[0] == "element" and parts[1] == "vertex":
                return int(parts[2])
            if parts and parts[0] == "end_header":
                return None
    return None


def write_ply(path: str, arr: np.ndarray) -> None:
    """写 binary_little_endian PLY（字段名/类型取自结构化数组 dtype）。

    与 read_ply 互逆：x/y/z(f4) + red/green/blue(u1) 等字段按 dtype 顺序写出。
    """
    ty_map = {"<f4": "float", "<f8": "double", "|u1": "uchar",
              "<i4": "int", "<u4": "uint", "<i2": "short", "|i1": "char"}
    arr = arr.astype(arr.dtype.newbyteorder("<"))
    with open(path, "wb") as f:
        f.write(b"ply\nformat binary_little_endian 1.0\n")
        f.write(f"element vertex {len(arr)}\n".encode())
        for (nm, dt) in arr.dtype.descr:
            f.write(f"property {ty_map[np.dtype(dt).str]} {nm}\n".encode())
        f.write(b"end_header\n")
        arr.tofile(f)
