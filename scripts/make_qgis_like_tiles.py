#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把单波段 InSAR 速率 GeoTIFF 生成为 Leaflet/XYZ 瓦片。
这个版本不再用单张 ImageOverlay 拉伸整幅图，而是按 Web Mercator 瓦片网格逐瓦片采样，
因此和网页底图的道路/海岸线/河网更容易对齐。
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Tuple

import numpy as np
import rasterio
from PIL import Image
from pyproj import Transformer
from rasterio.warp import transform_bounds

ORIGIN_SHIFT = 20037508.342789244
TILE_SIZE = 256
WEB_MERCATOR = "EPSG:3857"
WGS84 = "EPSG:4326"

# 接近你 QGIS 截图的单波段伪彩色：蓝/青 -> 绿色/黄绿 -> 黄/橙/红，绿色段更宽。
COLOR_STOPS = [
    (0.00, (46, 18, 209, 255)),
    (0.10, (48, 92, 228, 255)),
    (0.20, (96, 170, 235, 255)),
    (0.30, (128, 208, 176, 255)),
    (0.40, (104, 198, 112, 255)),
    (0.50, (110, 210, 90, 255)),
    (0.60, (130, 220, 92, 255)),
    (0.70, (172, 229, 105, 255)),
    (0.80, (231, 214, 92, 255)),
    (0.90, (242, 150, 72, 255)),
    (1.00, (230, 74, 50, 255)),
]


def xyz_tile_range(bounds_3857: Tuple[float, float, float, float], zoom: int) -> Tuple[int, int, int, int]:
    minx, miny, maxx, maxy = bounds_3857
    n = 2 ** zoom
    x0 = math.floor((minx + ORIGIN_SHIFT) / (2 * ORIGIN_SHIFT) * n)
    x1 = math.floor((maxx + ORIGIN_SHIFT) / (2 * ORIGIN_SHIFT) * n)
    y0 = math.floor((ORIGIN_SHIFT - maxy) / (2 * ORIGIN_SHIFT) * n)
    y1 = math.floor((ORIGIN_SHIFT - miny) / (2 * ORIGIN_SHIFT) * n)
    return max(0, x0), min(n - 1, x1), max(0, y0), min(n - 1, y1)


def xyz_tile_bounds(x: int, y: int, zoom: int) -> Tuple[float, float, float, float]:
    n = 2 ** zoom
    span = 2 * ORIGIN_SHIFT / n
    minx = -ORIGIN_SHIFT + x * span
    maxx = -ORIGIN_SHIFT + (x + 1) * span
    maxy = ORIGIN_SHIFT - y * span
    miny = ORIGIN_SHIFT - (y + 1) * span
    return minx, miny, maxx, maxy


def make_lut(stops=COLOR_STOPS, n=256) -> np.ndarray:
    xs = np.array([s[0] for s in stops], dtype=np.float32)
    cols = np.array([s[1] for s in stops], dtype=np.float32)
    q = np.linspace(0, 1, n, dtype=np.float32)
    lut = np.zeros((n, 4), dtype=np.uint8)
    for c in range(4):
        lut[:, c] = np.clip(np.interp(q, xs, cols[:, c]), 0, 255).astype(np.uint8)
    return lut


def colorize(arr: np.ndarray, vmin: float, vmax: float, lut: np.ndarray) -> np.ndarray:
    valid = np.isfinite(arr)
    out = np.zeros((arr.shape[0], arr.shape[1], 4), dtype=np.uint8)
    if vmax <= vmin or not valid.any():
        return out
    scaled = np.clip((arr[valid] - vmin) / (vmax - vmin), 0, 1)
    idx = (scaled * 255).astype(np.uint8)
    out[valid] = lut[idx]
    return out


def render_tile(src_arr, inv, transformer, x: int, y: int, z: int, vmin: float, vmax: float, lut: np.ndarray) -> np.ndarray:
    minx, miny, maxx, maxy = xyz_tile_bounds(x, y, z)
    # Web Mercator 像元中心坐标
    px = (maxx - minx) / TILE_SIZE
    py = (maxy - miny) / TILE_SIZE
    xs = minx + (np.arange(TILE_SIZE, dtype=np.float64) + 0.5) * px
    ys = maxy - (np.arange(TILE_SIZE, dtype=np.float64) + 0.5) * py
    X, Y = np.meshgrid(xs, ys)

    # 从网页坐标反算到 tif 的原始坐标系，再按 tif 的仿射变换取最近邻像元。
    sx, sy = transformer.transform(X, Y)
    c, r = inv * (sx, sy)
    ci = np.floor(c).astype(np.int64)
    ri = np.floor(r).astype(np.int64)

    valid = (ri >= 0) & (ri < src_arr.shape[0]) & (ci >= 0) & (ci < src_arr.shape[1])
    vals = np.full((TILE_SIZE, TILE_SIZE), np.nan, dtype=np.float32)
    if valid.any():
        sampled = src_arr[ri[valid], ci[valid]]
        vals[valid] = sampled
    return colorize(vals, vmin, vmax, lut)


def main(tif_path: str, out_dir: str, min_zoom=7, max_zoom=12, stretch="full"):
    tif_path = str(tif_path)
    out_dir = Path(out_dir)
    tiles_dir = out_dir / "tiles"
    assets_dir = out_dir / "assets"
    data_dir = out_dir / "data"
    tiles_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    lut = make_lut()
    with rasterio.open(tif_path) as src:
        if src.crs is None:
            raise RuntimeError("GeoTIFF 没有 CRS，无法和网页底图对齐。")
        arr = src.read(1).astype(np.float32)
        # nan / inf 均作为透明区域
        values = arr[np.isfinite(arr)]
        if values.size == 0:
            raise RuntimeError("没有读取到有效像元。")
        data_min = float(np.nanmin(values))
        data_max = float(np.nanmax(values))
        p1, p2, p5, p50, p95, p98, p99 = [float(x) for x in np.nanpercentile(values, [1, 2, 5, 50, 95, 98, 99])]
        if stretch == "p2p98":
            vmin, vmax = p2, p98
        elif stretch == "symmetric_p2p98":
            m = max(abs(p2), abs(p98)); vmin, vmax = -m, m
        else:
            vmin, vmax = data_min, data_max

        bounds_3857 = transform_bounds(src.crs, WEB_MERCATOR, *src.bounds, densify_pts=64)
        bounds_4326 = transform_bounds(src.crs, WGS84, *src.bounds, densify_pts=64)
        transformer = Transformer.from_crs(WEB_MERCATOR, src.crs, always_xy=True)
        inv = ~src.transform

        created = 0
        valid_tiles_by_zoom = {}
        candidate_tiles_by_zoom = {}
        for z in range(min_zoom, max_zoom + 1):
            x0, x1, y0, y1 = xyz_tile_range(bounds_3857, z)
            valid_count = 0
            candidate_count = int((x1 - x0 + 1) * (y1 - y0 + 1))
            for x in range(x0, x1 + 1):
                tile_x_dir = tiles_dir / str(z) / str(x)
                for y in range(y0, y1 + 1):
                    rgba = render_tile(arr, inv, transformer, x, y, z, vmin, vmax, lut)
                    if rgba[..., 3].max() == 0:
                        continue
                    tile_x_dir.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(rgba, mode="RGBA").save(tile_x_dir / f"{y}.png", optimize=False, compress_level=2)
                    valid_count += 1
                    created += 1
            valid_tiles_by_zoom[str(z)] = int(valid_count)
            candidate_tiles_by_zoom[str(z)] = candidate_count
            print(f"zoom {z}: {valid_count}/{candidate_count} tiles")

        Image.new("RGBA", (TILE_SIZE, TILE_SIZE), (0, 0, 0, 0)).save(assets_dir / "blank.png")

        legend = np.zeros((36, 512, 4), dtype=np.uint8)
        for i in range(512):
            legend[:, i, :] = lut[int(i / 511 * 255)]
        Image.fromarray(legend, mode="RGBA").save(assets_dir / "legend_qgis_like.png")

        # 生成与 QGIS 截图接近的整幅预览图，便于检查颜色。
        scale = max(1, math.ceil(src.width / 2200))
        preview = arr[::scale, ::scale]
        preview_rgba = colorize(preview, vmin, vmax, lut)
        Image.fromarray(preview_rgba, mode="RGBA").save(assets_dir / "velocity_preview_qgis_like.png", optimize=False, compress_level=2)

        meta = {
            "title": "InSAR Velocity Map",
            "source_tif": os.path.basename(tif_path),
            "crs": str(src.crs),
            "width": int(src.width),
            "height": int(src.height),
            "bounds_4326": {"west": float(bounds_4326[0]), "south": float(bounds_4326[1]), "east": float(bounds_4326[2]), "north": float(bounds_4326[3])},
            "leaflet_bounds": [[float(bounds_4326[1]), float(bounds_4326[0])], [float(bounds_4326[3]), float(bounds_4326[2])]],
            "data_statistics": {"min": data_min, "max": data_max, "p01": p1, "p02": p2, "p05": p5, "median": p50, "p95": p95, "p98": p98, "p99": p99},
            "color_stretch": {"mode": stretch, "vmin": float(vmin), "vmax": float(vmax), "description": "full 表示按 GeoTIFF 有效像元最小值/最大值渲染。"},
            "tiles": {"scheme": "XYZ", "min_zoom": int(min_zoom), "max_native_zoom": int(max_zoom), "tile_size": TILE_SIZE, "created_tiles": int(created), "valid_tiles_by_zoom": valid_tiles_by_zoom, "candidate_tiles_by_zoom": candidate_tiles_by_zoom},
            "display": {"default_opacity": 1.0, "default_basemap": "CARTO Positron", "color_style": "QGIS-like ramp with a broader green mid-range"},
        }
        with open(data_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"Done. Created {created} tiles.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("tif")
    parser.add_argument("out_dir", nargs="?", default=".")
    parser.add_argument("--min-zoom", type=int, default=7)
    parser.add_argument("--max-zoom", type=int, default=12)
    parser.add_argument("--stretch", choices=["full", "p2p98", "symmetric_p2p98"], default="full")
    args = parser.parse_args()
    main(args.tif, args.out_dir, args.min_zoom, args.max_zoom, args.stretch)
