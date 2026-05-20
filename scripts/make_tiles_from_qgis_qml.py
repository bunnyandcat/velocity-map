#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
根据 QGIS 导出的 .qml 单波段伪彩色样式，生成 Leaflet/XYZ 网页瓦片。
颜色节点直接读取 qml 中 <colorrampshader><item .../>，尽量保持和 QGIS 一致。
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Tuple
import xml.etree.ElementTree as ET

import numpy as np
import rasterio
from PIL import Image
from pyproj import Transformer
from rasterio.warp import transform_bounds

ORIGIN_SHIFT = 20037508.342789244
TILE_SIZE = 256
WEB_MERCATOR = "EPSG:3857"
WGS84 = "EPSG:4326"


def hex_to_rgba(hex_color: str, alpha: int = 255):
    hex_color = hex_color.strip().lstrip("#")
    if len(hex_color) == 6:
        r = int(hex_color[0:2], 16)
        g = int(hex_color[2:4], 16)
        b = int(hex_color[4:6], 16)
        return r, g, b, int(alpha)
    if len(hex_color) == 8:
        r = int(hex_color[0:2], 16)
        g = int(hex_color[2:4], 16)
        b = int(hex_color[4:6], 16)
        a = int(hex_color[6:8], 16)
        return r, g, b, a
    raise ValueError(f"无法解析颜色: {hex_color}")


def parse_qml_colormap(qml_path: str):
    root = ET.parse(qml_path).getroot()
    renderer = root.find(".//rasterrenderer")
    shader = root.find(".//colorrampshader")

    if renderer is None or shader is None:
        raise RuntimeError("qml 中没有找到 rasterrenderer / colorrampshader。")

    items = root.findall(".//colorrampshader/item")
    if not items:
        raise RuntimeError("qml 中没有找到颜色 item。")

    values = []
    colors = []
    for item in items:
        value = float(item.attrib["value"])
        alpha = int(float(item.attrib.get("alpha", "255")))
        color = item.attrib["color"]
        values.append(value)
        colors.append(hex_to_rgba(color, alpha))

    values = np.asarray(values, dtype=np.float32)
    colors = np.asarray(colors, dtype=np.float32)

    order = np.argsort(values)
    values = values[order]
    colors = colors[order]

    qml_min = float(shader.attrib.get("minimumValue", renderer.attrib.get("classificationMin", values[0])))
    qml_max = float(shader.attrib.get("maximumValue", renderer.attrib.get("classificationMax", values[-1])))

    return {
        "values": values,
        "colors": colors,
        "qml_min": qml_min,
        "qml_max": qml_max,
        "renderer": dict(renderer.attrib),
        "shader": dict(shader.attrib),
        "item_count": int(len(values)),
        "first_color": "#{:02x}{:02x}{:02x}".format(*colors[0, :3].astype(int)),
        "middle_color": "#{:02x}{:02x}{:02x}".format(*colors[len(colors)//2, :3].astype(int)),
        "last_color": "#{:02x}{:02x}{:02x}".format(*colors[-1, :3].astype(int)),
    }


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


def colorize(arr: np.ndarray, values: np.ndarray, colors: np.ndarray, clip: bool = False) -> np.ndarray:
    valid = np.isfinite(arr)
    out = np.zeros((arr.shape[0], arr.shape[1], 4), dtype=np.uint8)

    if not valid.any():
        return out

    vals = arr[valid].astype(np.float32)

    if clip:
        in_range = (vals >= values[0]) & (vals <= values[-1])
    else:
        in_range = np.ones(vals.shape, dtype=bool)

    if not in_range.any():
        return out

    vals2 = np.clip(vals[in_range], values[0], values[-1])

    rgba = np.zeros((vals2.size, 4), dtype=np.float32)
    for c in range(4):
        rgba[:, c] = np.interp(vals2, values, colors[:, c])

    valid_indices = np.where(valid)
    rr = valid_indices[0][in_range]
    cc = valid_indices[1][in_range]
    out[rr, cc] = np.clip(rgba, 0, 255).astype(np.uint8)
    return out


def render_tile(src_arr, inv, transformer, x: int, y: int, z: int, cmap: dict) -> np.ndarray:
    minx, miny, maxx, maxy = xyz_tile_bounds(x, y, z)
    px = (maxx - minx) / TILE_SIZE
    py = (maxy - miny) / TILE_SIZE

    xs = minx + (np.arange(TILE_SIZE, dtype=np.float64) + 0.5) * px
    ys = maxy - (np.arange(TILE_SIZE, dtype=np.float64) + 0.5) * py
    X, Y = np.meshgrid(xs, ys)

    sx, sy = transformer.transform(X, Y)
    c, r = inv * (sx, sy)

    ci = np.floor(c).astype(np.int64)
    ri = np.floor(r).astype(np.int64)

    valid = (ri >= 0) & (ri < src_arr.shape[0]) & (ci >= 0) & (ci < src_arr.shape[1])
    vals = np.full((TILE_SIZE, TILE_SIZE), np.nan, dtype=np.float32)

    if valid.any():
        vals[valid] = src_arr[ri[valid], ci[valid]]

    return colorize(vals, cmap["values"], cmap["colors"], clip=False)


def write_legend(assets_dir: Path, cmap: dict):
    w, h = 512, 36
    gradient_values = np.linspace(cmap["values"][0], cmap["values"][-1], w, dtype=np.float32)
    rgba_line = np.zeros((w, 4), dtype=np.float32)
    for c in range(4):
        rgba_line[:, c] = np.interp(gradient_values, cmap["values"], cmap["colors"][:, c])
    legend = np.repeat(np.clip(rgba_line, 0, 255).astype(np.uint8)[None, :, :], h, axis=0)
    Image.fromarray(legend, mode="RGBA").save(assets_dir / "legend_qgis_qml.png")


def main(tif_path: str, qml_path: str, out_dir: str, min_zoom=7, max_zoom=11):
    out_dir = Path(out_dir)
    tiles_dir = out_dir / "tiles"
    assets_dir = out_dir / "assets"
    data_dir = out_dir / "data"

    if tiles_dir.exists():
        import shutil
        shutil.rmtree(tiles_dir)

    tiles_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    cmap = parse_qml_colormap(qml_path)

    with rasterio.open(tif_path) as src:
        if src.crs is None:
            raise RuntimeError("GeoTIFF 没有 CRS，无法和网页底图对齐。")

        arr = src.read(1).astype(np.float32)
        if src.nodata is not None:
            arr[arr == src.nodata] = np.nan
        arr[~np.isfinite(arr)] = np.nan

        values_valid = arr[np.isfinite(arr)]
        if values_valid.size == 0:
            raise RuntimeError("没有读取到有效像元。")

        data_min = float(np.nanmin(values_valid))
        data_max = float(np.nanmax(values_valid))
        percentiles = [float(x) for x in np.nanpercentile(values_valid, [1, 2, 5, 50, 95, 98, 99])]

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
                    rgba = render_tile(arr, inv, transformer, x, y, z, cmap)
                    if rgba[..., 3].max() == 0:
                        continue
                    tile_x_dir.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(rgba, mode="RGBA").save(
                        tile_x_dir / f"{y}.png",
                        optimize=False,
                        compress_level=2
                    )
                    valid_count += 1
                    created += 1

            valid_tiles_by_zoom[str(z)] = int(valid_count)
            candidate_tiles_by_zoom[str(z)] = candidate_count
            print(f"zoom {z}: {valid_count}/{candidate_count} tiles")

        Image.new("RGBA", (TILE_SIZE, TILE_SIZE), (0, 0, 0, 0)).save(assets_dir / "blank.png")
        write_legend(assets_dir, cmap)

        scale = max(1, math.ceil(src.width / 2200))
        preview = arr[::scale, ::scale]
        preview_rgba = colorize(preview, cmap["values"], cmap["colors"], clip=False)
        Image.fromarray(preview_rgba, mode="RGBA").save(
            assets_dir / "velocity_preview_qgis_qml.png",
            optimize=False,
            compress_level=2
        )

        meta = {
            "title": "InSAR Velocity Map",
            "source_tif": os.path.basename(tif_path),
            "source_qml": os.path.basename(qml_path),
            "crs": str(src.crs),
            "width": int(src.width),
            "height": int(src.height),
            "bounds_4326": {
                "west": float(bounds_4326[0]),
                "south": float(bounds_4326[1]),
                "east": float(bounds_4326[2]),
                "north": float(bounds_4326[3])
            },
            "leaflet_bounds": [
                [float(bounds_4326[1]), float(bounds_4326[0])],
                [float(bounds_4326[3]), float(bounds_4326[2])]
            ],
            "data_statistics": {
                "min": data_min,
                "max": data_max,
                "p01": percentiles[0],
                "p02": percentiles[1],
                "p05": percentiles[2],
                "median": percentiles[3],
                "p95": percentiles[4],
                "p98": percentiles[5],
                "p99": percentiles[6]
            },
            "color_stretch": {
                "mode": "QGIS QML singleband pseudocolor",
                "vmin": float(cmap["values"][0]),
                "vmax": float(cmap["values"][-1]),
                "qml_minimumValue": float(cmap["qml_min"]),
                "qml_maximumValue": float(cmap["qml_max"]),
                "item_count": cmap["item_count"],
                "first_color": cmap["first_color"],
                "middle_color": cmap["middle_color"],
                "last_color": cmap["last_color"]
            },
            "tiles": {
                "scheme": "XYZ",
                "min_zoom": int(min_zoom),
                "max_native_zoom": int(max_zoom),
                "tile_size": TILE_SIZE,
                "created_tiles": int(created),
                "valid_tiles_by_zoom": valid_tiles_by_zoom,
                "candidate_tiles_by_zoom": candidate_tiles_by_zoom
            },
            "display": {
                "default_opacity": 1.0,
                "default_basemap": "CARTO Positron",
                "color_style": "Directly parsed from QGIS .qml colorrampshader items"
            }
        }

        with open(data_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"Done. Created {created} tiles.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("tif")
    parser.add_argument("qml")
    parser.add_argument("out_dir", nargs="?", default=".")
    parser.add_argument("--min-zoom", type=int, default=7)
    parser.add_argument("--max-zoom", type=int, default=11)
    args = parser.parse_args()
    main(args.tif, args.qml, args.out_dir, args.min_zoom, args.max_zoom)
