#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
根据 QGIS 的 qml 色带生成网页瓦片，但对中间绿色区间做轻微加宽，
并整体略微压低亮度，使结果更接近用户期望的网页显示效果。
"""
from __future__ import annotations

import json, math, os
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
WEB_MERCATOR = 'EPSG:3857'
WGS84 = 'EPSG:4326'


def hex_to_rgba(hex_color: str, alpha: int = 255):
    hex_color = hex_color.strip().lstrip('#')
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
    raise ValueError(f'无法解析颜色: {hex_color}')


def parse_qml_colormap(qml_path: str):
    root = ET.parse(qml_path).getroot()
    renderer = root.find('.//rasterrenderer')
    shader = root.find('.//colorrampshader')
    items = root.findall('.//colorrampshader/item')
    if renderer is None or shader is None or not items:
        raise RuntimeError('qml 中没有找到有效的 rasterrenderer / colorrampshader / item。')

    values, colors = [], []
    for item in items:
        values.append(float(item.attrib['value']))
        alpha = int(float(item.attrib.get('alpha', '255')))
        colors.append(hex_to_rgba(item.attrib['color'], alpha))

    values = np.asarray(values, dtype=np.float32)
    colors = np.asarray(colors, dtype=np.float32)
    order = np.argsort(values)
    values = values[order]
    colors = colors[order]

    qml_min = float(shader.attrib.get('minimumValue', renderer.attrib.get('classificationMin', values[0])))
    qml_max = float(shader.attrib.get('maximumValue', renderer.attrib.get('classificationMax', values[-1])))

    # 寻找“最绿”的节点，作为中间绿色扩展中心
    rgb = colors[:, :3]
    green_score = rgb[:, 1] - 0.5 * (rgb[:, 0] + rgb[:, 2])
    green_idx = int(np.argmax(green_score))
    green_value = float(values[green_idx])
    green_rgb = tuple(int(x) for x in rgb[green_idx])

    return {
        'values': values,
        'colors': colors,
        'qml_min': qml_min,
        'qml_max': qml_max,
        'item_count': int(len(values)),
        'green_idx': green_idx,
        'green_value': green_value,
        'green_rgb': green_rgb,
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


def warp_to_green_mid(vals: np.ndarray, vmin: float, vmax: float, green_value: float, gamma_left=0.78, gamma_right=0.78):
    """把数值映射往绿色中心轻微拉拢，使绿色区间更宽。"""
    x = (vals - vmin) / (vmax - vmin)
    x = np.clip(x, 0.0, 1.0)
    c = (green_value - vmin) / (vmax - vmin)
    c = float(np.clip(c, 0.05, 0.95))

    out = np.empty_like(x)
    left = x <= c
    if np.any(left):
        out[left] = c * np.power(np.clip(x[left] / c, 0.0, 1.0), gamma_left)
    if np.any(~left):
        out[~left] = 1.0 - (1.0 - c) * np.power(np.clip((1.0 - x[~left]) / (1.0 - c), 0.0, 1.0), gamma_right)
    return out * (vmax - vmin) + vmin


def colorize(arr: np.ndarray, cmap: dict) -> np.ndarray:
    valid = np.isfinite(arr)
    out = np.zeros((arr.shape[0], arr.shape[1], 4), dtype=np.uint8)
    if not valid.any():
        return out

    vals = arr[valid].astype(np.float32)
    vmin, vmax = cmap['values'][0], cmap['values'][-1]

    # 扩大中部绿色区间
    vals_warp = warp_to_green_mid(vals, vmin, vmax, cmap['green_value'])

    rgba = np.zeros((vals_warp.size, 4), dtype=np.float32)
    for c in range(4):
        rgba[:, c] = np.interp(vals_warp, cmap['values'], cmap['colors'][:, c])

    # 轻微压低亮度与饱和感，减少“太亮”的观感
    rgb = rgba[:, :3]
    lum = (0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2])[:, None]
    rgb = rgb * 0.92
    rgb = rgb * 0.94 + lum * 0.06
    rgba[:, :3] = np.clip(rgb, 0, 255)

    rr, cc = np.where(valid)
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
    return colorize(vals, cmap)


def write_legend(assets_dir: Path, cmap: dict):
    w, h = 512, 36
    sample_vals = np.linspace(cmap['values'][0], cmap['values'][-1], w, dtype=np.float32)
    warped = warp_to_green_mid(sample_vals, cmap['values'][0], cmap['values'][-1], cmap['green_value'])
    rgba_line = np.zeros((w, 4), dtype=np.float32)
    for c in range(4):
        rgba_line[:, c] = np.interp(warped, cmap['values'], cmap['colors'][:, c])
    rgb = rgba_line[:, :3]
    lum = (0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2])[:, None]
    rgb = rgb * 0.92
    rgb = rgb * 0.94 + lum * 0.06
    rgba_line[:, :3] = np.clip(rgb, 0, 255)
    legend = np.repeat(np.clip(rgba_line, 0, 255).astype(np.uint8)[None, :, :], h, axis=0)
    Image.fromarray(legend, mode='RGBA').save(assets_dir / 'legend_qgis_qml_greenmid.png')


def main(tif_path: str, qml_path: str, out_dir: str, min_zoom=7, max_zoom=11):
    out_dir = Path(out_dir)
    tiles_dir = out_dir / 'tiles'
    assets_dir = out_dir / 'assets'
    data_dir = out_dir / 'data'

    if tiles_dir.exists():
        import shutil
        shutil.rmtree(tiles_dir)
    tiles_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    cmap = parse_qml_colormap(qml_path)

    with rasterio.open(tif_path) as src:
        arr = src.read(1).astype(np.float32)
        if src.nodata is not None:
            arr[arr == src.nodata] = np.nan
        arr[~np.isfinite(arr)] = np.nan

        values_valid = arr[np.isfinite(arr)]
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
                    Image.fromarray(rgba, mode='RGBA').save(tile_x_dir / f'{y}.png', optimize=False, compress_level=2)
                    valid_count += 1
                    created += 1
            valid_tiles_by_zoom[str(z)] = int(valid_count)
            candidate_tiles_by_zoom[str(z)] = candidate_count
            print(f'zoom {z}: {valid_count}/{candidate_count} tiles')

        Image.new('RGBA', (TILE_SIZE, TILE_SIZE), (0,0,0,0)).save(assets_dir / 'blank.png')
        write_legend(assets_dir, cmap)

        scale = max(1, math.ceil(src.width / 2200))
        preview = arr[::scale, ::scale]
        preview_rgba = colorize(preview, cmap)
        Image.fromarray(preview_rgba, mode='RGBA').save(assets_dir / 'velocity_preview_qgis_qml_greenmid.png', optimize=False, compress_level=2)

        meta = {
            'title': 'InSAR Velocity Map',
            'source_tif': os.path.basename(tif_path),
            'source_qml': os.path.basename(qml_path),
            'crs': str(src.crs),
            'width': int(src.width),
            'height': int(src.height),
            'leaflet_bounds': [[float(bounds_4326[1]), float(bounds_4326[0])], [float(bounds_4326[3]), float(bounds_4326[2])]],
            'bounds_4326': {'west': float(bounds_4326[0]), 'south': float(bounds_4326[1]), 'east': float(bounds_4326[2]), 'north': float(bounds_4326[3])},
            'data_statistics': {
                'min': float(np.nanmin(values_valid)), 'max': float(np.nanmax(values_valid))
            },
            'color_stretch': {
                'mode': 'QGIS QML adjusted: wider green mid-range + slightly reduced brightness',
                'vmin': float(cmap['values'][0]),
                'vmax': float(cmap['values'][-1]),
                'qml_minimumValue': float(cmap['qml_min']),
                'qml_maximumValue': float(cmap['qml_max']),
                'item_count': cmap['item_count'],
                'green_center_value': float(cmap['green_value']),
                'green_center_rgb': list(cmap['green_rgb']),
                'adjustment': {'gamma_left': 0.78, 'gamma_right': 0.78, 'brightness_scale': 0.92}
            },
            'tiles': {
                'scheme': 'XYZ', 'min_zoom': int(min_zoom), 'max_native_zoom': int(max_zoom), 'tile_size': TILE_SIZE,
                'created_tiles': int(created), 'valid_tiles_by_zoom': valid_tiles_by_zoom, 'candidate_tiles_by_zoom': candidate_tiles_by_zoom
            },
            'display': {'default_opacity': 1.0, 'default_basemap': 'CARTO Positron', 'color_style': 'Derived from QGIS qml, with widened green mid-range'}
        }
        with open(data_dir / 'metadata.json', 'w', encoding='utf-8') as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f'Done. Created {created} tiles.')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('tif')
    parser.add_argument('qml')
    parser.add_argument('out_dir', nargs='?', default='.')
    parser.add_argument('--min-zoom', type=int, default=7)
    parser.add_argument('--max-zoom', type=int, default=11)
    args = parser.parse_args()
    main(args.tif, args.qml, args.out_dir, args.min_zoom, args.max_zoom)
