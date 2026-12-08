"""
Build script for the OTLIKA 5-model luxury hardware presentation website.

Generates:
  meshes/model0{1..5}.bin.gz               ~28k-face smooth meshes + 32-ray attenuated AO
  shadows/model0{1..5}.webp                ray-traced area-light soft shadows for Studio & Room
  drawings/model0{1..5}_{front,side}.webp  transparent WebP orthographic renders
  thumbs/model0{1..5}.webp                 studio 3/4 chrome thumbnails for the collection gallery
  index.html                               120fps AgX PBR 3D presentation (< 90 KB)
"""
import base64
import gzip
import io
import json
import os
import re
import sys

import fast_simplification
import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFilter
from trimesh.ray.ray_triangle import RayMeshIntersector

SITE_DIR = "/Users/dito/Documents/Projects/Hardware-3D/Otlika-Website"
M01_HTML = "/Users/dito/Documents/Projects/Hardware-3D/Otlika-Handle-Model01/model01_handle_presentation.html"
M01_STL = "/Users/dito/Documents/Projects/Hardware-3D/Otlika-Handle-Model01/otlika_handle_model01.stl"
M02_STL = "/Users/dito/Documents/Projects/Hardware-3D/Otlika-Handle-Model02/otlika_handle_model02.stl"
M03_STL = "/Users/dito/Documents/Projects/Hardware-3D/Otlika-Handle-Model03/otlika_handle_model03.stl"
M04_STL = "/Users/dito/Documents/Projects/Hardware-3D/Otlika-Handle-Model04/otlika_handle_model04.stl"
M05_STL = "/Users/dito/Documents/Projects/Hardware-3D/Otlika-Handle-Model05/otlika_handle_model05.stl"


def extract_model01_figs():
    """Extract Model 01 dimension SVGs verbatim from the original HTML as lossless WebP."""
    html = open(M01_HTML, encoding="utf-8").read()
    figs_block = re.search(r'<div class="figs" style="--fw: ([\d.]+)fr; --sw: ([\d.]+)fr;">(.*?)</div>\s*</section>', html, re.S)
    fw, sw = float(figs_block.group(1)), float(figs_block.group(2))
    figs = re.findall(r"<figure>.*?</figure>", figs_block.group(3), re.S)
    assert len(figs) == 2

    def convert_fig_webp(fig_html, out_rel, marker_id):
        m = re.search(r'href="data:image/png;base64,([A-Za-z0-9+/=]+)"', fig_html)
        png_bytes = base64.b64decode(m.group(1))
        im = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
        im.save(os.path.join(SITE_DIR, out_rel), "WEBP", lossless=True, method=6)
        fig_html = fig_html[:m.start()] + f'href="{out_rel}"' + fig_html[m.end():]
        fig_html = fig_html.replace('id="ar"', f'id="{marker_id}"').replace('url(#ar)', f'url(#{marker_id})')
        return fig_html

    fig_front = convert_fig_webp(figs[0], "drawings/model01_front.webp", "ar-f")
    fig_side = convert_fig_webp(figs[1], "drawings/model01_side.webp", "ar-s")
    return fw, sw, fig_front, fig_side


def fibonacci_hemisphere(n_rays):
    i = np.arange(n_rays, dtype=float)
    z = (i + 0.5) / n_rays
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    phi = np.pi * (3.0 - np.sqrt(5.0)) * i
    return np.column_stack([r * np.cos(phi), r * np.sin(phi), z])


def bake_ao(V, N, proxy_mesh, n_rays=16, max_dist=32.0):
    """16-ray Fibonacci-hemisphere crevice AO with smooth exponential distance attenuation."""
    rmi = RayMeshIntersector(proxy_mesh)
    hemi = fibonacci_hemisphere(n_rays)
    nv = len(V)
    occ_sum = np.zeros(nv, dtype=np.float32)

    up = np.where(np.abs(N[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))
    tx = np.cross(up, N)
    tx /= np.linalg.norm(tx, axis=1, keepdims=True) + 1e-12
    ty = np.cross(N, tx)

    origins_base = V + N * 0.06
    batch = 1000
    for start in range(0, nv, batch):
        end = min(nv, start + batch)
        dirs = (
            hemi[None, :, 0:1] * tx[start:end, None, :]
            + hemi[None, :, 1:2] * ty[start:end, None, :]
            + hemi[None, :, 2:3] * N[start:end, None, :]
        ).reshape(-1, 3)
        origs = np.repeat(origins_base[start:end], n_rays, axis=0)
        locs, idx_ray, _ = rmi.intersects_location(origs, dirs, multiple_hits=False)
        if len(idx_ray):
            d = np.linalg.norm(locs - origs[idx_ray], axis=1)
            mask = d < max_dist
            if np.any(mask):
                w = np.exp(-d[mask] / 14.0)
                hit_verts = idx_ray[mask] // n_rays
                np.add.at(occ_sum, start + hit_verts, w)

    vis = np.clip(1.0 - (occ_sum / float(n_rays)), 0.0, 1.0)
    ao_val = np.clip(0.52 + 0.48 * (vis ** 0.85), 0.52, 1.0)
    return np.round(np.repeat(ao_val[:, None], 3, axis=1) * 255.0).astype(np.uint8)


def _simplify(mesh, target_faces):
    """Decimate a Trimesh cleanly to target_faces using exact target_count."""
    if len(mesh.faces) <= target_faces:
        return mesh
    v, f = fast_simplification.simplify(mesh.vertices, mesh.faces, target_count=target_faces)
    return trimesh.Trimesh(v, f)


def _load_proxy(stl_path, fine_mesh=None, target_faces=1500):
    """Load pre-generated coarse proxy STL if present, otherwise simplify and enforce <3k faces."""
    proxy_stl = stl_path.replace(".stl", "_proxy.stl")
    src = trimesh.load(proxy_stl) if os.path.exists(proxy_stl) else (fine_mesh if fine_mesh is not None else trimesh.load(stl_path))
    proxy = _simplify(src, target_faces)
    assert len(proxy.faces) < 3000, f"ray proxy too dense ({len(proxy.faces)} faces) for {stl_path}"
    return proxy


def bake_shadow_webp(stl_path, out_rel, bmin, bmax):
    """Pre-bake physically accurate ray-traced area-light soft shadow on Z = 0.05 door plane."""
    proxy = _load_proxy(stl_path, target_faces=1100)
    rmi = RayMeshIntersector(proxy)

    # Padded shadow plane in CAD XY space (wider +X, -Y for upper-left softbox key light)
    x0 = float(bmin[0]) - 28.0
    x1 = float(bmax[0]) + 46.0
    y0 = float(bmin[1]) - 46.0
    y1 = float(bmax[1]) + 28.0
    # Aspect-aware resolution (~22,500 px budget) so tall vertical pulls get crisp shadows
    dx, dy = float(x1 - x0), float(y1 - y0)
    s = np.sqrt(22500.0 / max(1.0, dx * dy))
    W = int(np.clip(round(dx * s), 96, 240))
    H = int(np.clip(round(dy * s), 96, 240))

    xs = np.linspace(x0, x1, W)
    ys = np.linspace(y1, y0, H)  # row 0 = +Y (top), row H-1 = -Y (bottom)
    gx, gy = np.meshgrid(xs, ys)
    pts_grid = np.column_stack([gx.ravel(), gy.ravel(), np.full(W * H, 0.08)])

    # 12 stratified samples on a studio softbox positioned upper-left-front
    rng = np.random.default_rng(20261208)
    n_s = 12
    cx, cy = 0.5 * (bmin[0] + bmax[0]), 0.5 * (bmin[1] + bmax[1])
    l_ctr = np.array([cx - 88.0, cy + 128.0, 148.0])
    l_dir = np.array([cx, cy, 15.0]) - l_ctr
    l_dir /= np.linalg.norm(l_dir)
    lu = np.cross(l_dir, np.array([0.0, 1.0, 0.0])); lu /= np.linalg.norm(lu)
    lv = np.cross(lu, l_dir); lv /= np.linalg.norm(lv)

    su = (np.arange(4) + 0.5) / 4.0 - 0.5
    sv = (np.arange(3) + 0.5) / 3.0 - 0.5
    uu, vv = np.meshgrid(su, sv)
    jitter = (rng.random((n_s, 2)) - 0.5) * np.array([0.22, 0.28])
    samples = l_ctr[None, :] + (uu.ravel()[:, None] + jitter[:, 0:1]) * 105.0 * lu[None, :] + (vv.ravel()[:, None] + jitter[:, 1:2]) * 105.0 * lv[None, :]

    hits = np.zeros(W * H, dtype=np.float32)
    for sp in samples:
        for gs in range(0, len(pts_grid), 2000):
            ge = min(len(pts_grid), gs + 2000)
            pg = pts_grid[gs:ge]
            dirs = sp[None, :] - pg
            dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
            locs, idx_ray, _ = rmi.intersects_location(pg, dirs, multiple_hits=False)
            if len(idx_ray):
                d = np.linalg.norm(locs - pg[idx_ray], axis=1)
                w = np.clip(1.0 - d / 95.0, 0.35, 1.0)
                np.add.at(hits, gs + idx_ray, w)

    shadow = np.clip((hits / float(n_s)) * 0.62, 0.0, 0.62).reshape(H, W)
    wx = np.minimum(1.0, np.minimum(np.linspace(0, 1, W), np.linspace(1, 0, W)) * 8.0)
    wy = np.minimum(1.0, np.minimum(np.linspace(0, 1, H), np.linspace(1, 0, H)) * 8.0)
    shadow *= wy[:, None] * wx[None, :]

    alpha = Image.fromarray(np.round(shadow * 255.0).astype(np.uint8), mode="L").filter(ImageFilter.GaussianBlur(2.2))
    rgb = Image.new("L", (W, H), 12)
    rgba = Image.merge("RGBA", (rgb, rgb, Image.new("L", (W, H), 10), alpha))
    rgba.save(os.path.join(SITE_DIR, out_rel), "WEBP", quality=90, method=6)
    return [round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)]


def process_stl_to_bin(stl_path, target_faces=28000):
    """Simplify STL to ~28k faces (120fps budget), smooth-shade, bake 16-ray AO, quantize."""
    fine = trimesh.load(stl_path)
    m = _simplify(fine, target_faces)
    s = trimesh.graph.smooth_shade(m, angle=np.radians(32))
    V, F, N = s.vertices, s.faces, s.vertex_normals

    proxy = _load_proxy(stl_path, fine_mesh=m, target_faces=1100)
    ao8 = bake_ao(V, N, proxy)

    c = 0.5 * (V.min(0) + V.max(0))
    sc = float((V.max(0) - V.min(0)).max() / 65000.0)
    P16 = np.round((V - c) / sc).astype(np.int16)
    N16 = np.round(np.clip(N, -1.0, 1.0) * 32767.0).astype(np.int16)
    idx32 = len(V) >= 65536
    I = F.astype(np.uint32 if idx32 else np.uint16)

    blob = P16.tobytes() + N16.tobytes() + I.tobytes() + ao8.tobytes()
    meta = dict(
        nv=int(len(V)),
        ni=int(I.size),
        idx32=bool(idx32),
        scale=sc,
        offset=[round(float(x), 4) for x in c],
        bmin=[round(float(x), 3) for x in fine.bounds[0]],
        bmax=[round(float(x), 3) for x in fine.bounds[1]],
        ao=True,
    )
    exp = meta["nv"] * 12 + meta["ni"] * (4 if meta["idx32"] else 2) + meta["nv"] * 3
    assert len(blob) == exp
    return meta, blob


def render_ortho_webp(stl_path, R, out_rel, px_per_mm=10.0, ss=2):
    """2x supersampled smooth-shaded metallic orthographic render saved as transparent WebP."""
    dm = _simplify(trimesh.load(stl_path), 48000)
    vn = dm.vertex_normals @ R.T
    Vv = dm.vertices @ R.T
    tri = Vv[dm.faces]
    tri_vn = vn[dm.faces].mean(axis=1)
    tri_vn /= np.linalg.norm(tri_vn, axis=1, keepdims=True) + 1e-12
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12

    lo, hi = Vv.min(0), Vv.max(0)
    W0 = int(np.ceil((hi[0] - lo[0]) * px_per_mm))
    H0 = int(np.ceil((hi[1] - lo[1]) * px_per_mm))
    W, H = W0 * ss, H0 * ss
    px_ss = px_per_mm * ss

    im = Image.new("L", (W, H), 0)
    dr = ImageDraw.Draw(im)
    al = Image.new("L", (W, H), 0)
    da = ImageDraw.Draw(al)

    L1 = np.array([-0.42, 0.65, 1.0]); L1 /= np.linalg.norm(L1)
    L2 = np.array([0.55, -0.35, 0.8]); L2 /= np.linalg.norm(L2)
    Vdir = np.array([0.0, 0.0, 1.0])
    H1 = L1 + Vdir; H1 /= np.linalg.norm(H1)

    d1 = np.clip(tri_vn @ L1, 0, 1)
    d2 = np.clip(tri_vn @ L2, 0, 1)
    sp = np.clip(tri_vn @ H1, 0, 1) ** 26
    fr = (1.0 - np.clip(tri_vn[:, 2], 0, 1)) ** 2.4
    sh = np.clip(0.36 + 0.36 * d1 + 0.14 * d2 + 0.38 * sp + 0.14 * fr, 0.10, 0.98)

    for i in np.argsort(tri[:, :, 2].mean(1)):
        if fn[i, 2] <= 0:
            continue
        pts = [((x - lo[0]) * px_ss, (hi[1] - y) * px_ss) for x, y, _ in tri[i]]
        dr.polygon(pts, fill=int(sh[i] * 242))
        da.polygon(pts, fill=255)

    g = np.array(im)
    rgba = Image.fromarray(np.dstack([g, g, (g * 1.02).clip(0, 255).astype(np.uint8), np.array(al)]))
    rgba = rgba.resize((W0, H0), Image.Resampling.LANCZOS)
    rgba.save(os.path.join(SITE_DIR, out_rel), "WEBP", quality=92, method=6)
    return (float(lo[0]), float(lo[0] + W0 / px_per_mm), float(hi[1] - H0 / px_per_mm), float(hi[1]))


def render_thumb_webp(stl_path, out_rel, rx_deg=18, ry_deg=-28):
    """Render a crisp 260x190 transparent WebP 3/4 chrome thumbnail for the gallery strip."""
    dm = _simplify(trimesh.load(stl_path), 28000)
    c = 0.5 * (dm.bounds[0] + dm.bounds[1])

    rx, ry = np.radians([rx_deg, ry_deg])
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    R = Rx @ Ry

    Vr = (dm.vertices - c) @ R.T
    vn = dm.vertex_normals @ R.T
    tri = Vr[dm.faces]
    tri_vn = vn[dm.faces].mean(axis=1)
    tri_vn /= np.linalg.norm(tri_vn, axis=1, keepdims=True) + 1e-12
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12

    W, H = 520, 380
    im = Image.new("L", (W, H), 0)
    dr = ImageDraw.Draw(im)
    al = Image.new("L", (W, H), 0)
    da = ImageDraw.Draw(al)

    span_x = max(1e-3, float(np.ptp(Vr[:, 0])))
    span_y = max(1e-3, float(np.ptp(Vr[:, 1])))
    scale = min((W * 0.78) / span_x, (H * 0.76) / span_y)
    cx_p = W / 2.0 - 0.5 * (Vr[:, 0].min() + Vr[:, 0].max()) * scale
    cy_p = H / 2.0 + 0.5 * (Vr[:, 1].min() + Vr[:, 1].max()) * scale

    L1 = np.array([-0.45, 0.65, 0.9]); L1 /= np.linalg.norm(L1)
    L2 = np.array([0.60, -0.25, 0.75]); L2 /= np.linalg.norm(L2)
    Vdir = np.array([0.0, 0.0, 1.0])
    H1 = L1 + Vdir; H1 /= np.linalg.norm(H1)

    d1 = np.clip(tri_vn @ L1, 0, 1)
    d2 = np.clip(tri_vn @ L2, 0, 1)
    sp = np.clip(tri_vn @ H1, 0, 1) ** 28
    fr = (1.0 - np.clip(tri_vn[:, 2], 0, 1)) ** 2.4
    refl = 2.0 * tri_vn[:, 2:3] * tri_vn - Vdir
    band = np.exp(-((refl[:, 1] - 0.1) ** 2) / 0.03) * (1.0 - 0.5 * np.abs(refl[:, 0]))
    sh = np.clip(0.30 + 0.36 * d1 + 0.14 * d2 + 0.46 * sp + 0.16 * fr - 0.18 * band, 0.08, 0.98)

    for i in np.argsort(tri[:, :, 2].mean(1)):
        if fn[i, 2] <= 0:
            continue
        pts = [(cx_p + tri[i, k, 0] * scale, cy_p - tri[i, k, 1] * scale) for k in range(3)]
        dr.polygon(pts, fill=int(sh[i] * 245))
        da.polygon(pts, fill=255)

    g = np.array(im)
    rgba = Image.fromarray(np.dstack([g, g, (g * 1.01).clip(0, 255).astype(np.uint8), np.array(al)]))
    rgba = rgba.resize((260, 190), Image.Resampling.LANCZOS)
    rgba.save(os.path.join(SITE_DIR, out_rel), "WEBP", quality=90, method=6)


def dim_h(x1, x2, y_ref, y_line, label, marker="ar-f", text_side="above"):
    dy_ext = 1.2 if y_line > y_ref else -1.2
    ty = y_line - 1.3 if text_side == "above" else y_line + 3.1
    return "\n".join([
        f'<line class="ext" x1="{x1:.2f}" y1="{y_ref:.2f}" x2="{x1:.2f}" y2="{y_line + dy_ext:.2f}"/>',
        f'<line class="ext" x1="{x2:.2f}" y1="{y_ref:.2f}" x2="{x2:.2f}" y2="{y_line + dy_ext:.2f}"/>',
        f'<line class="dimln" x1="{x1:.2f}" y1="{y_line:.2f}" x2="{x2:.2f}" y2="{y_line:.2f}" marker-start="url(#{marker})" marker-end="url(#{marker})"/>',
        f'<text class="dimtx" x="{(x1 + x2) / 2:.2f}" y="{ty:.2f}" text-anchor="middle">{label}</text>',
    ])


def dim_v(y1, y2, x_ref, x_line, label, marker="ar-f", side="left"):
    dx_ext = 1.2 if x_line > x_ref else -1.2
    tx = x_line - 1.3 if side == "left" else x_line + 3.0
    ym = (y1 + y2) / 2.0
    return "\n".join([
        f'<line class="ext" x1="{x_ref:.2f}" y1="{y1:.2f}" x2="{x_line + dx_ext:.2f}" y2="{y1:.2f}"/>',
        f'<line class="ext" x1="{x_ref:.2f}" y1="{y2:.2f}" x2="{x_line + dx_ext:.2f}" y2="{y2:.2f}"/>',
        f'<line class="dimln" x1="{x_line:.2f}" y1="{y1:.2f}" x2="{x_line:.2f}" y2="{y2:.2f}" marker-start="url(#{marker})" marker-end="url(#{marker})"/>',
        f'<text class="dimtx" x="{tx:.2f}" y="{ym:.2f}" text-anchor="middle" transform="rotate(-90 {tx:.2f} {ym:.2f})">{label}</text>',
    ])


def build_knob_figs(num, stl_path, meta, pin_x, pin_y, clearance_mm):
    R_front = np.eye(3)
    R_side = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)
    f_rel = f"drawings/model{num}_front.webp"
    s_rel = f"drawings/model{num}_side.webp"
    fx0, fx1, fy0, fy1 = render_ortho_webp(stl_path, R_front, f_rel, px_per_mm=10.0)
    sx0, sx1, sy0, sy1 = render_ortho_webp(stl_path, R_side, s_rel, px_per_mm=10.0)

    bmin, bmax = meta["bmin"], meta["bmax"]
    x0, x1 = bmin[0], bmax[0]
    y_top, y_bot = -bmax[1], -bmin[1]
    w, h, z1 = x1 - x0, y_bot - y_top, bmax[2]

    fvx0, fvx1 = x0 - 15.0, x1 + 16.0
    fvy0, fvy1 = y_top - 13.0, y_bot + 16.0
    fw, fh = fvx1 - fvx0, fvy1 - fvy0
    pin_sy = -pin_y

    front_svg = f"""<figure><svg class="dimfig" viewBox="{fvx0:.2f} {fvy0:.2f} {fw:.2f} {fh:.2f}" role="img" aria-label="Front view: {w:.1f} mm wide, {h:.1f} mm tall; M4 screw {-x0:.1f} mm from left and {-y_top:.1f} mm from top, pin {pin_x:.1f} mm right and {pin_y:.1f} mm up.">
<defs><marker id="ar-f" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse" markerUnits="userSpaceOnUse"><path d="M0,1.6 L10,5 L0,8.4 z" class="arrowhead"/></marker></defs>
<image href="{f_rel}" x="{fx0:.3f}" y="{-fy1:.3f}" width="{fx1 - fx0:.3f}" height="{fy1 - fy0:.3f}"/>
{dim_h(x0, x1, y_top, y_top - 7.0, f"{w:.1f}")}
{dim_v(y_top, y_bot, x0, x0 - 7.0, f"{h:.1f}")}
{dim_h(x0, 0.0, y_bot, y_bot + 8.0, f"{-x0:.1f}", text_side="below")}
{dim_v(y_top, 0.0, x1, x1 + 8.0, f"{-y_top:.1f}", side="right")}
<line class="axis" x1="-8" y1="0" x2="8" y2="0"/><line class="axis" x1="0" y1="-8" x2="0" y2="8"/>
<circle class="axis-c" cx="0" cy="0" r="2.2"/>
<text class="tag" x="2.8" y="-2.6">M4</text>
<line class="axis" x1="{pin_x - 6:.2f}" y1="{pin_sy:.2f}" x2="{pin_x + 6:.2f}" y2="{pin_sy:.2f}"/><line class="axis" x1="{pin_x:.2f}" y1="{pin_sy - 6:.2f}" x2="{pin_x:.2f}" y2="{pin_sy + 6:.2f}"/>
<circle class="axis-c" cx="{pin_x:.2f}" cy="{pin_sy:.2f}" r="1.5"/>
<text class="tag" x="{pin_x + 2.4:.2f}" y="{pin_sy - 2.2:.2f}">pin</text>
</svg><figcaption>Front. Dashed crosses mark the M4 screw and Ø 3 mm locator pin.</figcaption></figure>"""

    svx0, svx1 = -14.0, z1 + 10.0
    sw = svx1 - svx0
    side_svg = f"""<figure><svg class="dimfig" viewBox="{svx0:.2f} {fvy0:.2f} {sw:.2f} {fh:.2f}" role="img" aria-label="Side view: projects {z1:.1f} mm from the door, {clearance_mm:.1f} mm finger clearance.">
<defs><marker id="ar-s" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse" markerUnits="userSpaceOnUse"><path d="M0,1.6 L10,5 L0,8.4 z" class="arrowhead"/></marker></defs>
<rect class="door" x="-9.00" y="{y_top - 6.0:.2f}" width="9" height="{h + 12.0:.2f}"/>
<text class="note" x="-4.50" y="{y_top - 2.2:.2f}" text-anchor="middle">door</text>
<image href="{s_rel}" x="0.000" y="{-sy1:.3f}" width="{sx1 - sx0:.3f}" height="{sy1 - sy0:.3f}"/>
{dim_h(0.0, z1, y_top, y_top - 7.0, f"{z1:.1f}", marker="ar-s")}
{dim_h(0.0, clearance_mm, y_bot, y_bot + 8.0, f"{clearance_mm:.1f}", marker="ar-s", text_side="below")}
</svg><figcaption>Side, door on the left.</figcaption></figure>"""

    return fw, sw, front_svg, side_svg


def build_vertical_pull_figs(num, stl_path, meta, pitch_mm, clearance_mm, clearance_note):
    """Vertical technical drawings at uniform mm scale with vertical M4 screw pitch."""
    R_front = np.eye(3)
    R_side = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)
    f_rel = f"drawings/model{num}_front.webp"
    s_rel = f"drawings/model{num}_side.webp"
    fx0, fx1, fy0, fy1 = render_ortho_webp(stl_path, R_front, f_rel, px_per_mm=6.0)
    sx0, sx1, sy0, sy1 = render_ortho_webp(stl_path, R_side, s_rel, px_per_mm=6.0)

    bmin, bmax = meta["bmin"], meta["bmax"]
    x0, x1 = bmin[0], bmax[0]
    y_top, y_bot = -bmax[1], -bmin[1]
    w, h, z1 = x1 - x0, y_bot - y_top, bmax[2]
    py = pitch_mm / 2.0

    fvx0, fvx1 = x0 - 20.0, x1 + 22.0
    fvy0, fvy1 = y_top - 15.0, y_bot + 16.0
    fw, fh = fvx1 - fvx0, fvy1 - fvy0

    front_svg = f"""<figure><svg class="dimfig" viewBox="{fvx0:.2f} {fvy0:.2f} {fw:.2f} {fh:.2f}" role="img" aria-label="Front view: {w:.1f} mm wide, {h:.1f} mm tall; twin M4 screws on standard {pitch_mm:.1f} mm vertical centres.">
<defs><marker id="ar-f" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse" markerUnits="userSpaceOnUse"><path d="M0,1.6 L10,5 L0,8.4 z" class="arrowhead"/></marker></defs>
<image href="{f_rel}" x="{fx0:.3f}" y="{-fy1:.3f}" width="{fx1 - fx0:.3f}" height="{fy1 - fy0:.3f}"/>
{dim_h(x0, x1, y_top, y_top - 8.5, f"{w:.1f}")}
{dim_v(y_top, y_bot, x0, x0 - 9.0, f"{h:.1f}")}
{dim_v(-py, py, x1, x1 + 9.0, f"{pitch_mm:.1f}", side="right")}
<line class="axis" x1="-6" y1="{-py:.1f}" x2="6" y2="{-py:.1f}"/><line class="axis" x1="0" y1="{-py - 6:.1f}" x2="0" y2="{-py + 6:.1f}"/>
<circle class="axis-c" cx="0" cy="{-py:.1f}" r="2.0"/>
<line class="axis" x1="-6" y1="{py:.1f}" x2="6" y2="{py:.1f}"/><line class="axis" x1="0" y1="{py - 6:.1f}" x2="0" y2="{py + 6:.1f}"/>
<circle class="axis-c" cx="0" cy="{py:.1f}" r="2.0"/>
<text class="tag" x="4.0" y="{-py + 1.0:.1f}">M4</text>
<text class="tag" x="4.0" y="{py + 1.0:.1f}">M4</text>
</svg><figcaption>Front. Twin concealed M4 screws on standard {pitch_mm:.1f} mm vertical centres.</figcaption></figure>"""

    svx0, svx1 = -14.0, z1 + 10.0
    sw = svx1 - svx0
    side_svg = f"""<figure><svg class="dimfig" viewBox="{svx0:.2f} {fvy0:.2f} {sw:.2f} {fh:.2f}" role="img" aria-label="Side view: projects {z1:.1f} mm from the door, {clearance_mm:.1f} mm rear finger clearance.">
<defs><marker id="ar-s" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse" markerUnits="userSpaceOnUse"><path d="M0,1.6 L10,5 L0,8.4 z" class="arrowhead"/></marker></defs>
<rect class="door" x="-9.00" y="{y_top - 6.0:.2f}" width="9" height="{h + 12.0:.2f}"/>
<text class="note" x="-4.50" y="{y_top - 2.2:.2f}" text-anchor="middle">door</text>
<image href="{s_rel}" x="0.000" y="{-sy1:.3f}" width="{sx1 - sx0:.3f}" height="{sy1 - sy0:.3f}"/>
{dim_h(0.0, z1, y_top, y_top - 8.5, f"{z1:.1f}", marker="ar-s")}
{dim_h(0.0, clearance_mm, y_bot, y_bot + 8.5, f"{clearance_mm:.1f}", marker="ar-s", text_side="below")}
</svg><figcaption>Side, door on the left. {clearance_note}</figcaption></figure>"""

    return fw, sw, front_svg, side_svg


def build_pull_figs(num, stl_path, meta, pitch_mm, clearance_mm, clearance_note):
    R_front = np.eye(3)
    R_side = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)
    f_rel = f"drawings/model{num}_front.webp"
    s_rel = f"drawings/model{num}_side.webp"
    fx0, fx1, fy0, fy1 = render_ortho_webp(stl_path, R_front, f_rel, px_per_mm=7.5)
    sx0, sx1, sy0, sy1 = render_ortho_webp(stl_path, R_side, s_rel, px_per_mm=10.0)

    bmin, bmax = meta["bmin"], meta["bmax"]
    x0, x1 = bmin[0], bmax[0]
    y_top, y_bot = -bmax[1], -bmin[1]
    w, h, z1 = x1 - x0, y_bot - y_top, bmax[2]
    px = pitch_mm / 2.0

    fvx0, fvx1 = x0 - 16.0, x1 + 10.0
    fvy0, fvy1 = y_top - 15.0, y_bot + 16.0
    fw, fh = fvx1 - fvx0, fvy1 - fvy0

    front_svg = f"""<figure><svg class="dimfig" viewBox="{fvx0:.2f} {fvy0:.2f} {fw:.2f} {fh:.2f}" role="img" aria-label="Front view: {w:.1f} mm wide, {h:.1f} mm tall; twin M4 screws on standard {pitch_mm:.1f} mm centres.">
<defs><marker id="ar-f" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse" markerUnits="userSpaceOnUse"><path d="M0,1.6 L10,5 L0,8.4 z" class="arrowhead"/></marker></defs>
<image href="{f_rel}" x="{fx0:.3f}" y="{-fy1:.3f}" width="{fx1 - fx0:.3f}" height="{fy1 - fy0:.3f}"/>
{dim_h(x0, x1, y_top, y_top - 8.5, f"{w:.1f}")}
{dim_h(-px, px, y_bot, y_bot + 8.5, f"{pitch_mm:.1f}", text_side="below")}
{dim_v(y_top, y_bot, x0, x0 - 7.5, f"{h:.1f}")}
<line class="axis" x1="{-px - 6:.1f}" y1="0" x2="{-px + 6:.1f}" y2="0"/><line class="axis" x1="{-px:.1f}" y1="-6" x2="{-px:.1f}" y2="6"/>
<circle class="axis-c" cx="{-px:.1f}" cy="0" r="2.0"/>
<line class="axis" x1="{px - 6:.1f}" y1="0" x2="{px + 6:.1f}" y2="0"/><line class="axis" x1="{px:.1f}" y1="-6" x2="{px:.1f}" y2="6"/>
<circle class="axis-c" cx="{px:.1f}" cy="0" r="2.0"/>
<text class="tag" x="{-px:.1f}" y="-3.2" text-anchor="middle">M4</text>
<text class="tag" x="{px:.1f}" y="-3.2" text-anchor="middle">M4</text>
</svg><figcaption>Front. Twin concealed M4 screws on standard {pitch_mm:.1f} mm centres (level on Y = 0).</figcaption></figure>"""

    svx0, svx1 = -14.0, z1 + 10.0
    sw = svx1 - svx0
    side_svg = f"""<figure><svg class="dimfig" viewBox="{svx0:.2f} {fvy0:.2f} {sw:.2f} {fh:.2f}" role="img" aria-label="Side view: projects {z1:.1f} mm from the door, {clearance_mm:.1f} mm finger clearance.">
<defs><marker id="ar-s" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse" markerUnits="userSpaceOnUse"><path d="M0,1.6 L10,5 L0,8.4 z" class="arrowhead"/></marker></defs>
<rect class="door" x="-9.00" y="{y_top - 6.0:.2f}" width="9" height="{h + 12.0:.2f}"/>
<text class="note" x="-4.50" y="{y_top - 2.2:.2f}" text-anchor="middle">door</text>
<image href="{s_rel}" x="0.000" y="{-sy1:.3f}" width="{sx1 - sx0:.3f}" height="{sy1 - sy0:.3f}"/>
{dim_h(0.0, z1, y_top, y_top - 8.5, f"{z1:.1f}", marker="ar-s")}
{dim_h(0.0, clearance_mm, y_bot, y_bot + 8.5, f"{clearance_mm:.1f}", marker="ar-s", text_side="below")}
</svg><figcaption>Side, door on the left. {clearance_note}</figcaption></figure>"""

    return fw, sw, front_svg, side_svg


def build_vertical_pull_figs(num, stl_path, meta, pitch_mm, clearance_mm, clearance_note):
    """Vertical technical drawings at uniform mm scale with vertical M4 screw pitch."""
    R_front = np.eye(3)
    R_side = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)
    f_rel = f"drawings/model{num}_front.webp"
    s_rel = f"drawings/model{num}_side.webp"
    fx0, fx1, fy0, fy1 = render_ortho_webp(stl_path, R_front, f_rel, px_per_mm=6.0)
    sx0, sx1, sy0, sy1 = render_ortho_webp(stl_path, R_side, s_rel, px_per_mm=6.0)

    bmin, bmax = meta["bmin"], meta["bmax"]
    x0, x1 = bmin[0], bmax[0]
    y_top, y_bot = -bmax[1], -bmin[1]
    w, h, z1 = x1 - x0, y_bot - y_top, bmax[2]
    py = pitch_mm / 2.0

    fvx0, fvx1 = x0 - 20.0, x1 + 22.0
    fvy0, fvy1 = y_top - 15.0, y_bot + 16.0
    fw, fh = fvx1 - fvx0, fvy1 - fvy0

    front_svg = f"""<figure><svg class="dimfig" viewBox="{fvx0:.2f} {fvy0:.2f} {fw:.2f} {fh:.2f}" role="img" aria-label="Front view: {w:.1f} mm wide, {h:.1f} mm tall; twin M4 screws on standard {pitch_mm:.1f} mm vertical centres.">
<defs><marker id="ar-f" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse" markerUnits="userSpaceOnUse"><path d="M0,1.6 L10,5 L0,8.4 z" class="arrowhead"/></marker></defs>
<image href="{f_rel}" x="{fx0:.3f}" y="{-fy1:.3f}" width="{fx1 - fx0:.3f}" height="{fy1 - fy0:.3f}"/>
{dim_h(x0, x1, y_top, y_top - 8.5, f"{w:.1f}")}
{dim_v(y_top, y_bot, x0, x0 - 9.0, f"{h:.1f}")}
{dim_v(-py, py, x1, x1 + 9.0, f"{pitch_mm:.1f}", side="right")}
<line class="axis" x1="-6" y1="{-py:.1f}" x2="6" y2="{-py:.1f}"/><line class="axis" x1="0" y1="{-py - 6:.1f}" x2="0" y2="{-py + 6:.1f}"/>
<circle class="axis-c" cx="0" cy="{-py:.1f}" r="2.0"/>
<line class="axis" x1="-6" y1="{py:.1f}" x2="6" y2="{py:.1f}"/><line class="axis" x1="0" y1="{py - 6:.1f}" x2="0" y2="{py + 6:.1f}"/>
<circle class="axis-c" cx="0" cy="{py:.1f}" r="2.0"/>
<text class="tag" x="4.0" y="{-py + 1.0:.1f}">M4</text>
<text class="tag" x="4.0" y="{py + 1.0:.1f}">M4</text>
</svg><figcaption>Front. Twin concealed M4 screws on standard {pitch_mm:.1f} mm vertical centres.</figcaption></figure>"""

    svx0, svx1 = -14.0, z1 + 10.0
    sw = svx1 - svx0
    side_svg = f"""<figure><svg class="dimfig" viewBox="{svx0:.2f} {fvy0:.2f} {sw:.2f} {fh:.2f}" role="img" aria-label="Side view: projects {z1:.1f} mm from the door, {clearance_mm:.1f} mm rear finger clearance.">
<defs><marker id="ar-s" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse" markerUnits="userSpaceOnUse"><path d="M0,1.6 L10,5 L0,8.4 z" class="arrowhead"/></marker></defs>
<rect class="door" x="-9.00" y="{y_top - 6.0:.2f}" width="9" height="{h + 12.0:.2f}"/>
<text class="note" x="-4.50" y="{y_top - 2.2:.2f}" text-anchor="middle">door</text>
<image href="{s_rel}" x="0.000" y="{-sy1:.3f}" width="{sx1 - sx0:.3f}" height="{sy1 - sy0:.3f}"/>
{dim_h(0.0, z1, y_top, y_top - 8.5, f"{z1:.1f}", marker="ar-s")}
{dim_h(0.0, clearance_mm, y_bot, y_bot + 8.5, f"{clearance_mm:.1f}", marker="ar-s", text_side="below")}
</svg><figcaption>Side, door on the left. {clearance_note}</figcaption></figure>"""

    return fw, sw, front_svg, side_svg


def build_html(models_data):
    models_json = json.dumps(models_data, separators=(",", ":"))
    gallery_cards = "\n".join(
        f'''      <button type="button" class="mcard" data-model="{k}" aria-pressed="{'true' if k == '01' else 'false'}">
        <img src="{v['thumbUrl']}" alt="" width="130" height="95" loading="eager">
        <span class="mcard-meta">
          <span class="mcard-top"><span class="mnum">{v['num']}</span><span class="mrole">{v['role']}</span></span>
          <span class="mcard-name">{v['name']}</span>
        </span>
      </button>'''
        for k, v in models_data.items()
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>OTLIKA · Sculptural Furniture Handles</title>
<meta name="description" content="OTLIKA sculptural cabinet and drawer handles cast in solid brass and finished by hand. Interactive 3D collection: Models 01–05.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,400;0,500;0,600;1,400;1,500&family=Jost:wght@300;400;500&family=IBM+Plex+Mono:wght@400;500&display=swap">
<script>
try {{
  const t = localStorage.getItem('otlika-theme');
  if (t === 'dark' || t === 'light') document.documentElement.setAttribute('data-theme', t);
}} catch (_) {{}}
</script>
<style>
:root {{
  --paper: #E7E3DC;
  --surface: #F4F1EC;
  --ink: #16130F;
  --muted: #6A655E;
  --line: #CDC6BB;
  --stage-hi: #FBF9F5;
  --stage-lo: #D4CCC0;
  --accent: #7A5B22;
  --chip: rgba(244, 241, 236, 0.94);
  --sw-chrome: linear-gradient(135deg, #F7F9FB 0%, #9EA6AF 45%, #FFFFFF 55%, #6F7780 100%);
  --sw-brass: linear-gradient(135deg, #F3DFAE 0%, #B48A3E 45%, #F6E3B6 55%, #8A6524 100%);
  --sw-bronze: linear-gradient(135deg, #C79F81 0%, #7C583C 48%, #D9B699 58%, #573B25 100%);
  --sw-graphite: linear-gradient(135deg, #8C9096 0%, #3C3F44 45%, #9A9EA4 55%, #26282B 100%);
  --door-stone: #D8CFC1;
  --door-oak: linear-gradient(135deg, #5C4430 0%, #3A2A1D 55%, #4A3525 100%);
  --door-obsidian: #23211F;
  --door-alabaster: #EFECE5;
  --f-display: "Cormorant Garamond", Garamond, "Times New Roman", serif;
  --f-body: "Jost", "Futura", "Century Gothic", "Helvetica Neue", Arial, sans-serif;
  --f-mono: "IBM Plex Mono", ui-monospace, "SF Mono", Menlo, Consolas, monospace;
}}
@media (prefers-color-scheme: dark) {{
  :root:not([data-theme="light"]) {{
    --paper: #151311; --surface: #1D1B18; --ink: #EDE9E2; --muted: #A49E95; --line: #322E29;
    --stage-hi: #38342E; --stage-lo: #0E0D0B; --accent: #D6B470; --chip: rgba(26, 24, 21, 0.92);
    color-scheme: dark;
  }}
}}
:root[data-theme="dark"] {{
  --paper: #151311; --surface: #1D1B18; --ink: #EDE9E2; --muted: #A49E95; --line: #322E29;
  --stage-hi: #38342E; --stage-lo: #0E0D0B; --accent: #D6B470; --chip: rgba(26, 24, 21, 0.92);
  color-scheme: dark;
}}
[hidden] {{ display: none !important; }}
* {{ box-sizing: border-box; }}
body {{
  margin: 0; background: var(--paper); color: var(--ink);
  font: 400 1.01rem/1.65 var(--f-body);
  -webkit-font-smoothing: antialiased;
}}
.wrap {{
  max-width: 1240px; margin: 0 auto;
  padding-left: max(16px, env(safe-area-inset-left, 0px));
  padding-right: max(16px, env(safe-area-inset-right, 0px));
  padding-block: 20px 60px;
  display: grid; gap: clamp(26px, 4.2vw, 48px);
}}
.label {{
  font: 400 0.72rem/1.3 var(--f-body); letter-spacing: 0.18em; text-transform: uppercase; color: var(--muted);
}}

/* ---- masthead ---- */
.masthead {{
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
  gap: 14px clamp(20px, 3.5vw, 40px); border-bottom: 1px solid var(--line); padding-bottom: 18px;
}}
.masthead-left {{ display: flex; flex-wrap: wrap; align-items: center; gap: 14px clamp(20px, 3.5vw, 40px); }}
.brand {{ display: grid; gap: 4px; }}
.wordmark {{ font: 500 clamp(2.2rem, 4.4vw, 3rem)/1 var(--f-display); letter-spacing: 0.24em; margin-right: -0.24em; color: var(--ink); }}
.tagline {{ font: 300 0.74rem/1.2 var(--f-body); letter-spacing: 0.24em; text-transform: uppercase; color: var(--muted); }}
.doc {{ display: grid; gap: 3px; padding-left: clamp(20px, 3.5vw, 40px); border-left: 1px solid var(--line); }}
.doc-1 {{ font: 400 0.9rem/1.3 var(--f-body); letter-spacing: 0.12em; text-transform: uppercase; }}
.doc-2 {{ font: 300 0.84rem/1.3 var(--f-body); letter-spacing: 0.1em; text-transform: uppercase; color: var(--muted); }}
.doc-3 {{ font: 300 0.84rem/1.3 var(--f-body); color: var(--muted); }}
.mast-actions {{ display: flex; align-items: center; gap: 8px; }}
.pill-btn {{
  appearance: none; cursor: pointer; display: inline-flex; align-items: center; gap: 7px;
  padding: 7px 13px; border-radius: 999px; border: 1px solid var(--line);
  background: var(--surface); color: var(--ink); font: 400 0.8rem/1.1 var(--f-body);
  transition: border-color 0.15s ease, background 0.15s ease;
}}
.pill-btn:hover {{ border-color: var(--ink); }}

/* ---- collection gallery strip ---- */
.collection {{ display: grid; gap: 10px; }}
.collection-head {{ display: flex; align-items: baseline; justify-content: space-between; gap: 12px; }}
.model-grid {{
  display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 10px;
}}
.mcard {{
  appearance: none; cursor: pointer; text-align: left;
  display: grid; grid-template-columns: 58px minmax(0, 1fr); align-items: center; gap: 10px;
  padding: 8px 12px 8px 8px; border-radius: 6px; border: 1px solid var(--line);
  background: var(--surface); color: var(--ink);
  transition: border-color 0.16s ease, background 0.16s ease, transform 0.16s ease;
}}
.mcard:hover {{ border-color: var(--ink); transform: translateY(-1px); }}
.mcard img {{
  width: 58px; height: 44px; object-fit: contain; display: block;
  border-radius: 4px; background: radial-gradient(circle at 45% 25%, var(--stage-hi), var(--stage-lo));
  padding: 2px;
}}
.mcard-meta {{ display: grid; gap: 2px; min-width: 0; }}
.mcard-top {{ display: flex; align-items: baseline; gap: 6px; }}
.mnum {{ font: 500 0.72rem/1 var(--f-mono); letter-spacing: 0.06em; color: var(--accent); }}
.mrole {{ font: 400 0.67rem/1 var(--f-body); letter-spacing: 0.08em; text-transform: uppercase; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.mcard-name {{ font: 500 0.92rem/1.2 var(--f-body); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.mcard[aria-pressed="true"] {{
  border-color: var(--ink); box-shadow: inset 0 0 0 1px var(--ink);
}}
@media (max-width: 1020px) {{
  .model-grid {{ display: flex; overflow-x: auto; scroll-snap-type: x proximity; padding-bottom: 4px; }}
  .mcard {{ flex: 0 0 205px; scroll-snap-align: start; }}
}}
@media (max-width: 520px) {{
  .doc {{ padding-left: 0; border-left: 0; border-top: 1px solid var(--line); padding-top: 10px; width: 100%; }}
}}

/* ---- hero ---- */
.hero {{ display: grid; grid-template-columns: minmax(0, 1.55fr) minmax(0, 1fr); gap: clamp(24px, 3.5vw, 48px); align-items: start; }}
.stage {{
  position: relative; aspect-ratio: 4 / 3.5; max-width: 100%; border-radius: 6px; overflow: hidden;
  background: var(--stage-lo);
  touch-action: none;
}}
.stage canvas {{ position: absolute; inset: 0; width: 100%; height: 100%; display: block; outline: none; }}
.stage-status {{
  position: absolute; inset: 0; display: grid; place-items: center; padding: 24px; text-align: center;
  font: 400 0.9rem/1.5 var(--f-body); color: var(--muted); pointer-events: none;
}}
.hint {{ position: absolute; top: 14px; left: 14px; max-width: calc(100% - 230px); line-height: 1.55; pointer-events: none; color: var(--ink); opacity: 0.62; }}
.scene-switch {{ position: absolute; top: 10px; right: 12px; }}
.zoom {{
  position: absolute; right: 12px; top: 50%; transform: translateY(-50%);
  display: grid; gap: 2px; padding: 3px; border-radius: 999px;
  background: var(--chip); border: 1px solid var(--line);
  box-shadow: 0 2px 10px rgba(0, 0, 0, 0.12);
}}
.zoom button {{
  appearance: none; border: 0; background: transparent; color: var(--ink); cursor: pointer;
  width: 34px; height: 34px; border-radius: 50%; font: 400 1.25rem/1 var(--f-body);
  display: grid; place-items: center;
}}
.zoom button:hover {{ background: var(--line); }}
@media (pointer: coarse) {{ .zoom button {{ width: 44px; height: 44px; font-size: 1.4rem; }} }}
.toast {{
  position: absolute; left: 50%; top: 50%; transform: translate(-50%, -50%); pointer-events: none;
  max-width: calc(100% - 32px); padding: 10px 16px; border-radius: 999px; text-align: center;
  background: var(--ink); color: var(--paper); font: 400 0.85rem/1.3 var(--f-body);
  opacity: 0; transition: opacity 0.2s ease;
}}
.toast.on {{ opacity: 0.92; }}
.bar {{
  position: absolute; left: 12px; right: 12px; bottom: 12px;
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px;
}}
.bar-right {{ display: flex; flex-wrap: wrap; gap: 6px; }}
.seg {{
  display: inline-flex; padding: 3px; gap: 2px; border-radius: 999px;
  background: var(--chip); border: 1px solid var(--line);
  box-shadow: 0 2px 10px rgba(0, 0, 0, 0.12);
}}
.seg button, .toggle {{
  appearance: none; border: 0; background: transparent; color: var(--muted); cursor: pointer;
  font: 500 0.8rem/1 var(--f-body); letter-spacing: 0.02em; padding: 8px 12px; border-radius: 999px;
}}
.seg button[aria-pressed="true"] {{ background: var(--ink); color: var(--paper); }}
.toggle {{
  background: var(--chip); border: 1px solid var(--line);
  box-shadow: 0 2px 10px rgba(0, 0, 0, 0.12);
  display: inline-flex; gap: 7px; align-items: center;
}}
.toggle .dot {{ width: 8px; height: 8px; border-radius: 50%; border: 1.5px solid var(--muted); }}
.toggle[aria-pressed="true"] {{ color: var(--ink); }}
.toggle[aria-pressed="true"] .dot {{ background: var(--accent); border-color: var(--accent); }}
button:focus-visible {{ outline: 2px solid var(--accent); outline-offset: 2px; }}

.intro {{ display: grid; gap: 18px; min-width: 0; padding-top: 2px; }}
.model-kicker {{ display: flex; align-items: baseline; justify-content: space-between; gap: 12px; }}
.model-name {{ font: 400 0.9rem/1.2 var(--f-body); letter-spacing: 0.14em; text-transform: uppercase; color: var(--accent); }}
h1 {{
  margin: 0; font: 500 clamp(3.5rem, 6.8vw, 5.8rem)/0.9 var(--f-display);
  letter-spacing: -0.01em; text-wrap: balance;
}}
h1 em {{ font-style: italic; font-weight: 400; color: var(--accent); }}
.lead {{ margin: 0; font-size: 1.05rem; line-height: 1.55; max-width: 36ch; text-wrap: pretty; }}
.finishes {{ display: grid; gap: 8px; }}
.swatches {{ display: flex; flex-wrap: wrap; gap: 7px; }}
.sw {{
  appearance: none; cursor: pointer; display: inline-flex; align-items: center; gap: 8px;
  padding: 6px 12px 6px 6px; border-radius: 999px; border: 1px solid var(--line);
  background: var(--surface); color: var(--ink); font: 500 0.82rem/1 var(--f-body);
}}
.sw i {{ width: 20px; height: 20px; border-radius: 50%; display: block; box-shadow: inset 0 0 0 1px rgba(0, 0, 0, 0.22); }}
.sw[data-finish="chrome"] i {{ background: var(--sw-chrome); }}
.sw[data-finish="brass"] i {{ background: var(--sw-brass); }}
.sw[data-finish="bronze"] i {{ background: var(--sw-bronze); }}
.sw[data-finish="graphite"] i {{ background: var(--sw-graphite); }}
.sw[data-surface="stone"] i {{ background: var(--door-stone); }}
.sw[data-surface="oak"] i {{ background: var(--door-oak); }}
.sw[data-surface="obsidian"] i {{ background: var(--door-obsidian); }}
.sw[data-surface="alabaster"] i {{ background: var(--door-alabaster); }}
.sw[aria-pressed="true"] {{ border-color: var(--ink); box-shadow: inset 0 0 0 1px var(--ink); }}
.small {{ margin: 0; font-size: 0.81rem; color: var(--muted); }}
.spec {{ margin: 0; display: grid; grid-template-columns: auto minmax(0, 1fr); border-top: 1px solid var(--line); }}
.spec dt, .spec dd {{ margin: 0; padding: 8px 0; border-bottom: 1px solid var(--line); }}
.spec dt {{ color: var(--muted); font-size: 0.85rem; padding-right: 20px; }}
.spec dd {{ font-variant-numeric: tabular-nums; text-align: right; font-size: 0.92rem; }}

/* ---- sections ---- */
section {{ display: grid; gap: 22px; }}
.head {{ display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between; gap: 6px 24px; border-bottom: 1px solid var(--line); padding-bottom: 12px; }}
h2 {{ margin: 0; font: 500 clamp(2.1rem, 3.8vw, 2.9rem)/1.05 var(--f-display); letter-spacing: 0; text-wrap: balance; }}
.cols {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 280px), 1fr)); gap: 18px 40px; }}
.cols p {{ margin: 0; max-width: 62ch; text-wrap: pretty; }}

.figs {{ display: grid; grid-template-columns: minmax(0, var(--fw)) minmax(0, var(--sw)); gap: clamp(16px, 4vw, 56px); align-items: end; max-width: 820px; }}
figure {{ margin: 0; display: grid; gap: 8px; min-width: 0; }}
.dimfig {{ width: 100%; height: auto; display: block; overflow: visible; }}
.dimfig .ext {{ stroke: var(--muted); stroke-width: 0.16; }}
.dimfig .dimln {{ stroke: var(--ink); stroke-width: 0.2; }}
.dimfig .arrowhead {{ fill: var(--ink); }}
.dimfig .dimtx {{ font: 500 3.1px var(--f-mono); fill: var(--ink); }}
.dimfig .axis {{ stroke: var(--accent); stroke-width: 0.45; stroke-dasharray: 2.6 0.9 0.6 0.9; fill: none; }}
.dimfig .axis-c {{ stroke: var(--accent); stroke-width: 0.45; fill: none; }}
.dimfig .note {{ font: 500 2.4px var(--f-mono); fill: var(--muted); letter-spacing: 0.04em; }}
.dimfig .tag {{ font: 500 2.6px var(--f-mono); fill: var(--accent); paint-order: stroke; stroke: var(--paper); stroke-width: 0.9px; stroke-linejoin: round; }}
.dimfig .door {{ fill: var(--line); }}
figcaption {{ font: 300 0.85rem/1.4 var(--f-body); color: var(--muted); }}

.steps {{ margin: 0; padding: 0; list-style: none; display: grid; gap: 0; counter-reset: s; border-top: 1px solid var(--line); }}
.steps li {{ counter-increment: s; display: grid; grid-template-columns: 2.2rem minmax(0, 1fr); gap: 12px; padding: 14px 0; border-bottom: 1px solid var(--line); }}
.steps li::before {{ content: counter(s); font: 500 1.35rem/1.2 var(--f-display); color: var(--accent); }}
.steps p {{ margin: 0; max-width: 64ch; }}
.num {{ font-family: var(--f-mono); font-size: 0.92em; white-space: nowrap; }}

footer {{ border-top: 1px solid var(--line); padding-top: 16px; display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px 24px; }}

@media (max-width: 860px) {{
  .hero {{ grid-template-columns: minmax(0, 1fr); }}
  .stage {{ aspect-ratio: 1 / 1.08; }}
  .lead {{ max-width: none; }}
}}
@media (max-width: 640px) {{ .hint {{ display: none; }} }}
@media (max-width: 560px) {{
  .figs {{ grid-template-columns: minmax(0, 1fr); }}
  .figs figure:last-child {{ width: min(100%, calc(100% * var(--sw) / var(--fw))); }}
  .seg button {{ padding: 8px 10px; }}
}}
@media (prefers-reduced-motion: reduce) {{ * {{ scroll-behavior: auto !important; }} }}
</style>
<script type="importmap">
{{ "imports": {{
  "three": "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js",
  "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"
}} }}
</script>
</head>
<body>

<div class="wrap">
  <header class="masthead">
    <div class="masthead-left">
      <div class="brand">
        <span class="wordmark" role="img" aria-label="OTLIKA">OTLIKA</span>
        <span class="tagline">Luxury furniture handles</span>
      </div>
      <div class="doc">
        <span class="doc-1" id="doc-kind">Sculptural cabinet handle</span>
        <span class="doc-2">Design presentation</span>
        <span class="doc-3">Collection · Models 01–05</span>
      </div>
    </div>
    <div class="mast-actions">
      <button type="button" class="pill-btn" id="copy-link" aria-label="Copy link to current model">Copy link</button>
      <button type="button" class="pill-btn" id="theme-toggle" aria-label="Toggle light and dark theme">Theme</button>
    </div>
  </header>

  <nav class="collection" aria-label="Handle collection">
    <div class="collection-head">
      <span class="label">Collection · 5 Pieces</span>
      <span class="small">Solid cast brass · CNC finished · keys 1–5 or ← / →</span>
    </div>
    <div class="model-grid" role="group" aria-label="Select handle model">
{gallery_cards}
    </div>
  </nav>

  <div class="hero">
    <div class="stage" id="stage" aria-label="Interactive 3D view of the handle. Drag to turn it.">
      <div class="stage-status" id="stage-status">Loading the 3D view…</div>
      <span class="label hint">Drag to turn · pinch or scroll to zoom · right-drag or two fingers to move</span>
      <div class="zoom" role="group" aria-label="Zoom">
        <button type="button" id="z-in" aria-label="Zoom in">+</button>
        <button type="button" id="z-out" aria-label="Zoom out">−</button>
      </div>
      <div class="toast" id="zoom-toast" role="status">Pinch to zoom, or click the view and then scroll</div>
      <div class="seg scene-switch" role="group" aria-label="Scene">
        <button type="button" id="s-studio" data-scene="studio" aria-pressed="true">Studio</button>
        <button type="button" id="s-room" data-scene="room" aria-pressed="false">On a drawer</button>
      </div>
      <div class="bar">
        <div class="seg" role="group" aria-label="Camera view" id="views-studio">
          <button type="button" id="v-three" data-view="three" aria-pressed="true">¾ view</button>
          <button type="button" id="v-front" data-view="front" aria-pressed="false">Front</button>
          <button type="button" id="v-side" data-view="side" aria-pressed="false">Side</button>
          <button type="button" id="v-back" data-view="back" aria-pressed="false">Back</button>
        </div>
        <div class="seg" role="group" aria-label="Camera view" id="views-room" hidden>
          <button type="button" id="v-wide" data-view="wide" aria-pressed="false">Room</button>
          <button type="button" id="v-standing" data-view="standing" aria-pressed="false">Standing</button>
          <button type="button" id="v-close" data-view="close" aria-pressed="false">Close-up</button>
        </div>
        <div class="bar-right">
          <button type="button" class="toggle" id="spin-toggle" aria-pressed="false"><span class="dot" aria-hidden="true"></span>Turntable</button>
          <button type="button" class="toggle" id="door-toggle" aria-pressed="true"><span class="dot" aria-hidden="true"></span>Door panel</button>
        </div>
      </div>
    </div>

    <div class="intro">
      <div class="model-kicker">
        <span class="label">Model</span>
        <span class="model-name" id="m-name">Intertwined Links</span>
      </div>
      <h1>Model <em id="m-num">01</em></h1>
      <p class="lead" id="m-lead"></p>
      <div class="finishes">
        <span class="label">Metal finish</span>
        <div class="swatches" role="group" aria-label="Finish preview">
          <button type="button" class="sw" data-finish="chrome" aria-pressed="true"><i aria-hidden="true"></i>Mirror chrome</button>
          <button type="button" class="sw" data-finish="brass" aria-pressed="false"><i aria-hidden="true"></i>Brass PVD</button>
          <button type="button" class="sw" data-finish="bronze" aria-pressed="false"><i aria-hidden="true"></i>Bronze PVD</button>
          <button type="button" class="sw" data-finish="graphite" aria-pressed="false"><i aria-hidden="true"></i>Graphite PVD</button>
        </div>
      </div>
      <div class="finishes">
        <span class="label">Cabinet surface</span>
        <div class="swatches" role="group" aria-label="Cabinet surface">
          <button type="button" class="sw" data-surface="stone" aria-pressed="true"><i aria-hidden="true"></i>Warm stone</button>
          <button type="button" class="sw" data-surface="oak" aria-pressed="false"><i aria-hidden="true"></i>Smoked oak</button>
          <button type="button" class="sw" data-surface="obsidian" aria-pressed="false"><i aria-hidden="true"></i>Obsidian matte</button>
          <button type="button" class="sw" data-surface="alabaster" aria-pressed="false"><i aria-hidden="true"></i>Alabaster</button>
        </div>
      </div>
      <dl class="spec" id="m-spec"></dl>
      <p class="small" id="room-hint">Choose “On a drawer” above the 3D view to inspect the handle at real size on a chest of drawers.</p>
    </div>
  </div>

  <section aria-labelledby="h-design">
    <div class="head"><h2 id="h-design">The design</h2><span class="label" id="d-sub"></span></div>
    <div class="cols" id="d-cols"></div>
  </section>

  <section aria-labelledby="h-dims">
    <div class="head"><h2 id="h-dims">Dimensions</h2><span class="label">Millimetres · both views at the same scale</span></div>
    <div class="figs" id="dims-figs"></div>
  </section>

  <section aria-labelledby="h-fix">
    <div class="head"><h2 id="h-fix">Fixing</h2><span class="label" id="f-sub"></span></div>
    <ol class="steps" id="f-steps"></ol>
  </section>

  <footer>
    <span class="label">OTLIKA · Luxury furniture handles</span>
    <span class="small" id="foot-note">Collection design presentation. Dimensions in millimetres. Details may change during final engineering.</span>
  </footer>
</div>

<script type="module">
const MODELS = {models_json};

const stage = document.getElementById('stage');
const statusEl = document.getElementById('stage-status');
const fail = (msg) => {{ statusEl.textContent = msg; statusEl.hidden = false; }};

let THREE, OrbitControls;
try {{
  THREE = await import('three');
  ({{ OrbitControls }} = await import('three/addons/controls/OrbitControls.js'));
}} catch (e) {{
  fail('The 3D view could not load. The drawings below show the handle in full.');
  throw e;
}}
const V3 = (x, y, z) => new THREE.Vector3(x, y, z);

// ---- renderer (opaque framebuffer + AgX tone mapping for locked 120fps) ----
let renderer;
try {{
  renderer = new THREE.WebGLRenderer({{ antialias: true, alpha: false, powerPreference: 'high-performance' }});
}} catch (e) {{
  fail('This browser cannot show the 3D view. The drawings below show the handle in full.');
  throw e;
}}
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.toneMapping = THREE.AgXToneMapping ?? THREE.ACESFilmicToneMapping;
renderer.shadowMap.enabled = false;
renderer.shadowMap.autoUpdate = false;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.domElement.setAttribute('aria-hidden', 'true');
stage.prepend(renderer.domElement);
const maxAniso = renderer.capabilities.getMaxAnisotropy();
const isCoarse = window.matchMedia('(pointer: coarse)').matches;

const isDarkMode = () => {{
  const attr = document.documentElement.getAttribute('data-theme');
  if (attr === 'dark') return true;
  if (attr === 'light') return false;
  return window.matchMedia('(prefers-color-scheme: dark)').matches;
}};
const studioBgColor = () => (isDarkMode() ? 0x1a1815 : 0xdad3c7);

let seed = 20261104;
const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;

function canvasTex(w, h, draw, repeat, srgb = true) {{
  const cv = document.createElement('canvas'); cv.width = w; cv.height = h;
  draw(cv.getContext('2d'), w, h);
  const t = new THREE.CanvasTexture(cv);
  if (srgb) t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = maxAniso;
  if (repeat) {{ t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(...repeat); }}
  return t;
}}

// ---- tactile architectural surface textures ----
const plasterTex = canvasTex(512, 512, (g, w, h) => {{
  g.fillStyle = '#f6f3ee';
  g.fillRect(0, 0, w, h);
  const grd = g.createRadialGradient(w * 0.44, h * 0.34, 24, w * 0.5, h * 0.5, w * 0.65);
  grd.addColorStop(0.0, 'rgba(255,255,255,0.22)');
  grd.addColorStop(1.0, 'rgba(30,24,18,0.12)');
  g.fillStyle = grd;
  g.fillRect(0, 0, w, h);
  for (let i = 0; i < 3600; i++) {{
    const v = 195 + Math.round(rnd() * 55);
    g.fillStyle = `rgba(${{v}},${{v - 2}},${{v - 5}},0.09)`;
    g.fillRect(rnd() * w, rnd() * h, 1 + rnd() * 2.5, 1 + rnd() * 2.5);
  }}
}}, null, true);

const smokedOakTex = canvasTex(512, 512, (g, w, h) => {{
  g.fillStyle = '#412f20';
  g.fillRect(0, 0, w, h);
  for (let i = 0; i < 520; i++) {{
    const x = rnd() * w;
    const tone = rnd() > 0.42 ? 'rgba(24,15,9,0.32)' : 'rgba(112,84,58,0.17)';
    g.strokeStyle = tone;
    g.lineWidth = 0.6 + rnd() * 2.2;
    g.beginPath();
    for (let y = 0; y <= h; y += 16) {{
      const dx = Math.sin(y * 0.014 + i) * 3.5;
      y ? g.lineTo(x + dx, y) : g.moveTo(x + dx, y);
    }}
    g.stroke();
  }}
}}, [1.6, 1.6], true);

// ---- Architectural Window-Mullion Studio HDRI (sharp crisp liquid-metal highlights) ----
function studioEnvScene() {{
  const s = new THREE.Scene();
  s.add(new THREE.Mesh(new THREE.SphereGeometry(40, 64, 32), new THREE.ShaderMaterial({{
    side: THREE.BackSide, depthWrite: false,
    vertexShader: 'varying vec3 vD; void main(){{ vD = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }}',
    fragmentShader: `varying vec3 vD;
      void main(){{
        float y = vD.y;
        vec3 top = vec3(0.03, 0.03, 0.036);
        vec3 hor = vec3(0.56, 0.51, 0.44);
        vec3 low = vec3(0.30, 0.27, 0.23);
        vec3 col = y > 0.0 ? mix(hor, top, smoothstep(0.06, 0.70, y)) : mix(hor, low, smoothstep(0.0, 0.65, -y));
        // Negative-fill dark camera & flank flags for high-contrast mirror chrome streaks
        float camFlag = smoothstep(0.76, 0.96, vD.z) * (1.0 - smoothstep(0.08, 0.26, abs(y)));
        float sideFlag = smoothstep(0.86, 0.98, abs(vD.x)) * (1.0 - smoothstep(0.20, 0.55, abs(y)));
        col *= 1.0 - 0.94 * max(camFlag, sideFlag * 0.78);
        gl_FragColor = vec4(col, 1.0);
      }}`,
  }})));
  const softbox = (w, h, intensity, x, y, z, tint = [1, 1, 1], mullions = false) => {{
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.ShaderMaterial({{
      side: THREE.DoubleSide,
      uniforms: {{
        uCol: {{ value: new THREE.Vector3(tint[0] * intensity, tint[1] * intensity, tint[2] * intensity) }},
        uMul: {{ value: mullions ? 1.0 : 0.0 }},
      }},
      vertexShader: 'varying vec2 vUv; void main(){{ vUv = uv * 2.0 - 1.0; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }}',
      fragmentShader: `uniform vec3 uCol; uniform float uMul; varying vec2 vUv;
        void main(){{
          float r = pow(abs(vUv.x), 3.0) + pow(abs(vUv.y), 3.0);
          float falloff = smoothstep(1.04, 0.08, r);
          float bar = 1.0;
          if (uMul > 0.5) {{
            float bx = smoothstep(0.04, 0.08, abs(vUv.x)) * smoothstep(0.04, 0.08, abs(abs(vUv.x) - 0.52));
            float by = smoothstep(0.05, 0.10, abs(vUv.y));
            bar = 0.08 + 0.92 * min(bx, by);
          }}
          gl_FragColor = vec4(uCol * (0.28 + 0.72 * falloff) * bar * step(r, 1.04), 1.0);
        }}`,
    }}));
    m.position.set(x, y, z); m.lookAt(0, 0, 0); s.add(m);
  }};
  softbox(26, 13, 15.0, -13, 14, 9, [0.96, 0.99, 1.0], true);  // cool north-facing architectural skylight with mullions
  softbox(13, 10, 6.0, 12, 8, 13, [1.0, 0.98, 0.94]);            // broad right fill softbox
  softbox(2.4, 22, 12.5, 16, 2, 3, [1.0, 0.95, 0.88]);           // tall warm right edge strip
  softbox(1.8, 16, 11.0, -7, 0, 16, [0.98, 0.99, 1.0]);          // crisp front specular highlight strip
  softbox(24, 2.2, 7.8, 0, 17, -3);                              // overhead studio scrim
  softbox(18, 2.6, 5.4, 0, 6, -17, [1.0, 0.94, 0.85]);           // warm back rim strip
  softbox(14, 9, 1.8, -12, -11, 7, [1.0, 0.92, 0.80]);           // warm travertine floor bounce
  return s;
}}

const pmrem = new THREE.PMREMGenerator(renderer);
const envStudio = pmrem.fromScene(studioEnvScene(), 0.008).texture;
let envRoom = null;

const scene = new THREE.Scene();
scene.background = new THREE.Color(studioBgColor());

const FINISH = {{
  chrome:   {{ color: 0xe6e9ed, roughness: 0.018, clearcoat: 0.40, clearcoatRoughness: 0.02, envMapIntensity: 1.28 }},
  brass:    {{ color: 0xecd28d, roughness: 0.065, clearcoat: 0.25, clearcoatRoughness: 0.05, envMapIntensity: 1.22 }},
  bronze:   {{ color: 0xa67c5b, roughness: 0.12,  clearcoat: 0.16, clearcoatRoughness: 0.10, envMapIntensity: 1.22 }},
  graphite: {{ color: 0x6b7078, roughness: 0.10,  clearcoat: 0.20, clearcoatRoughness: 0.08, envMapIntensity: 1.26 }},
}};
const mat = new THREE.MeshPhysicalMaterial({{
  metalness: 1, vertexColors: true,
  color: FINISH.chrome.color, roughness: FINISH.chrome.roughness,
  clearcoat: FINISH.chrome.clearcoat, clearcoatRoughness: FINISH.chrome.clearcoatRoughness,
  envMapIntensity: FINISH.chrome.envMapIntensity,
}});

const SURFACES = {{
  stone:     {{ color: 0xd8cfc1, roomColor: 0xb0a596, map: plasterTex, roughness: 0.92 }},
  oak:       {{ color: 0xffffff, roomColor: 0xffffff, map: smokedOakTex, roughness: 0.52 }},
  obsidian:  {{ color: 0x262422, roomColor: 0x242220, map: null, roughness: 0.72 }},
  alabaster: {{ color: 0xefece5, roomColor: 0xe8e4dc, map: plasterTex, roughness: 0.86 }},
}};
// Lightweight MeshStandardMaterial on Studio door panel (zero clearcoat overdraw!)
const doorMat = new THREE.MeshStandardMaterial({{ color: SURFACES.stone.color, map: plasterTex, roughness: SURFACES.stone.roughness }});

// ---- studio ----
const studio = new THREE.Group();
const studioHandle = new THREE.Mesh(new THREE.BufferGeometry(), mat);
studio.add(studioHandle);
const shadowMat = new THREE.MeshBasicMaterial({{ transparent: true, depthWrite: false, opacity: 0.96 }});
const studioShadow = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), shadowMat);
studioShadow.position.set(0, 0, 0.04);
studio.add(studioShadow);
const door = new THREE.Mesh(new THREE.PlaneGeometry(1600, 1800), doorMat);
door.position.set(0, 0, -0.05);
studio.add(door);
scene.add(studio);

// ---- lazy room scene (chest of drawers + tall vertical cabinet) ----
const HANDLE_FROM_FLOOR = 0.6957;
const FH = 242.67, GAP = 3, CW = 1400;
const X = 0, floorY = -HANDLE_FROM_FLOOR * 1000;
const CAB_HANDLE_Y = floorY + 1050;
const room = new THREE.Group();
room.visible = false;
scene.add(room);
const drawerGroup = new THREE.Group();
const cabinetGroup = new THREE.Group();
cabinetGroup.visible = false;
room.add(drawerGroup, cabinetGroup);
let roomBuilt = false;
let roomHandles = [], roomShadows = [], drawerYs = [];
let cabinetHandles = [], cabinetShadows = [];
let drawerMat = null;

function buildRoomScene() {{
  if (roomBuilt) return;
  roomBuilt = true;
  const rs = new THREE.Scene();
  const mb = (r, g, b) => new THREE.MeshBasicMaterial({{ color: new THREE.Color(r, g, b), side: THREE.BackSide }});
  const envBox = new THREE.Mesh(new THREE.BoxGeometry(6, 3, 6),
    [mb(0.44, 0.40, 0.35), mb(0.40, 0.37, 0.32), mb(0.58, 0.56, 0.52), mb(0.30, 0.20, 0.12), mb(0.47, 0.43, 0.38), mb(0.52, 0.48, 0.42)]);
  envBox.position.set(0.3, 1.5 - HANDLE_FROM_FLOOR, 2.5);
  rs.add(envBox);
  const lamp = (w, h, k, x, y, z, rx, ry, tint = [1, 0.985, 0.96]) => {{
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({{ side: THREE.DoubleSide }}));
    m.material.color.setRGB(tint[0] * k, tint[1] * k, tint[2] * k);
    m.position.set(x, y, z); m.rotation.set(rx, ry, 0); rs.add(m);
  }};
  lamp(1.7, 1.6, 10, -2.69, 0.75, 1.1, 0, Math.PI / 2, [0.96, 0.98, 1]);
  lamp(0.5, 0.5, 5.5, 0.3, 2.29, 1.5, Math.PI / 2, 0);
  lamp(0.5, 0.5, 5.5, 0.3, 2.29, 0.1, Math.PI / 2, 0);
  const envChest = new THREE.Mesh(new THREE.BoxGeometry(1.4, 0.85, 0.48), new THREE.MeshBasicMaterial({{ color: new THREE.Color(0.30, 0.27, 0.23) }}));
  envChest.position.set(0, -HANDLE_FROM_FLOOR + 0.425, -0.26);
  rs.add(envChest);
  envRoom = pmrem.fromScene(rs, 0.015).texture;

  const oak = canvasTex(1024, 1024, (g, w, h) => {{
    const planks = 7, pw = w / planks;
    for (let i = 0; i < planks; i++) {{
      let y = -rnd() * h;
      while (y < h) {{
        const len = 380 + rnd() * 520, l = 0.88 + rnd() * 0.22;
        g.save(); g.beginPath(); g.rect(i * pw, y, pw, len); g.clip();
        g.fillStyle = `rgb(${{Math.round(182 * l)}},${{Math.round(140 * l)}},${{Math.round(98 * l)}})`;
        g.fillRect(i * pw, y, pw, len);
        for (let k = 0; k < 34; k++) {{
          g.strokeStyle = `rgba(96,62,34,${{0.04 + rnd() * 0.12}})`; g.lineWidth = 0.5 + rnd() * 1.6;
          const x0 = i * pw + rnd() * pw, ph = rnd() * 6;
          g.beginPath();
          for (let t = 0; t <= len; t += 12) {{ const x = x0 + Math.sin((y + t) * 0.008 + ph) * 3; t ? g.lineTo(x, y + t) : g.moveTo(x, y + t); }}
          g.stroke();
        }}
        g.restore();
        g.fillStyle = 'rgba(45,28,16,0.5)'; g.fillRect(i * pw, y + len - 1.5, pw, 1.5);
        y += len;
      }}
      g.fillStyle = 'rgba(45,28,16,0.55)'; g.fillRect(i * pw, 0, 1.6, h);
    }}
  }}, [8000 / 1100, 8000 / 1100]);
  const brushed = canvasTex(512, 512, (g, w, h) => {{
    g.fillStyle = '#ffffff'; g.fillRect(0, 0, w, h);
    for (let i = 0; i < 700; i++) {{ g.fillStyle = `rgba(60,48,36,${{0.003 + rnd() * 0.011}})`; g.fillRect(rnd() * w, 0, 0.4 + rnd() * 1.2, h); }}
  }}, [1.5, 1]);
  const art = canvasTex(660, 460, (g, w, h) => {{
    g.fillStyle = '#ece5d9'; g.fillRect(0, 0, w, h);
    g.fillStyle = '#c9a674'; g.beginPath(); g.arc(250, 245, 148, 0, Math.PI * 2); g.fill();
    g.fillStyle = '#2e2a26'; g.fillRect(372, 86, 140, 290);
    g.fillStyle = 'rgba(120,96,70,0.55)'; g.beginPath(); g.arc(442, 300, 70, 0, Math.PI * 2); g.fill();
    g.strokeStyle = '#8a7c69'; g.lineWidth = 3; g.beginPath(); g.moveTo(70, 392); g.lineTo(590, 392); g.stroke();
  }});
  const stoneTex = canvasTex(256, 256, (g, w, h) => {{
    g.fillStyle = '#e7e0d5'; g.fillRect(0, 0, w, h);
    for (let i = 0; i < 18; i++) {{
      g.strokeStyle = `rgba(148,136,120,${{0.10 + rnd() * 0.16}})`;
      g.lineWidth = 0.8 + rnd() * 2.2;
      g.beginPath();
      let x = rnd() * w, y = rnd() * h;
      g.moveTo(x, y);
      for (let s = 0; s < 5; s++) {{ x += (rnd() - 0.3) * 58; y += (rnd() - 0.5) * 34; g.lineTo(x, y); }}
      g.stroke();
    }}
  }}, [1.4, 1.4]);

  drawerMat = new THREE.MeshStandardMaterial({{ color: 0xb0a596, map: brushed, roughness: 0.42 }});
  const carcassMat = new THREE.MeshStandardMaterial({{ color: 0x8f8476, map: brushed, roughness: 0.48 }});
  const addTo = (parent, geo, m, x, y, z, cast = true) => {{ const o = new THREE.Mesh(geo, m); o.position.set(x, y, z); o.castShadow = cast; o.receiveShadow = true; parent.add(o); return o; }};
  const box = (w, h, d) => new THREE.BoxGeometry(w, h, d);

  // Shared architectural room shell (wall, baseboard, oak floor)
  const plaster = new THREE.MeshStandardMaterial({{ color: 0xdcd3c5, roughness: 0.95 }});
  addTo(room, new THREE.PlaneGeometry(8000, 3400), plaster, X, floorY + 1700, -500, false);
  addTo(room, box(8000, 90, 18), new THREE.MeshStandardMaterial({{ color: 0xebe5da, roughness: 0.8 }}), X, floorY + 45, -491);
  const floor = addTo(room, new THREE.PlaneGeometry(8000, 8000), new THREE.MeshStandardMaterial({{ map: oak, roughness: 0.52 }}), X, floorY, 1500, false);
  floor.rotation.x = -Math.PI / 2;

  // 1) 3-drawer chest group (horizontal knobs & pulls)
  addTo(drawerGroup, box(CW, 740, 460), carcassMat, X, floorY + 450, -250);
  addTo(drawerGroup, box(CW + 20, 25, 500), drawerMat, X, floorY + 832.5, -240);
  addTo(drawerGroup, box(CW - 60, 80, 420), new THREE.MeshStandardMaterial({{ color: 0x3a342e, roughness: 0.7 }}), X, floorY + 40, -280);
  for (let k = 0; k < 3; k++) {{
    const y = floorY + 817 - FH / 2 - k * (FH + GAP);
    drawerYs.push(y);
    addTo(drawerGroup, box(CW - 2 * GAP, FH, 20), drawerMat, X, y, -10);
    const rsMesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), shadowMat);
    rsMesh.position.set(0, y, 0.08);
    drawerGroup.add(rsMesh);
    roomShadows.push(rsMesh);
    const h = new THREE.Mesh(new THREE.BufferGeometry(), mat);
    drawerGroup.add(h);
    roomHandles.push(h);
  }}
  addTo(drawerGroup, box(720, 520, 26), new THREE.MeshStandardMaterial({{ color: 0x2b2622, roughness: 0.6 }}), X + 90, floorY + 1530, -487);
  addTo(drawerGroup, new THREE.PlaneGeometry(660, 460), new THREE.MeshStandardMaterial({{ map: art, roughness: 0.9 }}), X + 90, floorY + 1530, -473.8, false);
  const vase = addTo(drawerGroup, new THREE.LatheGeometry([[0, 0], [58, 0], [72, 30], [93, 110], [88, 172], [56, 232], [34, 272], [39, 304], [33, 306]].map(([r, y]) => new THREE.Vector2(r, y)), 64),
    new THREE.MeshPhysicalMaterial({{ color: 0xe9e2d6, roughness: 0.42, clearcoat: 0.7, clearcoatRoughness: 0.2 }}), X + 480, floorY + 845, -270);
  vase.material.side = THREE.DoubleSide;
  addTo(drawerGroup, box(255, 34, 185), new THREE.MeshStandardMaterial({{ color: 0x5c5247, roughness: 0.8 }}), X - 470, floorY + 862, -255).rotation.y = 0.06;
  addTo(drawerGroup, box(238, 28, 172), new THREE.MeshStandardMaterial({{ color: 0xb9ac97, roughness: 0.85 }}), X - 462, floorY + 893, -262).rotation.y = -0.05;

  // 2) Tall vertical double-door cabinet group (vertical cabinet pulls)
  const plinthMat = new THREE.MeshStandardMaterial({{ color: 0x3a342e, roughness: 0.72 }});
  addTo(cabinetGroup, box(1200, 80, 460), plinthMat, -54, floorY + 40, -255);
  addTo(cabinetGroup, box(1200, 2040, 480), carcassMat, -54, floorY + 1100, -260);
  addTo(cabinetGroup, box(596, 2034, 20), drawerMat, -354, floorY + 1100, -10);
  addTo(cabinetGroup, box(596, 2034, 20), drawerMat, 246, floorY + 1100, -10);
  // Adjacent veined-marble counter & sculpted travertine bowl (quiet architectural vignette)
  addTo(cabinetGroup, box(700, 850, 520), carcassMat, -1020, floorY + 425, -245);
  addTo(cabinetGroup, box(712, 28, 534), new THREE.MeshStandardMaterial({{ map: stoneTex, roughness: 0.36 }}), -1020, floorY + 864, -240);
  const bowl = addTo(cabinetGroup, new THREE.LatheGeometry([[0, 0], [82, 0], [116, 44], [126, 98], [112, 102], [102, 52], [68, 14], [0, 12]].map(([r, y]) => new THREE.Vector2(r, y)), 48),
    new THREE.MeshStandardMaterial({{ color: 0xded5c6, roughness: 0.82 }}), -910, floorY + 878, -220);
  bowl.material.side = THREE.DoubleSide;
  [0, -108].forEach((hx) => {{
    const cs = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), shadowMat);
    cs.position.set(hx, CAB_HANDLE_Y, 0.08);
    cabinetGroup.add(cs);
    cabinetShadows.push(cs);
    const ch = new THREE.Mesh(new THREE.BufferGeometry(), mat);
    cabinetGroup.add(ch);
    cabinetHandles.push(ch);
  }});

  applySurface(activeSurface);
  if (geomCache.has(activeId)) applyAssetsToScene(geomCache.get(activeId), shadowCache.get(activeId));
}}

// ---- lights ----
const hemi = new THREE.HemisphereLight(0xfff8ee, 0xb5a893, 0.72);
const sun = new THREE.DirectionalLight(0xfff6ea, 1.50);
sun.castShadow = false;
sun.shadow.mapSize.set(1024, 1024);
sun.shadow.bias = -0.0004;
const rimLight = new THREE.DirectionalLight(0xdbe7ff, 0.55);
rimLight.position.set(110, 60, -140);
scene.add(hemi, sun, sun.target, rimLight);

function placeSun(p, t, half, near, far) {{
  sun.position.copy(p); sun.target.position.copy(t);
  Object.assign(sun.shadow.camera, {{ left: -half, right: half, top: half, bottom: -half, near, far }});
  sun.shadow.camera.updateProjectionMatrix();
}}

// ---- asset loaders + caches ----
const geomCache = new Map();
const pendingFetch = new Map();
const shadowCache = new Map();
const texLoader = new THREE.TextureLoader();

function loadShadowTex(modelId) {{
  if (shadowCache.has(modelId)) return Promise.resolve(shadowCache.get(modelId));
  return new Promise((resolve) => {{
    texLoader.load(MODELS[modelId].shadowUrl, (tex) => {{
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.anisotropy = maxAniso;
      shadowCache.set(modelId, tex);
      resolve(tex);
    }}, undefined, () => resolve(null));
  }});
}}

async function loadGeometry(modelId) {{
  if (geomCache.has(modelId)) return geomCache.get(modelId);
  if (pendingFetch.has(modelId)) return pendingFetch.get(modelId);
  const task = (async () => {{
    const m = MODELS[modelId];
    const [resp, _] = await Promise.all([fetch(m.meshUrl), loadShadowTex(modelId)]);
    if (!resp.ok) throw new Error('HTTP ' + resp.status);
    let buf;
    if (typeof DecompressionStream === 'function' && resp.body) {{
      buf = await new Response(resp.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
    }} else {{
      throw new Error('Gzip DecompressionStream unsupported');
    }}
    const meta = m.meta;
    const nv = meta.nv, ni = meta.ni;
    const idxBytes = ni * (meta.idx32 ? 4 : 2);
    const expected = nv * 12 + idxBytes + nv * 3;
    if (buf.byteLength !== expected) throw new Error(`Corrupt mesh payload: ${{buf.byteLength}} != ${{expected}}`);
    const p16 = new Int16Array(buf, 0, nv * 3);
    const n16 = new Int16Array(buf, nv * 6, nv * 3);
    const idx = meta.idx32 ? new Uint32Array(buf, nv * 12, ni) : new Uint16Array(buf, nv * 12, ni);
    const ao8 = new Uint8Array(buf, nv * 12 + idxBytes, nv * 3);
    const pos = new Float32Array(nv * 3);
    for (let i = 0; i < nv * 3; i++) pos[i] = p16[i] * meta.scale + meta.offset[i % 3];
    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geom.setAttribute('normal', new THREE.BufferAttribute(n16, 3, true));
    geom.setAttribute('color', new THREE.BufferAttribute(ao8, 3, true));
    geom.setIndex(new THREE.BufferAttribute(idx, 1));
    geomCache.set(modelId, geom);
    pendingFetch.delete(modelId);
    return geom;
  }})();
  pendingFetch.set(modelId, task);
  return task;
}}

let activeId = '01';
let activeSurface = 'stone';
const handleWorldBox = new THREE.Box3();
const modelState = () => {{
  const m = MODELS[activeId], bmin = m.meta.bmin, bmax = m.meta.bmax;
  const cx = (bmin[0] + bmax[0]) / 2, cy = (bmin[1] + bmax[1]) / 2, cz = (bmin[2] + bmax[2]) / 2;
  const bw = bmax[0] - bmin[0], bh = bmax[1] - bmin[1], bd = bmax[2] - bmin[2];
  return {{ m, cx, cy, cz, bw, bh, bd }};
}};

// ---- camera, controls, zero-GC 120fps render loop ----
const camera = new THREE.PerspectiveCamera(28, 1, 1, 3000);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enablePan = true;
controls.screenSpacePanning = true;
controls.enableDamping = true;
controls.dampingFactor = 0.065;
const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const STUDIO_DIRS = {{ three: [-0.42, 0.26, 0.87], front: [0, 0, 1], side: [-1, 0, 0], back: [0, 0, -1] }};

// Pre-allocated scratch math objects (zero GC per frame)
const _v0 = new THREE.Vector3(), _v1 = new THREE.Vector3(), _v2 = new THREE.Vector3();
const _sph = new THREE.Spherical(), _plane = new THREE.Plane(), _hitPt = new THREE.Vector3();
const _boxMin = new THREE.Vector3(), _boxMax = new THREE.Vector3();
const _ray = new THREE.Raycaster(), _ndc = new THREE.Vector2();
let stageRect = {{ left: 0, top: 0, width: 1, height: 1 }};

let rafId = 0, inTick = false;
let tween = null, zoomAnim = null, mode = 'studio', sized = false, autoSpin = false, lastNow = 0, shown = false;
function requestRender() {{
  if (!inTick && !rafId && sized) rafId = requestAnimationFrame(tick);
}}

function viewPose(mode, name) {{
  const {{ m, bw, bh, cz }} = modelState();
  if (mode === 'studio') {{
    const target = V3(0, 0, cz);
    const t = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
    const dist = Math.max((bh * 0.52 + 12) / t, (bw * 0.56 + 22) / (t * camera.aspect));
    return {{ target, pos: V3(...STUDIO_DIRS[name]).normalize().multiplyScalar(dist).add(target) }};
  }}
  const isVert = m.mountType === 'vertical';
  const closeZ = Math.max(290, bw * 2.75);
  const ROOM_POSES = isVert
    ? {{
        wide:     {{ target: [-54, floorY + 1100, -240], pos: [820, floorY + 1350, 3100], widen: 1 }},
        standing: {{ target: [-54, CAB_HANDLE_Y, 0],     pos: [280, CAB_HANDLE_Y + 180, 1080], widen: 1 }},
        close:    {{ target: [0, CAB_HANDLE_Y, cz],      pos: [-230, CAB_HANDLE_Y + 45, 460], widen: 0 }},
      }}
    : {{
        wide:     {{ target: [0, floorY + 760, -250], pos: [700, floorY + 1500, 2750], widen: 1 }},
        standing: {{ target: [0, -90, 0], pos: [260, floorY + 1600, 900], widen: 1 }},
        close:    {{ target: [0, 0, cz], pos: [-closeZ * 0.52, 60, closeZ], widen: 0 }},
      }};
  const r = ROOM_POSES[name], target = V3(...r.target), pos = V3(...r.pos);
  const k = r.widen ? Math.max(1, 1.2 / camera.aspect) : 1;
  return {{ target, pos: pos.sub(target).multiplyScalar(k).add(target) }};
}}

function goTo(name, instant) {{
  const to = viewPose(mode, name);
  const fromT = controls.target.clone();
  const fromO = new THREE.Spherical().setFromVector3(camera.position.clone().sub(fromT));
  const toO = new THREE.Spherical().setFromVector3(to.pos.clone().sub(to.target));
  let dt = toO.theta - fromO.theta;
  dt = Math.atan2(Math.sin(dt), Math.cos(dt));
  toO.theta = fromO.theta + dt;
  if (instant || reduceMotion || !(fromO.radius > 0)) {{
    tween = null; controls.target.copy(to.target);
    camera.position.setFromSpherical(toO).add(to.target); camera.lookAt(to.target);
    requestRender(); return;
  }}
  tween = {{ fromT, toT: to.target, fromO, toO, t0: performance.now(), dur: 850 }};
  requestRender();
}}

const viewButtons = [...document.querySelectorAll('[data-view]')];
const pressView = (name) => viewButtons.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.view === name)));
const spinBtn = document.getElementById('spin-toggle');
const stopSpin = () => {{ if (autoSpin) {{ autoSpin = false; spinBtn.setAttribute('aria-pressed', 'false'); }} }};
viewButtons.forEach((b) => b.addEventListener('click', () => {{ stopSpin(); pressView(b.dataset.view); goTo(b.dataset.view); }}));
controls.addEventListener('start', () => {{ tween = null; zoomAnim = null; stopSpin(); pressView(null); requestRender(); }});
controls.addEventListener('change', requestRender);

spinBtn.addEventListener('click', () => {{
  if (reduceMotion) return;
  autoSpin = !autoSpin;
  spinBtn.setAttribute('aria-pressed', String(autoSpin));
  lastNow = performance.now();
  if (autoSpin) requestRender();
}});

// ---- O(1) zoom & pan (zero mesh raycasting!) ----
let engaged = false, touchCount = 0, pinchD = 0, gesturing = false, gScale = 1, toastTimer = 0;
const camDist = () => camera.position.distanceTo(controls.target);
const clampDist = (d) => THREE.MathUtils.clamp(d, controls.minDistance, controls.maxDistance);
function setDist(d) {{
  _v0.copy(camera.position).sub(controls.target).setLength(clampDist(d));
  camera.position.copy(controls.target).add(_v0);
  requestRender();
}}
function clampTarget() {{
  const {{ bw, bh, cz }} = modelState();
  if (mode === 'studio') {{
    const hx = Math.max(70, bw * 0.75), hy = Math.max(70, bh * 0.75);
    _boxMin.set(-hx, -hy, cz - 40); _boxMax.set(hx, hy, cz + 40);
  }} else {{
    _boxMin.set(-1300, floorY + 40, -480); _boxMax.set(1300, floorY + 2200, 500);
  }}
  _v0.copy(controls.target).clamp(_boxMin, _boxMax).sub(controls.target);
  if (_v0.lengthSq() > 0) {{ controls.target.add(_v0); camera.position.add(_v0); }}
}}
function pointUnder(clientX, clientY) {{
  _ndc.set(((clientX - stageRect.left) / stageRect.width) * 2 - 1, -((clientY - stageRect.top) / stageRect.height) * 2 + 1);
  camera.updateMatrixWorld();
  _ray.setFromCamera(_ndc, camera);
  if (mode === 'studio' && _ray.ray.intersectBox(handleWorldBox, _hitPt)) return _hitPt.clone();
  _plane.setFromNormalAndCoplanarPoint(camera.getWorldDirection(_v0), controls.target);
  return _ray.ray.intersectPlane(_plane, _v1.set(0, 0, 0)) ? _v1.clone() : controls.target.clone();
}}
function zoomAbout(P, f) {{
  tween = null; zoomAnim = null; pressView(null);
  const d0 = camDist(), d1 = clampDist(d0 * f);
  if (!(d0 > 0)) return;
  const k = d1 / d0;
  camera.position.sub(P).multiplyScalar(k).add(P);
  controls.target.sub(P).multiplyScalar(k).add(P);
  clampTarget();
  requestRender();
}}
function panBy(dx, dy) {{
  camera.updateMatrixWorld();
  const perPx = 2 * camDist() * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) / stageRect.height;
  _v0.setFromMatrixColumn(camera.matrixWorld, 0).multiplyScalar(-dx * perPx);
  _v1.setFromMatrixColumn(camera.matrixWorld, 1).multiplyScalar(dy * perPx);
  _v0.add(_v1);
  camera.position.add(_v0); controls.target.add(_v0);
  clampTarget();
  requestRender();
}}
let anchor = null, anchorAt = 0, anchorXY = [0, 0];
function anchorFor(x, y) {{
  const now = performance.now();
  if (!anchor || now - anchorAt > 250 || Math.hypot(x - anchorXY[0], y - anchorXY[1]) > 6) anchor = pointUnder(x, y);
  anchorAt = now; anchorXY = [x, y];
  return anchor;
}}
function zoomBy(f) {{
  tween = null; pressView(null);
  const r0 = camDist(), r1 = clampDist(r0 * f);
  if (reduceMotion) {{ setDist(r1); return; }}
  zoomAnim = {{ r0, r1, t0: performance.now(), dur: 240 }};
  requestRender();
}}
document.getElementById('z-in').addEventListener('click', () => zoomBy(0.72));
document.getElementById('z-out').addEventListener('click', () => zoomBy(1 / 0.72));
const toast = document.getElementById('zoom-toast');
function showToast(msg) {{
  if (msg) toast.textContent = msg;
  toast.classList.add('on');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove('on'), 1800);
}}
stage.addEventListener('pointerdown', () => {{
  engaged = true;
  stageRect = renderer.domElement.getBoundingClientRect();
}}, {{ capture: true }});
stage.addEventListener('pointerleave', (e) => {{ if (e.pointerType !== 'touch') engaged = false; }});
controls.touches = {{ ONE: THREE.TOUCH.ROTATE, TWO: null }};
const fingerGap = (t) => Math.hypot(t[0].clientX - t[1].clientX, t[0].clientY - t[1].clientY);
const fingerMid = (t) => [(t[0].clientX + t[1].clientX) / 2, (t[0].clientY + t[1].clientY) / 2];
let pinchMid = null, pinchAnchor = null;
function startPinch(t) {{
  stageRect = renderer.domElement.getBoundingClientRect();
  pinchD = fingerGap(t); pinchMid = fingerMid(t); pinchAnchor = pointUnder(...pinchMid);
  tween = null; zoomAnim = null; stopSpin(); pressView(null);
}}
stage.addEventListener('touchstart', (e) => {{
  touchCount = e.touches.length;
  if (touchCount === 2) startPinch(e.touches);
}}, {{ passive: true, capture: true }});
stage.addEventListener('touchmove', (e) => {{
  if (e.touches.length < 2) return;
  e.preventDefault();
  if (!pinchD) {{ startPinch(e.touches); return; }}
  const d = fingerGap(e.touches), m = fingerMid(e.touches);
  if (d > 0) {{
    zoomAbout(pinchAnchor, pinchD / d);
    panBy(m[0] - pinchMid[0], m[1] - pinchMid[1]);
    pinchAnchor = pointUnder(...m);
    pinchD = d; pinchMid = m;
  }}
}}, {{ passive: false, capture: true }});
const touchEnd = (e) => {{ touchCount = e.touches.length; if (touchCount < 2) pinchD = 0; }};
stage.addEventListener('touchend', touchEnd, {{ capture: true }});
stage.addEventListener('touchcancel', touchEnd, {{ capture: true }});
stage.addEventListener('wheel', (e) => {{
  e.stopPropagation();
  const pinch = e.ctrlKey || e.metaKey;
  if (!pinch && !engaged) {{ showToast('Pinch to zoom, or click the view and then scroll'); return; }}
  e.preventDefault();
  if (gesturing) return;
  stageRect = renderer.domElement.getBoundingClientRect();
  const px = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaMode === 2 ? e.deltaY * 400 : e.deltaY;
  zoomAbout(anchorFor(e.clientX, e.clientY), Math.exp(THREE.MathUtils.clamp(px, -150, 150) * (pinch ? 0.012 : 0.0022)));
}}, {{ capture: true, passive: false }});
stage.addEventListener('gesturestart', (e) => {{ e.preventDefault(); gesturing = true; gScale = 1; stageRect = renderer.domElement.getBoundingClientRect(); }});
stage.addEventListener('gesturechange', (e) => {{
  e.preventDefault();
  if (touchCount) return;
  zoomAbout(anchorFor(e.clientX, e.clientY), gScale / e.scale); gScale = e.scale;
}});
stage.addEventListener('gestureend', (e) => {{ e.preventDefault(); gesturing = false; }});

// ---- finish & cabinet surface ----
const finishButtons = [...document.querySelectorAll('[data-finish]')];
finishButtons.forEach((b) => b.addEventListener('click', () => {{
  const f = FINISH[b.dataset.finish];
  mat.color.setHex(f.color);
  mat.roughness = f.roughness;
  mat.clearcoat = f.clearcoat;
  mat.clearcoatRoughness = f.clearcoatRoughness;
  mat.envMapIntensity = f.envMapIntensity;
  finishButtons.forEach((o) => o.setAttribute('aria-pressed', String(o === b)));
  requestRender();
}}));

const surfaceButtons = [...document.querySelectorAll('[data-surface]')];
function applySurface(key) {{
  activeSurface = key;
  const s = SURFACES[key];
  doorMat.color.setHex(s.color);
  doorMat.map = s.map;
  doorMat.roughness = s.roughness;
  doorMat.needsUpdate = true;
  if (drawerMat) {{
    drawerMat.color.setHex(s.map ? s.color : s.roomColor);
    drawerMat.map = s.map;
    drawerMat.roughness = s.map ? Math.min(0.65, s.roughness) : Math.min(0.62, s.roughness);
    drawerMat.needsUpdate = true;
  }}
  surfaceButtons.forEach((o) => o.setAttribute('aria-pressed', String(o.dataset.surface === key)));
  requestRender();
}}
surfaceButtons.forEach((b) => b.addEventListener('click', () => applySurface(b.dataset.surface)));

const doorBtn = document.getElementById('door-toggle');
doorBtn.addEventListener('click', () => {{
  door.visible = !door.visible;
  studioShadow.visible = door.visible;
  doorBtn.setAttribute('aria-pressed', String(door.visible));
  requestRender();
}});

// ---- scene mode ----
const sceneButtons = [...document.querySelectorAll('[data-scene]')];
function updateSceneControls(instant, resetPose = true) {{
  const {{ bw, bh, cz }} = modelState();
  const isStudio = mode === 'studio';
  if (!isStudio && !roomBuilt) buildRoomScene();
  studio.visible = isStudio; room.visible = !isStudio;
  scene.environment = isStudio ? envStudio : envRoom;
  scene.background.setHex(isStudio ? studioBgColor() : 0xd9d0c3);
  renderer.toneMappingExposure = isStudio ? 1.06 : 0.98;
  renderer.shadowMap.enabled = !isStudio;
  sun.castShadow = !isStudio;
  hemi.intensity = isStudio ? 0.72 : 0.34;
  sun.intensity = isStudio ? 1.50 : 2.55;
  rimLight.visible = isStudio;
  if (!isStudio) {{
    placeSun(V3(-1700, floorY + 2500, 1600), V3(0, floorY + 850, -250), 1600, 100, 7500);
    renderer.shadowMap.needsUpdate = true;
  }}
  camera.near = isStudio ? 1 : 5; camera.far = isStudio ? 3000 : 20000; camera.updateProjectionMatrix();
  Object.assign(controls, isStudio
    ? {{ minDistance: 105, maxDistance: Math.max(650, Math.max(bw, bh) * 5.5), minAzimuthAngle: -Infinity, maxAzimuthAngle: Infinity, maxPolarAngle: Math.PI }}
    : {{ minDistance: 140, maxDistance: 3600, minAzimuthAngle: -1.2, maxAzimuthAngle: 1.2, maxPolarAngle: 1.62 }});
  document.getElementById('views-studio').hidden = !isStudio;
  document.getElementById('views-room').hidden = isStudio;
  doorBtn.hidden = !isStudio;
  spinBtn.hidden = !isStudio;
  if (!isStudio) stopSpin();
  sceneButtons.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.scene === mode)));
  if (resetPose) {{
    const first = isStudio ? 'three' : 'standing';
    pressView(first); goTo(first, instant);
  }}
  requestRender();
}}
function setMode(m, instant) {{
  mode = m;
  updateSceneControls(instant, true);
}}
sceneButtons.forEach((b) => b.addEventListener('click', () => {{ if (b.dataset.scene !== mode) setMode(b.dataset.scene); }}));

// ---- model switching & geometry/shadow sync ----
const modelButtons = [...document.querySelectorAll('[data-model]')];
let loadToken = 0;

function applyAssetsToScene(geom, shTex) {{
  const {{ m, cx, cy, bw, bh, bd }} = modelState();
  studioHandle.geometry = geom;
  studioHandle.position.set(-cx, -cy, 0);
  handleWorldBox.min.set(-bw / 2, -bh / 2, 0);
  handleWorldBox.max.set(bw / 2, bh / 2, bd);

  const [sx0, sy0, sw, sh] = m.shadowRect;
  const scx = sx0 + sw / 2 - cx, scy = sy0 + sh / 2 - cy;
  if (shTex) {{ shadowMat.map = shTex; shadowMat.needsUpdate = true; }}
  studioShadow.position.set(scx, scy, 0.04);
  studioShadow.scale.set(sw, sh, 1);

  if (roomBuilt) {{
    const isVert = m.mountType === 'vertical';
    drawerGroup.visible = !isVert;
    cabinetGroup.visible = isVert;
    roomHandles.forEach((h, i) => {{
      h.geometry = geom;
      h.position.set(-cx, drawerYs[i] - cy, 0);
    }});
    roomShadows.forEach((rs, i) => {{
      rs.position.set(scx, drawerYs[i] + scy, 0.08);
      rs.scale.set(sw, sh, 1);
    }});
    const cabXs = [0, -108];
    cabinetHandles.forEach((h, i) => {{
      h.geometry = geom;
      h.position.set(cabXs[i] - cx, CAB_HANDLE_Y - cy, 0);
    }});
    cabinetShadows.forEach((cs, i) => {{
      cs.position.set(cabXs[i] + scx, CAB_HANDLE_Y + scy, 0.08);
      cs.scale.set(sw, sh, 1);
    }});
    renderer.shadowMap.needsUpdate = true;
  }}
}}

function renderModelMeta(m) {{
  document.title = `OTLIKA · Model ${{m.num}} — ${{m.name}}`;
  document.getElementById('doc-kind').textContent = m.docKind;
  document.getElementById('m-name').textContent = m.name;
  document.getElementById('m-num').textContent = m.num;
  document.getElementById('m-lead').textContent = m.lead;
  document.getElementById('m-spec').innerHTML = m.specs.map(([k, v]) => `<dt>${{k}}</dt><dd>${{v}}</dd>`).join('');
  document.getElementById('d-sub').textContent = m.designSub;
  document.getElementById('d-cols').innerHTML = m.designParas.map((p) => `<p>${{p}}</p>`).join('');

  const isVert = m.mountType === 'vertical';
  document.getElementById('s-room').textContent = isVert ? 'On a cabinet' : 'On a drawer';
  document.getElementById('room-hint').textContent = isVert
    ? 'Choose “On a cabinet” above the 3D view to inspect the handle at real size on tall vertical cabinet doors.'
    : 'Choose “On a drawer” above the 3D view to inspect the handle at real size on a chest of drawers.';

  const figsEl = document.getElementById('dims-figs');
  figsEl.style.setProperty('--fw', m.dimsFw + 'fr');
  figsEl.style.setProperty('--sw', m.dimsSw + 'fr');
  figsEl.style.maxWidth = m.dimsMaxW || '820px';
  figsEl.innerHTML = m.frontSvg + m.sideSvg;

  document.getElementById('f-sub').textContent = m.fixingSub;
  document.getElementById('f-steps').innerHTML = m.fixingSteps.map((s) => `<li><p>${{s}}</p></li>`).join('');
  document.getElementById('foot-note').textContent = `Model ${{m.num}} (${{m.name}}) design presentation. Dimensions in millimetres. Details may change during final engineering.`;
}}

async function selectModel(id, instant = false, pushHash = true) {{
  if (!MODELS[id]) id = '01';
  activeId = id;
  modelButtons.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.model === id)));
  if (pushHash && location.hash !== `#model-${{id}}`) history.replaceState(null, '', `#model-${{id}}`);

  const m = MODELS[id];
  renderModelMeta(m);
  const tok = ++loadToken;
  if (!geomCache.has(id)) {{
    statusEl.textContent = `Loading Model ${{m.num}}…`;
    statusEl.hidden = false;
  }}
  try {{
    const geom = await loadGeometry(id);
    if (tok !== loadToken) return;
    applyAssetsToScene(geom, shadowCache.get(id));
    statusEl.hidden = true;
    if (sized) updateSceneControls(instant, true);
    requestRender();
  }} catch (err) {{
    if (tok !== loadToken) return;
    fail('The 3D view could not load. The drawings below show the handle in full.');
    console.error(err);
  }}
}}

modelButtons.forEach((b) => {{
  b.addEventListener('pointerenter', () => {{ loadGeometry(b.dataset.model).catch(() => {{}}); }});
  b.addEventListener('click', () => {{ if (b.dataset.model !== activeId) selectModel(b.dataset.model, false, true); }});
}});
window.addEventListener('hashchange', () => {{
  const m = location.hash.match(/^#model-(0[1-5])$/);
  if (m && m[1] !== activeId) selectModel(m[1], false, false);
}});
window.addEventListener('keydown', (e) => {{
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
  const ids = Object.keys(MODELS);
  if (/^[1-5]$/.test(e.key)) selectModel('0' + e.key, false, true);
  else if (e.key === 'ArrowRight') selectModel(ids[(ids.indexOf(activeId) + 1) % ids.length], false, true);
  else if (e.key === 'ArrowLeft') selectModel(ids[(ids.indexOf(activeId) + ids.length - 1) % ids.length], false, true);
}});

// ---- masthead actions (theme toggle + copy link) ----
document.getElementById('theme-toggle').addEventListener('click', () => {{
  const root = document.documentElement;
  const cur = isDarkMode() ? 'dark' : 'light';
  const next = cur === 'dark' ? 'light' : 'dark';
  root.setAttribute('data-theme', next);
  try {{ localStorage.setItem('otlika-theme', next); }} catch (_) {{}}
  if (mode === 'studio') {{ scene.background.setHex(studioBgColor()); requestRender(); }}
}});
document.getElementById('copy-link').addEventListener('click', async () => {{
  const url = `${{location.origin}}${{location.pathname}}#model-${{activeId}}`;
  try {{ await navigator.clipboard.writeText(url); showToast(`Copied Model ${{activeId}} link`); }}
  catch (_) {{ showToast(url); }}
}});

const initMatch = location.hash.match(/^#model-(0[1-5])$/);
await selectModel(initMatch ? initMatch[1] : '01', true, false);

const idlePrefetch = () => {{
  Object.keys(MODELS).forEach((id) => {{ if (id !== activeId) loadGeometry(id).catch(() => {{}}); }});
}};
if ('requestIdleCallback' in window) requestIdleCallback(idlePrefetch, {{ timeout: 2500 }});
else setTimeout(idlePrefetch, 1200);

new ResizeObserver(() => {{
  const w = stage.clientWidth, h = stage.clientHeight;
  if (!w || !h) return;
  renderer.setSize(w, h, false);
  stageRect = renderer.domElement.getBoundingClientRect();
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  if (!sized) {{ sized = true; updateSceneControls(true, true); }}
  requestRender();
}}).observe(stage);

const ease = (k) => (k < 0.5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2);
function tick(now) {{
  rafId = 0;
  if (!sized) return;
  inTick = true;
  let active = false;
  const dt = lastNow ? Math.min(0.05, (now - lastNow) / 1000) : 0;
  lastNow = now;

  if (tween) {{
    const k = Math.min(1, (now - tween.t0) / tween.dur), e = ease(k), a = tween.fromO, b = tween.toO;
    controls.target.lerpVectors(tween.fromT, tween.toT, e);
    _sph.set(a.radius * Math.pow(b.radius / a.radius, e), a.phi + (b.phi - a.phi) * e, a.theta + (b.theta - a.theta) * e);
    camera.position.setFromSpherical(_sph).add(controls.target);
    camera.lookAt(controls.target);
    if (k < 1) active = true; else tween = null;
  }} else {{
    if (zoomAnim) {{
      const k = Math.min(1, (now - zoomAnim.t0) / zoomAnim.dur), e = ease(k);
      setDist(zoomAnim.r0 * Math.pow(zoomAnim.r1 / zoomAnim.r0, e));
      if (k < 1) active = true; else zoomAnim = null;
    }}
    if (autoSpin && mode === 'studio') {{
      _v0.copy(camera.position).sub(controls.target);
      _sph.setFromVector3(_v0);
      _sph.theta += 0.22 * dt;
      camera.position.setFromSpherical(_sph).add(controls.target);
      camera.lookAt(controls.target);
      active = true;
    }}
    if (controls.update()) {{ clampTarget(); active = true; }}
  }}
  renderer.render(scene, camera);
  inTick = false;
  if (!shown) {{ shown = true; if (geomCache.has(activeId)) statusEl.hidden = true; }}
  if (active) rafId = requestAnimationFrame(tick);
}}
</script>
</body>
</html>
"""


def cached_assets(num, stl_path, target_faces=28000):
    gz_path = os.path.join(SITE_DIR, f"meshes/model{num}.bin.gz")
    meta_path = os.path.join(SITE_DIR, f"meshes/model{num}.meta.json")
    sh_path = os.path.join(SITE_DIR, f"shadows/model{num}.webp")
    rebuild = "--rebuild-meshes" in sys.argv
    if not rebuild and os.path.exists(gz_path) and os.path.exists(meta_path) and os.path.exists(sh_path):
        meta = json.load(open(meta_path))
        if "shadowRect" in meta:
            return meta, os.path.getsize(gz_path)
    meta, raw = process_stl_to_bin(stl_path, target_faces=target_faces)
    meta["shadowRect"] = bake_shadow_webp(stl_path, f"shadows/model{num}.webp", meta["bmin"], meta["bmax"])
    gz = gzip.compress(raw, compresslevel=9)
    open(gz_path, "wb").write(gz)
    json.dump(meta, open(meta_path, "w"))
    return meta, len(gz)


def main():
    for d in ("meshes", "shadows", "drawings", "thumbs"):
        os.makedirs(os.path.join(SITE_DIR, d), exist_ok=True)
    for fn in os.listdir(os.path.join(SITE_DIR, "meshes")):
        if fn.endswith(".bin"):
            os.remove(os.path.join(SITE_DIR, "meshes", fn))

    # 1. Model 01
    m1_fw, m1_sw, m1_front, m1_side = extract_model01_figs()
    m1_meta, m1_sz = cached_assets("01", M01_STL)
    render_thumb_webp(M01_STL, "thumbs/model01.webp", rx_deg=16, ry_deg=-26)
    print(f"model01: bin.gz {m1_sz/1e3:.1f} KB, shadowRect={m1_meta['shadowRect']}")

    # 2. Model 02 (The Knot)
    sys.path.insert(0, "/Users/dito/Documents/Projects/Hardware-3D/Otlika-Handle-Model02")
    import otlika_handle_model02 as m02_mod
    g2 = m02_mod.build_centerline(m02_mod.P)
    m2_meta, m2_sz = cached_assets("02", M02_STL)
    render_thumb_webp(M02_STL, "thumbs/model02.webp", rx_deg=18, ry_deg=-26)
    m2_fw, m2_sw, m2_front, m2_side = build_knob_figs("02", M02_STL, m2_meta, float(g2["pin_pt"][0]), float(g2["pin_pt"][1]), 7.0)
    print(f"model02: bin.gz {m2_sz/1e3:.1f} KB, shadowRect={m2_meta['shadowRect']}")

    # 3. Model 03 (The Chain - vertical cabinet handle)
    m3_meta, m3_sz = cached_assets("03", M03_STL)
    render_thumb_webp(M03_STL, "thumbs/model03.webp", rx_deg=10, ry_deg=-34)
    m3_fw, m3_sw, m3_front, m3_side = build_vertical_pull_figs(
        "03", M03_STL, m3_meta, 192.0, 10.3, "10.3 mm behind rear links; 20.5 mm behind flat links."
    )
    print(f"model03: bin.gz {m3_sz/1e3:.1f} KB, shadowRect={m3_meta['shadowRect']}")

    # 4. Model 04 (The Möbius)
    sys.path.insert(0, "/Users/dito/Documents/Projects/Hardware-3D/Otlika-Handle-Model04")
    import otlika_handle_model04 as m04_mod
    p_stem4, _, _ = m04_mod.ring_frame(0.0, m04_mod.P)
    p_pin4, _, _ = m04_mod.ring_frame(0.38 * np.pi, m04_mod.P)
    pin4_x, pin4_y = float(p_pin4[0] - p_stem4[0]), float(p_pin4[1] - p_stem4[1])
    m4_meta, m4_sz = cached_assets("04", M04_STL)
    render_thumb_webp(M04_STL, "thumbs/model04.webp", rx_deg=18, ry_deg=-28)
    m4_fw, m4_sw, m4_front, m4_side = build_knob_figs("04", M04_STL, m4_meta, pin4_x, pin4_y, 9.2)
    print(f"model04: bin.gz {m4_sz/1e3:.1f} KB, shadowRect={m4_meta['shadowRect']}")

    # 5. Model 05 (The Crest)
    m5_meta, m5_sz = cached_assets("05", M05_STL)
    render_thumb_webp(M05_STL, "thumbs/model05.webp", rx_deg=22, ry_deg=-24)
    m5_fw, m5_sw, m5_front, m5_side = build_pull_figs(
        "05", M05_STL, m5_meta, 96.0, 21.5, "21.5 mm finger clearance under the crest."
    )
    print(f"model05: bin.gz {m5_sz/1e3:.1f} KB, shadowRect={m5_meta['shadowRect']}")

    def dims(meta):
        b0, b1 = meta["bmin"], meta["bmax"]
        return b1[0] - b0[0], b1[1] - b0[1], b1[2] - b0[2], -b0[0], b1[1]

    w2, h2, d2, l2, t2 = dims(m2_meta)
    w3, h3, d3, _, _ = dims(m3_meta)
    w4, h4, d4, l4, t4 = dims(m4_meta)
    w5, h5, d5, _, _ = dims(m5_meta)

    models_data = {
        "01": {
            "num": "01",
            "name": "Intertwined Links",
            "role": "Cabinet handle",
            "docKind": "Sculptural cabinet handle",
            "thumbUrl": "thumbs/model01.webp",
            "shadowUrl": "shadows/model01.webp",
            "shadowRect": m1_meta["shadowRect"],
            "meshUrl": "meshes/model01.bin.gz",
            "meta": {k: v for k, v in m1_meta.items() if k != "shadowRect"},
            "lead": "Two solid chain links, hooked through each other and joined into a single piece. Mirror-polished all over and fixed with one screw you never see.",
            "specs": [
                ["Overall size", "57.0 × 72.7 × 31.8 mm"],
                ["Links", "2 identical, 60.2 × 36.2 mm"],
                ["Wire", "Ø 10.6 mm, solid round"],
                ["Material", "Solid cast brass"],
                ["Weight", "approx. 200 g"],
                ["Finger space", "7.0 mm behind the links"],
                ["Fixing", "1 concealed M4 screw"],
            ],
            "designSub": "Two links, one piece",
            "designParas": [
                "Each link is flat, like a link from a real chain, and both are exactly the same size. They pass through each other at an angle: the upper link runs in front of the lower one on the left and behind it on the right.",
                "The links only meet at two small points, so they read as two separate links while forming one rigid handle. The four openings between them stay clear, and light passes through the middle of the handle.",
            ],
            "dimsFw": f"{m1_fw:.2f}",
            "dimsSw": f"{m1_sw:.2f}",
            "frontSvg": m1_front,
            "sideSvg": m1_side,
            "fixingSub": "One screw from inside the door",
            "fixingSteps": [
                'Mark the screw point on the door. It is not in the middle of the handle: it sits <span class="num">17.0 mm</span> from the left edge and <span class="num">42.8 mm</span> from the top, as shown in the front drawing.',
                'Drill a <span class="num">Ø 4.5 mm</span> hole through the door at that point.',
                'Fix the handle from the inside with an M4 machine screw. The thread in the handle is <span class="num">10 mm</span> deep, so choose a screw that is the door thickness plus <span class="num">8 mm</span>.',
            ],
        },
        "02": {
            "num": "02",
            "name": "The Knot",
            "role": "Trefoil knob",
            "docKind": "Sculptural cabinet knob",
            "thumbUrl": "thumbs/model02.webp",
            "shadowUrl": "shadows/model02.webp",
            "shadowRect": m2_meta["shadowRect"],
            "meshUrl": "meshes/model02.bin.gz",
            "meta": {k: v for k, v in m2_meta.items() if k != "shadowRect"},
            "lead": "A single continuous trefoil knot cast from the exact same solid round wire as Model 01. Three intertwined passes frame an open centre, held flush with one concealed screw and an anti-rotation pin.",
            "specs": [
                ["Overall size", f"{w2:.1f} × {h2:.1f} × {d2:.1f} mm"],
                ["Form", "Continuous 3-lobe trefoil"],
                ["Wire", "Ø 10.6 mm, solid round"],
                ["Material", "Solid cast brass"],
                ["Weight", "approx. 190 g"],
                ["Finger space", "7.0 mm behind the knot"],
                ["Fixing", "1 M4 screw + Ø 3 mm pin"],
            ],
            "designSub": "One continuous line, three crossings",
            "designParas": [
                "Built from the same Ø 10.6 mm round brass section as Model 01 so both handles can live side by side in the same room. A single unbroken loop weaves over and under itself three times before closing seamlessly.",
                "The three crossings kiss gently and fuse into one rigid casting, keeping the central triangle and outer lobe windows open so the cabinet finish and ambient light show straight through.",
            ],
            "dimsFw": f"{m2_fw:.2f}",
            "dimsSw": f"{m2_sw:.2f}",
            "frontSvg": m2_front,
            "sideSvg": m2_side,
            "fixingSub": "Concealed M4 screw and locator pin",
            "fixingSteps": [
                f'Mark the main M4 screw axis (<span class="num">{l2:.1f} mm</span> from left, <span class="num">{t2:.1f} mm</span> from top) and the locator pin (<span class="num">{float(g2["pin_pt"][0]):.1f} mm</span> right, <span class="num">{float(g2["pin_pt"][1]):.1f} mm</span> up).',
                'Drill a <span class="num">Ø 4.5 mm</span> through-hole for the M4 screw and a shallow <span class="num">Ø 3.2 mm</span> blind pocket (<span class="num">4 mm</span> deep) on the front face for the dowel pin.',
                'Seat the stainless dowel pin into the handle, press flush against the door, and tighten from inside with an M4 screw (door thickness plus <span class="num">8 mm</span>).',
            ],
        },
        "03": {
            "num": "03",
            "name": "The Chain",
            "role": "192 mm vertical pull",
            "docKind": "Vertical cabinet door handle",
            "mountType": "vertical",
            "dimsMaxW": "460px",
            "thumbUrl": "thumbs/model03.webp",
            "shadowUrl": "shadows/model03.webp",
            "shadowRect": m3_meta["shadowRect"],
            "meshUrl": "meshes/model03.bin.gz",
            "meta": {k: v for k, v in m3_meta.items() if k != "shadowRect"},
            "lead": "Seven interlocking solid-brass chain links cast as one rigid vertical pull, framed by top and bottom circular bezel rosettes on standard 192 mm vertical centres.",
            "specs": [
                ["Overall size", f"{w3:.1f} × {h3:.1f} × {d3:.1f} mm"],
                ["Links", "7 interlocked (3 flat, 4 edge-on)"],
                ["Wire", "Ø 9.0 mm, solid round"],
                ["Material", "Solid cast brass"],
                ["Weight", "approx. 391 g"],
                ["Finger space", "10.3 mm rear / 20.5 mm flat"],
                ["Fixing", "2 concealed M4 (192 mm vertical)"],
            ],
            "designSub": "Seven links, one rigid pull",
            "designParas": [
                "Alternating flat and edge-on stadium links fuse invisibly at each crown by just under a millimetre, so the silhouette reads like a taut hanging chain while pulling a tall wardrobe or pantry door with zero flex.",
                "Compact terminal edge-on loops seat straight into filleted Ø 22.0 mm architectural rosettes, with Ø 8.8 mm standoffs hidden completely behind the rear bars on standard 192 mm vertical centres.",
            ],
            "dimsFw": f"{m3_fw:.2f}",
            "dimsSw": f"{m3_sw:.2f}",
            "frontSvg": m3_front,
            "sideSvg": m3_side,
            "fixingSub": "Standard 192 mm vertical twin screws",
            "fixingSteps": [
                'Mark two vertical centres <span class="num">192.0 mm</span> apart (<span class="num">11.7 mm</span> in from the top and bottom link crowns along the vertical centreline).',
                'Drill two <span class="num">Ø 4.5 mm</span> through-holes cleanly through the cabinet door.',
                'Fix from inside the door with two M4 machine screws. Each rosette holds <span class="num">10 mm</span> of thread (choose door thickness plus <span class="num">8 mm</span>).',
            ],
        },
        "04": {
            "num": "04",
            "name": "The Möbius",
            "role": "Möbius knob",
            "docKind": "Sculptural cabinet knob",
            "thumbUrl": "thumbs/model04.webp",
            "shadowUrl": "shadows/model04.webp",
            "shadowRect": m4_meta["shadowRect"],
            "meshUrl": "meshes/model04.bin.gz",
            "meta": {k: v for k, v in m4_meta.items() if k != "shadowRect"},
            "lead": "A true single-sided Möbius loop in solid brass: one pillowed ribbon that turns 180 degrees as it circles an open window, leaning gently forward at the crown to meet your fingers.",
            "specs": [
                ["Overall size", f"{w4:.1f} × {h4:.1f} × {d4:.1f} mm"],
                ["Topology", "Single-sided 180° Möbius band"],
                ["Section", "16.4 × 8.0 mm, pillowed"],
                ["Material", "Solid cast brass"],
                ["Weight", "approx. 138 g"],
                ["Finger space", "9.2 mm behind crown"],
                ["Fixing", "1 M4 screw + Ø 3 mm pin"],
            ],
            "designSub": "One surface, infinite reflection",
            "designParas": [
                "At the lower mount, the wide 16.4 mm face lies flat parallel to the cabinet door, concealing the M4 stem cleanly. As the band sweeps upward, it rotates continuously through a full half-twist.",
                "By the upper crown, the band stands blade-on and arches forward to create an effortless fingertip catch while drawing a single unbroken specular ribbon around the entire loop.",
            ],
            "dimsFw": f"{m4_fw:.2f}",
            "dimsSw": f"{m4_sw:.2f}",
            "frontSvg": m4_front,
            "sideSvg": m4_side,
            "fixingSub": "Concealed M4 screw and locator pin",
            "fixingSteps": [
                f'Mark the main M4 screw axis (<span class="num">{l4:.1f} mm</span> from left, <span class="num">{t4:.1f} mm</span> from top) and the anti-rotation pin (<span class="num">{pin4_x:.1f} mm</span> right, <span class="num">{pin4_y:.1f} mm</span> up).',
                'Drill a <span class="num">Ø 4.5 mm</span> through-hole for the M4 screw and a <span class="num">Ø 3.2 mm</span> blind pocket (<span class="num">4 mm</span> deep) for the locator pin.',
                'Insert the dowel pin, seat the handle flush against the door, and fasten from inside with an M4 screw (door thickness plus <span class="num">8 mm</span>).',
            ],
        },
        "05": {
            "num": "05",
            "name": "The Crest",
            "role": "96 mm wave pull",
            "docKind": "Sculptural wave drawer pull",
            "thumbUrl": "thumbs/model05.webp",
            "shadowUrl": "shadows/model05.webp",
            "shadowRect": m5_meta["shadowRect"],
            "meshUrl": "meshes/model05.bin.gz",
            "meta": {k: v for k, v in m5_meta.items() if k != "shadowRect"},
            "lead": "An asymmetric organic wave that swells from tapered droplet tips into a sculptural 20 mm grip crest, banking gently as it arcs forward—while keeping both concealed mounts dead level on 96 mm centres.",
            "specs": [
                ["Overall size", f"{w5:.1f} × {h5:.1f} × {d5:.1f} mm"],
                ["Section", "Tapered ellipse, up to 20.4 × 11.6 mm"],
                ["Profile", "Asymmetric crest, level 96 mm mount"],
                ["Material", "Solid cast brass"],
                ["Weight", "approx. 168 g"],
                ["Finger space", "21.5 mm under the crest"],
                ["Fixing", "2 concealed M4 (96 mm pitch)"],
            ],
            "designSub": "Freeform sculpture, level installation",
            "designParas": [
                "Leveraging full 5-axis CNC and investment-mold freedom, the cross-section swells organically toward the asymmetric upper crest before tapering and rolling smoothly into cantilevered tips.",
                "Even though the silhouette sweeps dynamically across the drawer front, both rear standoffs sit along the exact horizontal Y = 0 datum at 96.0 mm centres for simple level drilling.",
            ],
            "dimsFw": f"{m5_fw:.2f}",
            "dimsSw": f"{m5_sw:.2f}",
            "frontSvg": m5_front,
            "sideSvg": m5_side,
            "fixingSub": "Standard 96 mm level twin screws",
            "fixingSteps": [
                'Mark two level horizontal centres <span class="num">96.0 mm</span> apart on the <span class="num">Y = 0</span> mounting datum (<span class="num">23.7 mm</span> from left end, <span class="num">25.6 mm</span> from right end).',
                'Drill two <span class="num">Ø 4.5 mm</span> through-holes at those marks.',
                'Secure from inside the drawer with two M4 machine screws sized to door thickness plus <span class="num">8 mm</span>.',
            ],
        },
    }

    html = build_html(models_data)
    out_html = os.path.join(SITE_DIR, "index.html")
    open(out_html, "w", encoding="utf-8").write(html)
    print(f"wrote {out_html} ({len(html) / 1e3:.1f} KB)")

    nojekyll = os.path.join(SITE_DIR, ".nojekyll")
    if not os.path.exists(nojekyll):
        open(nojekyll, "w").close()


if __name__ == "__main__":
    main()
