"""
Build script for the OTLIKA multi-model presentation website (Models 01, 02, 03).

Generates:
  meshes/model01.bin   (extracted verbatim from model01_handle_presentation.html)
  meshes/model02.bin   (quantised mesh + CAD/smooth normals + baked crevice AO)
  meshes/model03.bin   (quantised mesh + CAD/smooth normals + baked crevice AO)
  index.html           (multi-model editorial 3D presentation)
"""
import base64
import io
import json
import os
import re

import fast_simplification
import numpy as np
import trimesh
from PIL import Image, ImageDraw
from trimesh.ray.ray_triangle import RayMeshIntersector

SITE_DIR = "/Users/dito/Documents/Projects/Hardware-3D/Otlika-Website"
M01_HTML = "/Users/dito/Documents/Projects/Hardware-3D/Otlika-Handle-Model01/model01_handle_presentation.html"
M02_STL = "/Users/dito/Documents/Projects/Hardware-3D/Otlika-Handle-Model02/otlika_handle_model02.stl"
M03_STL = "/Users/dito/Documents/Projects/Hardware-3D/Otlika-Handle-Model03/otlika_handle_model03.stl"


def extract_model01():
    """Extract Model 01 binary mesh and dimension SVGs verbatim from the original HTML."""
    html = open(M01_HTML, encoding="utf-8").read()
    meta_str = re.search(r'<script[^>]*id="mesh-meta"[^>]*>(.*?)</script>', html, re.S).group(1)
    meta = json.loads(meta_str)
    b64 = re.search(r'<script[^>]*id="mesh-data"[^>]*>(.*?)</script>', html, re.S).group(1).strip()
    raw = base64.b64decode(b64)
    exp = meta["nv"] * 12 + meta["ni"] * (4 if meta["idx32"] else 2) + meta["nv"] * 3
    assert len(raw) == exp, f"Model 01 byte mismatch: {len(raw)} != {exp}"

    figs_block = re.search(r'<div class="figs" style="--fw: ([\d.]+)fr; --sw: ([\d.]+)fr;">(.*?)</div>\s*</section>', html, re.S)
    fw, sw = float(figs_block.group(1)), float(figs_block.group(2))
    figs = re.findall(r"<figure>.*?</figure>", figs_block.group(3), re.S)
    assert len(figs) == 2
    fig_front = figs[0].replace('id="ar"', 'id="ar-f"').replace('url(#ar)', 'url(#ar-f)')
    fig_side = figs[1].replace('id="ar"', 'id="ar-s"').replace('url(#ar)', 'url(#ar-s)')
    return meta, raw, fw, sw, fig_front, fig_side


def fibonacci_hemisphere(n_rays):
    """Uniform hemisphere sample vectors around +Z."""
    i = np.arange(n_rays, dtype=float)
    z = (i + 0.5) / n_rays
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    phi = np.pi * (3.0 - np.sqrt(5.0)) * i
    return np.column_stack([r * np.cos(phi), r * np.sin(phi), z])


def bake_ao(V, N, proxy_mesh, n_rays=24, max_dist=28.0):
    """Fast vectorized crevice AO via ray casting against a simplified proxy mesh."""
    rmi = RayMeshIntersector(proxy_mesh)
    hemi = fibonacci_hemisphere(n_rays)
    nv = len(V)
    hits_count = np.zeros(nv, dtype=np.float32)

    # Orthonormal basis per vertex normal
    up = np.where(np.abs(N[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))
    tx = np.cross(up, N)
    tx /= np.linalg.norm(tx, axis=1, keepdims=True) + 1e-12
    ty = np.cross(N, tx)

    origins_base = V + N * 0.06
    batch = 8000
    for start in range(0, nv, batch):
        end = min(nv, start + batch)
        m = end - start
        # (m, n_rays, 3)
        dirs = (
            hemi[None, :, 0:1] * tx[start:end, None, :]
            + hemi[None, :, 1:2] * ty[start:end, None, :]
            + hemi[None, :, 2:3] * N[start:end, None, :]
        ).reshape(-1, 3)
        origs = np.repeat(origins_base[start:end], n_rays, axis=0)
        locs, idx_ray, _ = rmi.intersects_location(origs, dirs, multiple_hits=False)
        if len(idx_ray):
            d = np.linalg.norm(locs - origs[idx_ray], axis=1)
            occluded = d < max_dist
            hit_verts = idx_ray[occluded] // n_rays
            np.add.at(hits_count, start + hit_verts, 1.0)

    vis = 1.0 - (hits_count / float(n_rays))
    # Map visibility to rich metallic crevice range [0.58, 1.0]
    ao_val = np.clip(0.58 + 0.42 * (vis ** 0.85), 0.58, 1.0)
    ao8 = np.round(np.repeat(ao_val[:, None], 3, axis=1) * 255.0).astype(np.uint8)
    return ao8


def process_stl_to_bin(stl_path, target_faces=62000):
    """Simplify STL, smooth-shade, bake AO, quantize to P16+N16+IDX+AO8 binary blob."""
    fine = trimesh.load(stl_path)
    reduction = max(0.0, 1.0 - target_faces / len(fine.faces))
    v, f = fast_simplification.simplify(fine.vertices, fine.faces, reduction)
    m = trimesh.Trimesh(v, f)
    s = trimesh.graph.smooth_shade(m, angle=np.radians(32))
    V, F, N = s.vertices, s.faces, s.vertex_normals

    # Proxy mesh for fast AO ray-casting
    pv, pf = fast_simplification.simplify(fine.vertices, fine.faces, 1.0 - min(4500, len(fine.faces)) / len(fine.faces))
    proxy = trimesh.Trimesh(pv, pf)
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


def render_ortho_png(stl_path, R, px_per_mm=10.0, light=(-0.4, 0.6, 1.0)):
    """Render an orthographic shaded PNG of an STL under rotation matrix R."""
    fine = trimesh.load(stl_path)
    red = max(0.0, 1.0 - min(110000, len(fine.faces)) / len(fine.faces))
    v, f = fast_simplification.simplify(fine.vertices, fine.faces, red)
    dm = trimesh.Trimesh(v, f)
    Vv = dm.vertices @ R.T
    tri = Vv[dm.faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    lo, hi = Vv.min(0), Vv.max(0)
    W = int(np.ceil((hi[0] - lo[0]) * px_per_mm))
    H = int(np.ceil((hi[1] - lo[1]) * px_per_mm))
    im = Image.new("L", (W, H), 0)
    dr = ImageDraw.Draw(im)
    al = Image.new("L", (W, H), 0)
    da = ImageDraw.Draw(al)
    L = np.array(light, float)
    L /= np.linalg.norm(L)
    sh = np.clip(0.50 + 0.42 * np.clip(n @ L, 0, 1) + 0.30 * np.clip(2.0 * n[:, 2] * (n @ L) - L[2], 0, 1) ** 24, 0, 1)
    for i in np.argsort(tri[:, :, 2].mean(1)):
        if n[i, 2] <= 0:
            continue
        pts = [((x - lo[0]) * px_per_mm, (hi[1] - y) * px_per_mm) for x, y, _ in tri[i]]
        dr.polygon(pts, fill=int(sh[i] * 205) + 40)
        da.polygon(pts, fill=255)
    g = np.array(im)
    rgba = np.dstack([g, g, (g * 1.02).clip(0, 255).astype(np.uint8), np.array(al)])
    buf = io.BytesIO()
    Image.fromarray(rgba).save(buf, "PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return b64, (float(lo[0]), float(lo[0] + W / px_per_mm), float(hi[1] - H / px_per_mm), float(hi[1]))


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


def build_model02_figs(meta):
    """Build Front and Side SVG dimension figures for Model 02 (The Knot)."""
    import sys
    sys.path.insert(0, "/Users/dito/Documents/Projects/Hardware-3D/Otlika-Handle-Model02")
    import otlika_handle_model02 as m02
    g = m02.build_centerline(m02.P)
    pin_x, pin_y = float(g["pin_pt"][0]), float(g["pin_pt"][1])

    R_front = np.eye(3)
    R_side = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)
    b64_f, (fx0, fx1, fy0, fy1) = render_ortho_png(M02_STL, R_front, px_per_mm=10.0)
    b64_s, (sx0, sx1, sy0, sy1) = render_ortho_png(M02_STL, R_side, px_per_mm=10.0)

    bmin, bmax = meta["bmin"], meta["bmax"]
    x0, x1 = bmin[0], bmax[0]
    y_top, y_bot = -bmax[1], -bmin[1]   # SVG Y = -CAD Y
    w = x1 - x0
    h = y_bot - y_top
    z1 = bmax[2]

    # Front SVG
    fvx0 = x0 - 15.0
    fvx1 = x1 + 16.0
    fvy0 = y_top - 13.0
    fvy1 = y_bot + 16.0
    fw = fvx1 - fvx0
    fh = fvy1 - fvy0
    pin_sy = -pin_y

    front_svg = f"""<figure><svg class="dimfig" viewBox="{fvx0:.2f} {fvy0:.2f} {fw:.2f} {fh:.2f}" role="img" aria-label="Front view: {w:.1f} mm wide, {h:.1f} mm tall; main M4 screw {-x0:.1f} mm from left and {-y_top:.1f} mm from top, anti-rotation pin {pin_x:.1f} mm right and {pin_y:.1f} mm up.">
<defs><marker id="ar-f" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse" markerUnits="userSpaceOnUse"><path d="M0,1.6 L10,5 L0,8.4 z" class="arrowhead"/></marker></defs>
<image href="data:image/png;base64,{b64_f}" x="{fx0:.3f}" y="{-fy1:.3f}" width="{fx1 - fx0:.3f}" height="{fy1 - fy0:.3f}"/>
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

    # Side SVG (door on left, matching Model 01)
    svx0 = -14.0
    svx1 = z1 + 10.0
    sw = svx1 - svx0
    side_svg = f"""<figure><svg class="dimfig" viewBox="{svx0:.2f} {fvy0:.2f} {sw:.2f} {fh:.2f}" role="img" aria-label="Side view: projects {z1:.1f} mm from the door, 7.0 mm finger clearance.">
<defs><marker id="ar-s" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse" markerUnits="userSpaceOnUse"><path d="M0,1.6 L10,5 L0,8.4 z" class="arrowhead"/></marker></defs>
<rect class="door" x="-9.00" y="{y_top - 6.0:.2f}" width="9" height="{h + 12.0:.2f}"/>
<text class="note" x="-4.50" y="{y_bot + 4.2:.2f}" text-anchor="middle">door</text>
<image href="data:image/png;base64,{b64_s}" x="0.000" y="{-sy1:.3f}" width="{sx1 - sx0:.3f}" height="{sy1 - sy0:.3f}"/>
{dim_h(0.0, z1, y_top, y_top - 7.0, f"{z1:.1f}", marker="ar-s")}
{dim_h(0.0, 7.0, y_bot, y_bot + 8.0, "7.0", marker="ar-s", text_side="below")}
</svg><figcaption>Side, door on the left.</figcaption></figure>"""

    return fw, sw, front_svg, side_svg, pin_x, pin_y


def build_model03_figs(meta):
    """Build Front and Side SVG dimension figures for Model 03 (The Ribbon Twist)."""
    R_front = np.eye(3)
    R_side = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)
    b64_f, (fx0, fx1, fy0, fy1) = render_ortho_png(M03_STL, R_front, px_per_mm=7.5)
    b64_s, (sx0, sx1, sy0, sy1) = render_ortho_png(M03_STL, R_side, px_per_mm=10.0)

    bmin, bmax = meta["bmin"], meta["bmax"]
    x0, x1 = bmin[0], bmax[0]
    y_top, y_bot = -bmax[1], -bmin[1]
    w = x1 - x0
    h = y_bot - y_top
    z1 = bmax[2]

    # Front SVG (wide 156 mm pull — give comfortable top/bottom room for 156.0 and 128.0 pitch)
    fvx0 = x0 - 16.0
    fvx1 = x1 + 10.0
    fvy0 = y_top - 16.0
    fvy1 = y_bot + 16.0
    fw = fvx1 - fvx0
    fh = fvy1 - fvy0

    front_svg = f"""<figure><svg class="dimfig" viewBox="{fvx0:.2f} {fvy0:.2f} {fw:.2f} {fh:.2f}" role="img" aria-label="Front view: {w:.1f} mm wide, {h:.1f} mm tall; twin M4 screws on standard 128.0 mm centres.">
<defs><marker id="ar-f" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse" markerUnits="userSpaceOnUse"><path d="M0,1.6 L10,5 L0,8.4 z" class="arrowhead"/></marker></defs>
<image href="data:image/png;base64,{b64_f}" x="{fx0:.3f}" y="{-fy1:.3f}" width="{fx1 - fx0:.3f}" height="{fy1 - fy0:.3f}"/>
{dim_h(x0, x1, y_top, y_top - 8.5, f"{w:.1f}")}
{dim_h(-64.0, 64.0, y_bot, y_bot + 8.5, "128.0", text_side="below")}
{dim_v(y_top, y_bot, x0, x0 - 7.5, f"{h:.1f}")}
<line class="axis" x1="-70" y1="0" x2="-58" y2="0"/><line class="axis" x1="-64" y1="-6" x2="-64" y2="6"/>
<circle class="axis-c" cx="-64" cy="0" r="2.0"/>
<line class="axis" x1="58" y1="0" x2="70" y2="0"/><line class="axis" x1="64" y1="-6" x2="64" y2="6"/>
<circle class="axis-c" cx="64" cy="0" r="2.0"/>
<text class="tag" x="-64" y="-3.2" text-anchor="middle">M4</text>
<text class="tag" x="64" y="-3.2" text-anchor="middle">M4</text>
</svg><figcaption>Front. Twin concealed M4 screws on standard 128.0 mm centres.</figcaption></figure>"""

    # Side SVG: match vertical viewBox height so both drawings scale identically!
    svx0 = -14.0
    svx1 = z1 + 10.0
    sw = svx1 - svx0
    side_svg = f"""<figure><svg class="dimfig" viewBox="{svx0:.2f} {fvy0:.2f} {sw:.2f} {fh:.2f}" role="img" aria-label="Side view: projects {z1:.1f} mm from the door, 19.5 mm finger clearance at the centre grip.">
<defs><marker id="ar-s" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse" markerUnits="userSpaceOnUse"><path d="M0,1.6 L10,5 L0,8.4 z" class="arrowhead"/></marker></defs>
<rect class="door" x="-9.00" y="{y_top - 6.0:.2f}" width="9" height="{h + 12.0:.2f}"/>
<text class="note" x="-4.50" y="{y_bot + 4.2:.2f}" text-anchor="middle">door</text>
<image href="data:image/png;base64,{b64_s}" x="0.000" y="{-sy1:.3f}" width="{sx1 - sx0:.3f}" height="{sy1 - sy0:.3f}"/>
{dim_h(0.0, z1, y_top, y_top - 8.5, f"{z1:.1f}", marker="ar-s")}
{dim_h(0.0, 19.5, y_bot, y_bot + 8.5, "19.5", marker="ar-s", text_side="below")}
</svg><figcaption>Side, door on the left. 19.5 mm finger clearance behind the centre grip.</figcaption></figure>"""

    return fw, sw, front_svg, side_svg


def build_html(models_data):
    models_json = json.dumps(models_data, separators=(",", ":"))
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>OTLIKA · Sculptural Furniture Handles</title>
<meta name="description" content="OTLIKA sculptural cabinet and drawer handles in solid brass. Interactive 3D collection: Model 01 Intertwined Links, Model 02 The Knot, and Model 03 The Ribbon Twist.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,400;0,500;0,600;1,400;1,500&family=Jost:wght@300;400;500&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
/* Layout: OTLIKA brand sheet as a web page. Wordmark masthead with collection switcher,
   one wide light-box stage holding the turning handle, a narrow spec column, then drawings and fixing. */
:root {{
  --paper: #E7E3DC;
  --surface: #F4F1EC;
  --ink: #16130F;
  --muted: #6A655E;
  --line: #CDC6BB;
  --stage-hi: #FBF9F5;
  --stage-lo: #D6CFC4;
  --accent: #7A5B22;
  --chip: rgba(244, 241, 236, 0.82);
  --sw-chrome: linear-gradient(135deg, #F7F9FB 0%, #9EA6AF 45%, #FFFFFF 55%, #6F7780 100%);
  --sw-brass: linear-gradient(135deg, #F3DFAE 0%, #B48A3E 45%, #F6E3B6 55%, #8A6524 100%);
  --sw-graphite: linear-gradient(135deg, #8C9096 0%, #3C3F44 45%, #9A9EA4 55%, #26282B 100%);
  --f-display: "Cormorant Garamond", Garamond, "Times New Roman", serif;
  --f-body: "Jost", "Futura", "Century Gothic", "Helvetica Neue", Arial, sans-serif;
  --f-mono: "IBM Plex Mono", ui-monospace, "SF Mono", Menlo, Consolas, monospace;
}}
@media (prefers-color-scheme: dark) {{
  :root:not([data-theme="light"]) {{
    --paper: #151311; --surface: #1D1B18; --ink: #EDE9E2; --muted: #A49E95; --line: #322E29;
    --stage-hi: #38342E; --stage-lo: #0E0D0B; --accent: #D6B470; --chip: rgba(29, 27, 24, 0.82);
    color-scheme: dark;
  }}
}}
:root[data-theme="dark"] {{
  --paper: #151311; --surface: #1D1B18; --ink: #EDE9E2; --muted: #A49E95; --line: #322E29;
  --stage-hi: #38342E; --stage-lo: #0E0D0B; --accent: #D6B470; --chip: rgba(29, 27, 24, 0.82);
  color-scheme: dark;
}}
[hidden] {{ display: none !important; }}
* {{ box-sizing: border-box; }}
body {{
  margin: 0; background: var(--paper); color: var(--ink);
  font: 400 1.02rem/1.65 var(--f-body);
  -webkit-font-smoothing: antialiased;
}}
/* masthead: wordmark | document title */
.masthead {{ display: flex; flex-wrap: wrap; align-items: center; gap: 14px clamp(20px, 3.5vw, 40px); border-bottom: 1px solid var(--line); padding-bottom: 18px; }}
.brand {{ display: grid; gap: 4px; }}
.wordmark {{ font: 500 clamp(2.3rem, 4.6vw, 3.1rem)/1 var(--f-display); letter-spacing: 0.24em; margin-right: -0.24em; color: var(--ink); }}
.tagline {{ font: 300 0.74rem/1.2 var(--f-body); letter-spacing: 0.24em; text-transform: uppercase; color: var(--muted); }}
.doc {{ display: grid; gap: 3px; padding-left: clamp(20px, 3.5vw, 40px); border-left: 1px solid var(--line); }}
.doc-1 {{ font: 400 0.92rem/1.3 var(--f-body); letter-spacing: 0.12em; text-transform: uppercase; }}
.doc-2 {{ font: 300 0.86rem/1.3 var(--f-body); letter-spacing: 0.1em; text-transform: uppercase; color: var(--muted); }}
.doc-3 {{ font: 300 0.86rem/1.3 var(--f-body); color: var(--muted); }}

/* collection switcher */
.collection {{
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px 24px;
  margin-top: -18px; padding-bottom: 16px; border-bottom: 1px solid var(--line);
}}
.model-tabs {{ display: flex; flex-wrap: wrap; gap: 8px; }}
.mtab {{
  appearance: none; cursor: pointer; display: inline-flex; align-items: baseline; gap: 9px;
  padding: 9px 16px; border-radius: 999px; border: 1px solid var(--line);
  background: var(--surface); color: var(--ink); font: 400 0.9rem/1.1 var(--f-body);
  transition: border-color 0.15s ease, background 0.15s ease, color 0.15s ease;
}}
.mtab:hover {{ border-color: var(--ink); }}
.mtab .mnum {{ font: 500 0.76rem/1 var(--f-mono); letter-spacing: 0.08em; color: var(--accent); }}
.mtab[aria-pressed="true"] {{ background: var(--ink); color: var(--paper); border-color: var(--ink); }}
.mtab[aria-pressed="true"] .mnum {{ color: var(--paper); opacity: 0.78; }}

@media (max-width: 520px) {{
  .doc {{ padding-left: 0; border-left: 0; border-top: 1px solid var(--line); padding-top: 12px; width: 100%; }}
  .collection {{ margin-top: -10px; }}
}}
.wrap {{
  max-width: 1200px; margin: 0 auto;
  padding-left: max(16px, env(safe-area-inset-left, 0px));
  padding-right: max(16px, env(safe-area-inset-right, 0px));
  padding-block: 22px 56px;
  display: grid; gap: clamp(32px, 5vw, 56px);
}}
.label {{
  font: 400 0.72rem/1.3 var(--f-body); letter-spacing: 0.18em; text-transform: uppercase; color: var(--muted);
}}

/* ---- hero ---- */
.hero {{ display: grid; grid-template-columns: minmax(0, 1.55fr) minmax(0, 1fr); gap: clamp(24px, 3.5vw, 48px); align-items: start; }}
.stage {{
  position: relative; aspect-ratio: 4 / 3.5; max-width: 100%; border-radius: 4px; overflow: hidden;
  background: radial-gradient(110% 85% at 42% 18%, var(--stage-hi) 0%, var(--stage-lo) 100%);
  touch-action: none;
}}
.stage canvas {{ position: absolute; inset: 0; width: 100%; height: 100%; display: block; outline: none; }}
.stage-status {{
  position: absolute; inset: 0; display: grid; place-items: center; padding: 24px; text-align: center;
  font: 400 0.9rem/1.5 var(--f-body); color: var(--muted); pointer-events: none;
}}
.hint {{ position: absolute; top: 14px; left: 14px; max-width: calc(100% - 250px); line-height: 1.55; pointer-events: none; color: var(--ink); opacity: 0.62; }}
.scene-switch {{ position: absolute; top: 10px; right: 12px; }}
.zoom {{
  position: absolute; right: 12px; top: 50%; transform: translateY(-50%);
  display: grid; gap: 2px; padding: 3px; border-radius: 999px;
  background: var(--chip); backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px); border: 1px solid var(--line);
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
.seg {{ display: inline-flex; padding: 3px; gap: 2px; border-radius: 999px; background: var(--chip); backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px); border: 1px solid var(--line); }}
.seg button, .toggle {{
  appearance: none; border: 0; background: transparent; color: var(--muted); cursor: pointer;
  font: 500 0.8rem/1 var(--f-body); letter-spacing: 0.02em; padding: 8px 12px; border-radius: 999px;
}}
.seg button[aria-pressed="true"] {{ background: var(--ink); color: var(--paper); }}
.toggle {{ background: var(--chip); border: 1px solid var(--line); backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px); display: inline-flex; gap: 8px; align-items: center; }}
.toggle .dot {{ width: 9px; height: 9px; border-radius: 50%; border: 1.5px solid var(--muted); }}
.toggle[aria-pressed="true"] {{ color: var(--ink); }}
.toggle[aria-pressed="true"] .dot {{ background: var(--accent); border-color: var(--accent); }}
button:focus-visible {{ outline: 2px solid var(--accent); outline-offset: 2px; }}

.intro {{ display: grid; gap: 20px; min-width: 0; padding-top: 4px; }}
.model-kicker {{ display: flex; align-items: baseline; justify-content: space-between; gap: 12px; }}
.model-name {{ font: 400 0.92rem/1.2 var(--f-body); letter-spacing: 0.14em; text-transform: uppercase; color: var(--accent); }}
h1 {{
  margin: 0; font: 500 clamp(3.6rem, 7.2vw, 6.2rem)/0.9 var(--f-display);
  letter-spacing: -0.01em; text-wrap: balance;
}}
h1 em {{ font-style: italic; font-weight: 400; color: var(--accent); }}
.lead {{ margin: 0; font-size: 1.08rem; line-height: 1.55; max-width: 36ch; text-wrap: pretty; }}
.finishes {{ display: grid; gap: 10px; }}
.swatches {{ display: flex; flex-wrap: wrap; gap: 8px; }}
.sw {{
  appearance: none; cursor: pointer; display: inline-flex; align-items: center; gap: 9px;
  padding: 7px 13px 7px 7px; border-radius: 999px; border: 1px solid var(--line);
  background: var(--surface); color: var(--ink); font: 500 0.85rem/1 var(--f-body);
}}
.sw i {{ width: 22px; height: 22px; border-radius: 50%; display: block; box-shadow: inset 0 0 0 1px rgba(0, 0, 0, 0.18); }}
.sw[data-finish="chrome"] i {{ background: var(--sw-chrome); }}
.sw[data-finish="brass"] i {{ background: var(--sw-brass); }}
.sw[data-finish="graphite"] i {{ background: var(--sw-graphite); }}
.sw[aria-pressed="true"] {{ border-color: var(--ink); box-shadow: inset 0 0 0 1px var(--ink); }}
.small {{ margin: 0; font-size: 0.82rem; color: var(--muted); }}
.spec {{ margin: 0; display: grid; grid-template-columns: auto minmax(0, 1fr); border-top: 1px solid var(--line); }}
.spec dt, .spec dd {{ margin: 0; padding: 9px 0; border-bottom: 1px solid var(--line); }}
.spec dt {{ color: var(--muted); font-size: 0.86rem; padding-right: 20px; }}
.spec dd {{ font-variant-numeric: tabular-nums; text-align: right; font-size: 0.94rem; }}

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
    <div class="brand">
      <span class="wordmark" role="img" aria-label="OTLIKA">OTLIKA</span>
      <span class="tagline">Luxury furniture handles</span>
    </div>
    <div class="doc">
      <span class="doc-1" id="doc-kind">Sculptural cabinet handle</span>
      <span class="doc-2">Design presentation</span>
      <span class="doc-3" id="doc-ver">Collection · Models 01–03</span>
    </div>
  </header>

  <nav class="collection" aria-label="Handle collection">
    <span class="label">Collection</span>
    <div class="model-tabs" role="group" aria-label="Select handle model">
      <button type="button" class="mtab" data-model="01" aria-pressed="true"><span class="mnum">01</span>Intertwined Links</button>
      <button type="button" class="mtab" data-model="02" aria-pressed="false"><span class="mnum">02</span>The Knot</button>
      <button type="button" class="mtab" data-model="03" aria-pressed="false"><span class="mnum">03</span>The Ribbon Twist</button>
    </div>
  </nav>

  <div class="hero">
    <div class="stage" id="stage" aria-label="Interactive 3D view of the handle. Drag to turn it.">
      <div class="stage-status" id="stage-status">Loading the 3D view…</div>
      <span class="label hint">Drag to turn · pinch or scroll to zoom where you point · right-drag or two fingers to move</span>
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
        <button type="button" class="toggle" id="door-toggle" aria-pressed="true"><span class="dot" aria-hidden="true"></span>Door panel</button>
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
        <span class="label">Finish</span>
        <div class="swatches" role="group" aria-label="Finish preview">
          <button type="button" class="sw" id="f-chrome" data-finish="chrome" aria-pressed="true"><i aria-hidden="true"></i>Mirror chrome</button>
          <button type="button" class="sw" id="f-brass" data-finish="brass" aria-pressed="false"><i aria-hidden="true"></i>Brass PVD</button>
          <button type="button" class="sw" id="f-graphite" data-finish="graphite" aria-pressed="false"><i aria-hidden="true"></i>Graphite PVD</button>
        </div>
        <p class="small">Mirror chrome is the standard finish. The PVD colours are a preview and still to be confirmed.</p>
      </div>
      <dl class="spec" id="m-spec"></dl>
      <p class="small">Choose “On a drawer” above the 3D view to see the handle at real size on a chest of drawers.</p>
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

// ---- renderer ----
let renderer;
try {{
  renderer = new THREE.WebGLRenderer({{ antialias: true, alpha: true }});
}} catch (e) {{
  fail('This browser cannot show the 3D view. The drawings below show the handle in full.');
  throw e;
}}
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setClearColor(0x000000, 0);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.VSMShadowMap;
renderer.domElement.setAttribute('aria-hidden', 'true');
stage.prepend(renderer.domElement);
const maxAniso = renderer.capabilities.getMaxAnisotropy();

let seed = 20261104;
const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;

// ---- reflection environments ----
function studioEnvScene() {{
  const s = new THREE.Scene();
  s.add(new THREE.Mesh(new THREE.SphereGeometry(40, 96, 48), new THREE.ShaderMaterial({{
    side: THREE.BackSide, depthWrite: false,
    vertexShader: 'varying vec3 vD; void main(){{ vD = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }}',
    fragmentShader: `varying vec3 vD;
      void main(){{
        float y = vD.y;
        vec3 top = vec3(0.07, 0.07, 0.075);
        vec3 hor = vec3(0.62, 0.57, 0.50);
        vec3 low = vec3(0.36, 0.33, 0.29);
        vec3 col = y > 0.0 ? mix(hor, top, smoothstep(0.1, 0.7, y)) : mix(hor, low, smoothstep(0.0, 0.6, -y));
        float flag = smoothstep(0.8, 0.97, vD.z) * (1.0 - smoothstep(0.12, 0.3, abs(y)));
        col *= 1.0 - 0.9 * flag;
        gl_FragColor = vec4(col, 1.0);
      }}`,
  }})));
  const panel = (w, h, k, x, y, z, tint = [1, 1, 1]) => {{
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({{ side: THREE.DoubleSide }}));
    m.material.color.setRGB(tint[0] * k, tint[1] * k, tint[2] * k);
    m.position.set(x, y, z); m.lookAt(0, 0, 0); s.add(m);
  }};
  panel(22, 9, 10, -12, 13, 9);
  panel(13, 10, 5, 11, 8, 13);
  panel(2.6, 20, 9, 16, 2, 3);
  panel(2.0, 15, 8, -7, 0, 16);
  panel(22, 1.8, 6, 0, 17, -3);
  panel(16, 2.2, 3.5, 0, 6, -17);
  panel(12, 7, 1.3, -12, -11, 7, [1, 0.93, 0.82]);
  return s;
}}
const HANDLE_FROM_FLOOR = 0.6957;
function roomEnvScene() {{
  const s = new THREE.Scene();
  const mb = (r, g, b) => new THREE.MeshBasicMaterial({{ color: new THREE.Color(r, g, b), side: THREE.BackSide }});
  const box = new THREE.Mesh(new THREE.BoxGeometry(6, 3, 6),
    [mb(0.44, 0.40, 0.35), mb(0.40, 0.37, 0.32), mb(0.58, 0.56, 0.52), mb(0.30, 0.20, 0.12), mb(0.47, 0.43, 0.38), mb(0.52, 0.48, 0.42)]);
  box.position.set(0.3, 1.5 - HANDLE_FROM_FLOOR, 2.5);
  s.add(box);
  const lamp = (w, h, k, x, y, z, rx, ry, tint = [1, 0.985, 0.96]) => {{
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({{ side: THREE.DoubleSide }}));
    m.material.color.setRGB(tint[0] * k, tint[1] * k, tint[2] * k);
    m.position.set(x, y, z); m.rotation.set(rx, ry, 0); s.add(m);
  }};
  lamp(1.7, 1.6, 9, -2.69, 0.75, 1.1, 0, Math.PI / 2, [0.96, 0.98, 1]);
  lamp(0.5, 0.5, 5, 0.3, 2.29, 1.5, Math.PI / 2, 0);
  lamp(0.5, 0.5, 5, 0.3, 2.29, 0.1, Math.PI / 2, 0);
  const chest = new THREE.Mesh(new THREE.BoxGeometry(1.4, 0.85, 0.48), new THREE.MeshBasicMaterial({{ color: new THREE.Color(0.30, 0.27, 0.23) }}));
  chest.position.set(0, -HANDLE_FROM_FLOOR + 0.425, -0.26);
  s.add(chest);
  return s;
}}
const pmrem = new THREE.PMREMGenerator(renderer);
const envStudio = pmrem.fromScene(studioEnvScene(), 0.015).texture;
const envRoom = pmrem.fromScene(roomEnvScene(), 0.02).texture;

const scene = new THREE.Scene();
const FINISH = {{
  chrome:   {{ color: 0xd6d9dc, roughness: 0.025 }},
  brass:    {{ color: 0xe3c27c, roughness: 0.07 }},
  graphite: {{ color: 0x66696e, roughness: 0.14 }},
}};
const mat = new THREE.MeshPhysicalMaterial({{ metalness: 1, vertexColors: true, color: FINISH.chrome.color, roughness: FINISH.chrome.roughness }});

// ---- studio ----
const studio = new THREE.Group();
const studioHandle = new THREE.Mesh(new THREE.BufferGeometry(), mat);
studioHandle.castShadow = true;
studio.add(studioHandle);
const door = new THREE.Mesh(new THREE.PlaneGeometry(1400, 1600), new THREE.MeshStandardMaterial({{ color: 0xd8cfc1, roughness: 0.95 }}));
door.position.set(0, 0, -0.05);
door.receiveShadow = true;
studio.add(door);
scene.add(studio);

// ---- room (centered at X = 0, top drawer centre at Y = 0) ----
const FH = 242.67, GAP = 3, CW = 1400;
const X = 0, floorY = -HANDLE_FROM_FLOOR * 1000;
function canvasTex(w, h, draw, repeat) {{
  const cv = document.createElement('canvas'); cv.width = w; cv.height = h;
  draw(cv.getContext('2d'), w, h);
  const t = new THREE.CanvasTexture(cv);
  t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = maxAniso;
  if (repeat) {{ t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(...repeat); }}
  return t;
}}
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

const room = new THREE.Group();
room.visible = false;
scene.add(room);
const lacquer = new THREE.MeshPhysicalMaterial({{ color: 0xb0a596, map: brushed, roughness: 0.4, clearcoat: 0.35, clearcoatRoughness: 0.3 }});
const carcassMat = new THREE.MeshPhysicalMaterial({{ color: 0x8f8476, map: brushed, roughness: 0.45 }});
const add = (geo, m, x, y, z, cast = true) => {{ const o = new THREE.Mesh(geo, m); o.position.set(x, y, z); o.castShadow = cast; o.receiveShadow = true; room.add(o); return o; }};
const box = (w, h, d) => new THREE.BoxGeometry(w, h, d);
add(box(CW, 740, 460), carcassMat, X, floorY + 450, -250);
add(box(CW + 20, 25, 500), lacquer, X, floorY + 832.5, -240);
add(box(CW - 60, 80, 420), new THREE.MeshStandardMaterial({{ color: 0x3a342e, roughness: 0.7 }}), X, floorY + 40, -280);
const roomHandles = [];
const drawerYs = [];
for (let k = 0; k < 3; k++) {{
  const y = floorY + 817 - FH / 2 - k * (FH + GAP);
  drawerYs.push(y);
  add(box(CW - 2 * GAP, FH, 20), lacquer, X, y, -10);
  const h = new THREE.Mesh(new THREE.BufferGeometry(), mat);
  h.castShadow = true;
  room.add(h);
  roomHandles.push(h);
}}
const plaster = new THREE.MeshStandardMaterial({{ color: 0xdcd3c5, roughness: 0.95 }});
add(new THREE.PlaneGeometry(8000, 3200), plaster, X, floorY + 1600, -500, false);
add(box(8000, 90, 18), new THREE.MeshStandardMaterial({{ color: 0xebe5da, roughness: 0.8 }}), X, floorY + 45, -491);
const floor = add(new THREE.PlaneGeometry(8000, 8000), new THREE.MeshStandardMaterial({{ map: oak, roughness: 0.55 }}), X, floorY, 1500, false);
floor.rotation.x = -Math.PI / 2;
add(box(720, 520, 26), new THREE.MeshStandardMaterial({{ color: 0x2b2622, roughness: 0.6 }}), X + 90, floorY + 1530, -487);
add(new THREE.PlaneGeometry(660, 460), new THREE.MeshStandardMaterial({{ map: art, roughness: 0.9 }}), X + 90, floorY + 1530, -473.8, false);
const vase = add(new THREE.LatheGeometry([[0, 0], [58, 0], [72, 30], [93, 110], [88, 172], [56, 232], [34, 272], [39, 304], [33, 306]].map(([r, y]) => new THREE.Vector2(r, y)), 72),
  new THREE.MeshStandardMaterial({{ color: 0xe9e2d6, roughness: 0.6 }}), X + 480, floorY + 845, -270);
vase.material.side = THREE.DoubleSide;
add(box(255, 34, 185), new THREE.MeshStandardMaterial({{ color: 0x5c5247, roughness: 0.8 }}), X - 470, floorY + 862, -255).rotation.y = 0.06;
add(box(238, 28, 172), new THREE.MeshStandardMaterial({{ color: 0xb9ac97, roughness: 0.85 }}), X - 462, floorY + 893, -262).rotation.y = -0.05;

// ---- lights ----
const hemi = new THREE.HemisphereLight(0xfff8ee, 0xb5a893, 0.75);
const sun = new THREE.DirectionalLight(0xfff6ea, 1.6);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
sun.shadow.radius = 14;
sun.shadow.blurSamples = 20;
sun.shadow.bias = -0.0002;
scene.add(hemi, sun, sun.target);
function placeSun(p, t, half, near, far) {{
  sun.position.copy(p); sun.target.position.copy(t);
  Object.assign(sun.shadow.camera, {{ left: -half, right: half, top: half, bottom: -half, near, far }});
  sun.shadow.camera.updateProjectionMatrix();
}}

// ---- binary mesh loader + cache ----
const geomCache = new Map();
async function loadGeometry(modelId) {{
  if (geomCache.has(modelId)) return geomCache.get(modelId);
  const m = MODELS[modelId];
  const resp = await fetch(m.meshUrl);
  if (!resp.ok) throw new Error('HTTP ' + resp.status);
  const buf = await resp.arrayBuffer();
  const meta = m.meta;
  const nv = meta.nv, ni = meta.ni;
  const idxBytes = ni * (meta.idx32 ? 4 : 2);
  const expected = nv * 12 + idxBytes + nv * 3;
  if (buf.byteLength !== expected) throw new Error('Corrupt mesh payload');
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
  return geom;
}}

// ---- active model state ----
let activeId = '01';
const modelState = () => {{
  const m = MODELS[activeId], bmin = m.meta.bmin, bmax = m.meta.bmax;
  const cx = (bmin[0] + bmax[0]) / 2, cy = (bmin[1] + bmax[1]) / 2, cz = (bmin[2] + bmax[2]) / 2;
  const bw = bmax[0] - bmin[0], bh = bmax[1] - bmin[1], bd = bmax[2] - bmin[2];
  return {{ m, cx, cy, cz, bw, bh, bd }};
}};

// ---- camera, controls, views ----
const camera = new THREE.PerspectiveCamera(28, 1, 1, 3000);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enablePan = true;
controls.screenSpacePanning = true;
controls.enableDamping = true;
controls.dampingFactor = 0.08;
const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const STUDIO_DIRS = {{ three: [-0.42, 0.26, 0.87], front: [0, 0, 1], side: [-1, 0, 0], back: [0, 0, -1] }};

function viewPose(mode, name) {{
  const {{ bw, bh, cz }} = modelState();
  if (mode === 'studio') {{
    const target = V3(0, 0, cz);
    const t = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
    const dist = Math.max((bh * 0.5 + 11) / t, (bw * 0.5 + 16) / (t * camera.aspect));
    return {{ target, pos: V3(...STUDIO_DIRS[name]).normalize().multiplyScalar(dist).add(target) }};
  }}
  const closeZ = Math.max(290, bw * 2.75);
  const ROOM_POSES = {{
    wide:     {{ target: [0, floorY + 760, -250], pos: [700, floorY + 1500, 2750], widen: 1 }},
    standing: {{ target: [0, -90, 0], pos: [260, floorY + 1600, 900], widen: 1 }},
    close:    {{ target: [0, 0, cz], pos: [-closeZ * 0.52, 60, closeZ], widen: 0 }},
  }};
  const r = ROOM_POSES[name], target = V3(...r.target), pos = V3(...r.pos);
  const k = r.widen ? Math.max(1, 1.2 / camera.aspect) : 1;
  return {{ target, pos: pos.sub(target).multiplyScalar(k).add(target) }};
}}
let needs = true, tween = null, mode = 'studio', sized = false;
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
    needs = true; return;
  }}
  tween = {{ fromT, toT: to.target, fromO, toO, t0: performance.now(), dur: 950 }};
}}
const viewButtons = [...document.querySelectorAll('[data-view]')];
const pressView = (name) => viewButtons.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.view === name)));
viewButtons.forEach((b) => b.addEventListener('click', () => {{ pressView(b.dataset.view); goTo(b.dataset.view); }}));
controls.addEventListener('start', () => {{ tween = null; zoomAnim = null; pressView(null); }});

// ---- zoom & pan ----
let zoomAnim = null, engaged = false, touchCount = 0, pinchD = 0, gesturing = false, gScale = 1, toastTimer = 0;
const camDist = () => camera.position.distanceTo(controls.target);
const clampDist = (d) => THREE.MathUtils.clamp(d, controls.minDistance, controls.maxDistance);
function setDist(d) {{
  const off = camera.position.clone().sub(controls.target);
  camera.position.copy(controls.target).add(off.setLength(clampDist(d)));
  needs = true;
}}
function clampTarget() {{
  const {{ bw, bh, cz }} = modelState();
  const boxBound = mode === 'studio'
    ? new THREE.Box3(V3(-Math.max(70, bw * 0.75), -Math.max(70, bh * 0.75), cz - 40), V3(Math.max(70, bw * 0.75), Math.max(70, bh * 0.75), cz + 40))
    : new THREE.Box3(V3(-1300, floorY + 40, -480), V3(1300, floorY + 1900, 500));
  const t = controls.target, d = t.clone().clamp(boxBound.min, boxBound.max).sub(t);
  if (d.lengthSq() > 0) {{ t.add(d); camera.position.add(d); }}
}}
const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
function pointUnder(clientX, clientY) {{
  const r = renderer.domElement.getBoundingClientRect();
  ndc.set(((clientX - r.left) / r.width) * 2 - 1, -((clientY - r.top) / r.height) * 2 + 1);
  camera.updateMatrixWorld();
  ray.setFromCamera(ndc, camera);
  const pick = mode === 'studio' ? studio.children : room.children.filter((o) => !roomHandles.includes(o));
  const hit = ray.intersectObjects(pick.filter((o) => o.visible), false)[0];
  if (hit) return hit.point.clone();
  const plane = new THREE.Plane().setFromNormalAndCoplanarPoint(camera.getWorldDirection(V3(0, 0, 0)), controls.target);
  return ray.ray.intersectPlane(plane, V3(0, 0, 0)) || controls.target.clone();
}}
function zoomAbout(P, f) {{
  tween = null; zoomAnim = null; pressView(null);
  const d0 = camDist(), d1 = clampDist(d0 * f);
  if (!(d0 > 0)) return;
  const k = d1 / d0;
  camera.position.sub(P).multiplyScalar(k).add(P);
  controls.target.sub(P).multiplyScalar(k).add(P);
  clampTarget();
  needs = true;
}}
function panBy(dx, dy) {{
  camera.updateMatrixWorld();
  const perPx = 2 * camDist() * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) / renderer.domElement.clientHeight;
  const move = V3(0, 0, 0).setFromMatrixColumn(camera.matrixWorld, 0).multiplyScalar(-dx * perPx)
    .add(V3(0, 0, 0).setFromMatrixColumn(camera.matrixWorld, 1).multiplyScalar(dy * perPx));
  camera.position.add(move); controls.target.add(move);
  clampTarget();
  needs = true;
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
  zoomAnim = {{ r0, r1, t0: performance.now(), dur: 260 }};
}}
document.getElementById('z-in').addEventListener('click', () => zoomBy(0.72));
document.getElementById('z-out').addEventListener('click', () => zoomBy(1 / 0.72));
const toast = document.getElementById('zoom-toast');
function showToast() {{
  toast.classList.add('on');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove('on'), 1800);
}}
stage.addEventListener('pointerdown', () => {{ engaged = true; }}, {{ capture: true }});
stage.addEventListener('pointerleave', (e) => {{ if (e.pointerType !== 'touch') engaged = false; }});
controls.touches = {{ ONE: THREE.TOUCH.ROTATE, TWO: null }};
const fingerGap = (t) => Math.hypot(t[0].clientX - t[1].clientX, t[0].clientY - t[1].clientY);
const fingerMid = (t) => [(t[0].clientX + t[1].clientX) / 2, (t[0].clientY + t[1].clientY) / 2];
let pinchMid = null, pinchAnchor = null;
function startPinch(t) {{
  pinchD = fingerGap(t); pinchMid = fingerMid(t); pinchAnchor = pointUnder(...pinchMid);
  tween = null; zoomAnim = null; pressView(null);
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
  if (!pinch && !engaged) {{ showToast(); return; }}
  e.preventDefault();
  if (gesturing) return;
  const px = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaMode === 2 ? e.deltaY * 400 : e.deltaY;
  zoomAbout(anchorFor(e.clientX, e.clientY), Math.exp(THREE.MathUtils.clamp(px, -150, 150) * (pinch ? 0.012 : 0.0022)));
}}, {{ capture: true, passive: false }});
stage.addEventListener('gesturestart', (e) => {{ e.preventDefault(); gesturing = true; gScale = 1; }});
stage.addEventListener('gesturechange', (e) => {{
  e.preventDefault();
  if (touchCount) return;
  zoomAbout(anchorFor(e.clientX, e.clientY), gScale / e.scale); gScale = e.scale;
}});
stage.addEventListener('gestureend', (e) => {{ e.preventDefault(); gesturing = false; }});

// ---- finish & door ----
const finishButtons = [...document.querySelectorAll('[data-finish]')];
finishButtons.forEach((b) => b.addEventListener('click', () => {{
  const f = FINISH[b.dataset.finish];
  mat.color.setHex(f.color); mat.roughness = f.roughness;
  finishButtons.forEach((o) => o.setAttribute('aria-pressed', String(o === b)));
  needs = true;
}}));

const doorBtn = document.getElementById('door-toggle');
doorBtn.addEventListener('click', () => {{
  door.visible = !door.visible;
  doorBtn.setAttribute('aria-pressed', String(door.visible));
  needs = true;
}});

// ---- scene mode ----
const sceneButtons = [...document.querySelectorAll('[data-scene]')];
function updateSceneControls(instant, resetPose = true) {{
  const {{ bw, bh, cz }} = modelState();
  const isStudio = mode === 'studio';
  studio.visible = isStudio; room.visible = !isStudio;
  scene.environment = isStudio ? envStudio : envRoom;
  scene.background = isStudio ? null : new THREE.Color(0xd9d0c3);
  renderer.toneMappingExposure = isStudio ? 1.0 : 0.95;
  hemi.intensity = isStudio ? 0.75 : 0.3;
  sun.intensity = isStudio ? 1.6 : 2.6;
  const studioHalf = Math.max(80, Math.max(bw, bh) * 0.85);
  if (isStudio) placeSun(V3(-70, 115, 150), V3(0, 0, cz), studioHalf, 20, 450);
  else placeSun(V3(-1700, floorY + 2300, 1500), V3(0, floorY + 500, -250), 1250, 100, 7000);
  camera.near = isStudio ? 1 : 5; camera.far = isStudio ? 3000 : 20000; camera.updateProjectionMatrix();
  Object.assign(controls, isStudio
    ? {{ minDistance: 110, maxDistance: Math.max(650, bw * 5.5), minAzimuthAngle: -Infinity, maxAzimuthAngle: Infinity, maxPolarAngle: Math.PI }}
    : {{ minDistance: 140, maxDistance: 3600, minAzimuthAngle: -1.2, maxAzimuthAngle: 1.2, maxPolarAngle: 1.62 }});
  document.getElementById('views-studio').hidden = !isStudio;
  document.getElementById('views-room').hidden = isStudio;
  doorBtn.hidden = !isStudio;
  sceneButtons.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.scene === mode)));
  if (resetPose) {{
    const first = isStudio ? 'three' : 'standing';
    pressView(first); goTo(first, instant);
  }}
  needs = true;
}}
function setMode(m, instant) {{
  mode = m;
  updateSceneControls(instant, true);
}}
sceneButtons.forEach((b) => b.addEventListener('click', () => {{ if (b.dataset.scene !== mode) setMode(b.dataset.scene); }}));

// ---- model switching ----
const modelButtons = [...document.querySelectorAll('[data-model]')];
let loadToken = 0;
function renderModelMeta(m) {{
  document.title = `OTLIKA · Model ${{m.num}} — ${{m.name}}`;
  document.getElementById('doc-kind').textContent = m.docKind;
  document.getElementById('m-name').textContent = m.name;
  document.getElementById('m-num').textContent = m.num;
  document.getElementById('m-lead').textContent = m.lead;

  const specEl = document.getElementById('m-spec');
  specEl.innerHTML = m.specs.map(([k, v]) => `<dt>${{k}}</dt><dd>${{v}}</dd>`).join('');

  document.getElementById('d-sub').textContent = m.designSub;
  document.getElementById('d-cols').innerHTML = m.designParas.map((p) => `<p>${{p}}</p>`).join('');

  const figsEl = document.getElementById('dims-figs');
  figsEl.style.setProperty('--fw', m.dimsFw + 'fr');
  figsEl.style.setProperty('--sw', m.dimsSw + 'fr');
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
    const {{ cx, cy }} = modelState();
    studioHandle.geometry = geom;
    studioHandle.position.set(-cx, -cy, 0);
    roomHandles.forEach((h, i) => {{
      h.geometry = geom;
      h.position.set(-cx, drawerYs[i] - cy, 0);
    }});
    statusEl.hidden = true;
    if (sized) updateSceneControls(instant, true);
    needs = true;
  }} catch (err) {{
    if (tok !== loadToken) return;
    fail('The 3D view could not load. The drawings below show the handle in full.');
    console.error(err);
  }}
}}

modelButtons.forEach((b) => b.addEventListener('click', () => {{
  if (b.dataset.model !== activeId) selectModel(b.dataset.model, false, true);
}}));
window.addEventListener('hashchange', () => {{
  const m = location.hash.match(/^#model-(0[1-3])$/);
  if (m && m[1] !== activeId) selectModel(m[1], false, false);
}});

const initMatch = location.hash.match(/^#model-(0[1-3])$/);
await selectModel(initMatch ? initMatch[1] : '01', true, false);

new ResizeObserver(() => {{
  const w = stage.clientWidth, h = stage.clientHeight;
  if (!w || !h) return;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  if (!sized) {{ sized = true; updateSceneControls(true, true); }}
  needs = true;
}}).observe(stage);

const ease = (k) => (k < 0.5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2);
let shown = false;
renderer.setAnimationLoop((now) => {{
  if (!sized) return;
  if (tween) {{
    const k = Math.min(1, (now - tween.t0) / tween.dur), e = ease(k), a = tween.fromO, b = tween.toO;
    controls.target.lerpVectors(tween.fromT, tween.toT, e);
    const sph = new THREE.Spherical(a.radius * Math.pow(b.radius / a.radius, e), a.phi + (b.phi - a.phi) * e, a.theta + (b.theta - a.theta) * e);
    camera.position.setFromSpherical(sph).add(controls.target);
    camera.lookAt(controls.target);
    needs = true;
    if (k >= 1) tween = null;
  }} else {{
    if (zoomAnim) {{
      const k = Math.min(1, (now - zoomAnim.t0) / zoomAnim.dur), e = ease(k);
      setDist(zoomAnim.r0 * Math.pow(zoomAnim.r1 / zoomAnim.r0, e));
      if (k >= 1) zoomAnim = null;
    }}
    if (controls.update()) {{ clampTarget(); needs = true; }}
  }}
  if (needs) {{
    renderer.render(scene, camera);
    needs = false;
    if (!shown) {{ shown = true; if (geomCache.has(activeId)) statusEl.hidden = true; }}
  }}
}});
</script>
</body>
</html>
"""


def main():
    os.makedirs(os.path.join(SITE_DIR, "meshes"), exist_ok=True)

    # 1. Model 01 (verbatim)
    m1_meta, m1_bin, m1_fw, m1_sw, m1_front, m1_side = extract_model01()
    open(os.path.join(SITE_DIR, "meshes/model01.bin"), "wb").write(m1_bin)
    print(f"wrote meshes/model01.bin ({len(m1_bin) / 1e6:.2f} MB, nv={m1_meta['nv']}, ni={m1_meta['ni']})")

    # 2. Model 02 (The Knot)
    m2_meta, m2_bin = process_stl_to_bin(M02_STL, target_faces=62000)
    open(os.path.join(SITE_DIR, "meshes/model02.bin"), "wb").write(m2_bin)
    print(f"wrote meshes/model02.bin ({len(m2_bin) / 1e6:.2f} MB, nv={m2_meta['nv']}, ni={m2_meta['ni']})")
    m2_fw, m2_sw, m2_front, m2_side, pin_x, pin_y = build_model02_figs(m2_meta)

    # 3. Model 03 (The Ribbon Twist)
    m3_meta, m3_bin = process_stl_to_bin(M03_STL, target_faces=62000)
    open(os.path.join(SITE_DIR, "meshes/model03.bin"), "wb").write(m3_bin)
    print(f"wrote meshes/model03.bin ({len(m3_bin) / 1e6:.2f} MB, nv={m3_meta['nv']}, ni={m3_meta['ni']})")
    m3_fw, m3_sw, m3_front, m3_side = build_model03_figs(m3_meta)

    # Compute exact Model 02 / 03 bounding-box dimensions for specs & copy
    m2_w = m2_meta["bmax"][0] - m2_meta["bmin"][0]
    m2_h = m2_meta["bmax"][1] - m2_meta["bmin"][1]
    m2_d = m2_meta["bmax"][2] - m2_meta["bmin"][2]
    m2_left = -m2_meta["bmin"][0]
    m2_top = m2_meta["bmax"][1]

    m3_w = m3_meta["bmax"][0] - m3_meta["bmin"][0]
    m3_h = m3_meta["bmax"][1] - m3_meta["bmin"][1]
    m3_d = m3_meta["bmax"][2] - m3_meta["bmin"][2]

    models_data = {
        "01": {
            "num": "01",
            "name": "Intertwined Links",
            "docKind": "Sculptural cabinet handle",
            "lead": "Two solid chain links, hooked through each other and joined into a single piece. Mirror-polished all over and fixed with one screw you never see.",
            "meshUrl": "meshes/model01.bin",
            "meta": m1_meta,
            "specs": [
                ["Overall size", "57.0 × 72.7 × 31.8 mm"],
                ["Links", "2 identical, 60.2 × 36.2 mm"],
                ["Wire", "Ø 10.6 mm, solid round"],
                ["Material", "Solid brass"],
                ["Weight", "approx. 200 g"],
                ["Finger space", "7 mm behind the links"],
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
            "docKind": "Sculptural cabinet knob",
            "lead": "A single continuous trefoil knot cast from the exact same solid round wire as Model 01. Three intertwined passes frame an open centre, held flush with one concealed screw and an anti-rotation pin.",
            "meshUrl": "meshes/model02.bin",
            "meta": m2_meta,
            "specs": [
                ["Overall size", f"{m2_w:.1f} × {m2_h:.1f} × {m2_d:.1f} mm"],
                ["Form", "Continuous 3-lobe trefoil"],
                ["Wire", "Ø 10.6 mm, solid round"],
                ["Material", "Solid brass"],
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
                f'Mark the main M4 screw axis (<span class="num">{m2_left:.1f} mm</span> from the left edge, <span class="num">{m2_top:.1f} mm</span> from the top) and the anti-rotation pin (<span class="num">{pin_x:.1f} mm</span> right, <span class="num">{pin_y:.1f} mm</span> up from the screw).',
                'Drill a <span class="num">Ø 4.5 mm</span> through-hole for the M4 screw and a shallow <span class="num">Ø 3.2 mm</span> blind pocket (<span class="num">4 mm</span> deep) on the front face for the stainless dowel pin.',
                'Seat the dowel pin into the handle, place it flush against the door, and tighten from inside with an M4 machine screw sized to door thickness plus <span class="num">8 mm</span>.',
            ],
        },
        "03": {
            "num": "03",
            "name": "The Ribbon Twist",
            "docKind": "Sculptural drawer pull",
            "lead": "A solid pillowed brass ribbon that lifts off the drawer front and executes a single, slow 180-degree helical twist across its span. Mounted on standard 128 mm centres with zero visible hardware.",
            "meshUrl": "meshes/model03.bin",
            "meta": m3_meta,
            "specs": [
                ["Overall size", f"{m3_w:.1f} × {m3_h:.1f} × {m3_d:.1f} mm"],
                ["Cross-section", "16.0 × 7.2 mm, pillowed"],
                ["Twist", "180° helical across span"],
                ["Material", "Solid brass"],
                ["Weight", "approx. 136 g"],
                ["Finger space", "19.5 mm at centre grip"],
                ["Fixing", "2 concealed M4 (128 mm pitch)"],
            ],
            "designSub": "Liquid metal in motion",
            "designParas": [
                "Over each rear standoff, the wide 16 mm face stands upright against the drawer. As the bar arches forward into the room, it rotates smoothly through 90° at the midpoint before turning upright again at the opposite end.",
                "In mirror chrome or PVD brass, that half-twist creates one unbroken S-curved reflection that glides along the handle as you move, while the horizontal centre section offers a generous 19.5 mm grip.",
            ],
            "dimsFw": f"{m3_fw:.2f}",
            "dimsSw": f"{m3_sw:.2f}",
            "frontSvg": m3_front,
            "sideSvg": m3_side,
            "fixingSub": "Standard 128 mm twin concealed screws",
            "fixingSteps": [
                'Mark two horizontal centres <span class="num">128.0 mm</span> apart (<span class="num">14.0 mm</span> in from each end of the handle, centred vertically on the ribbon).',
                'Drill two <span class="num">Ø 4.5 mm</span> through-holes at those marks.',
                'Fix the pull from inside the drawer front with two M4 machine screws. Each standoff has <span class="num">10 mm</span> of usable M4 thread (choose door thickness plus <span class="num">8 mm</span>).',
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
