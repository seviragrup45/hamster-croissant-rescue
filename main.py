#!/usr/bin/env python3
"""
Hamster vs. Croissant: The Wordless Rescue
Pure Python 3 standard-library rasterizer and PNG encoder.
Renders a 1024x1024 wordless comedy scene to /output/entry.png (or argv[1]).
"""

import math
import os
import random
import struct
import sys
import zlib

WIDTH = 1024
HEIGHT = 1024


def clamp(v, lo=0.0, hi=1.0):
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def lerp(a, b, t):
    return a + (b - a) * t


def lerp_rgb(c1, c2, t):
    return (
        c1[0] + (c2[0] - c1[0]) * t,
        c1[1] + (c2[1] - c1[1]) * t,
        c1[2] + (c2[2] - c1[2]) * t,
    )


def smoothstep(e0, e1, x):
    t = clamp((x - e0) / (e1 - e0)) if e1 != e0 else 0.0
    return t * t * (3.0 - 2.0 * t)


def hash2(x, y):
    n = (int(x) * 374761393 + int(y) * 668265263) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFF) / 65535.0


def value_noise(x, y):
    ix = math.floor(x)
    iy = math.floor(y)
    fx = x - ix
    fy = y - iy
    ux = fx * fx * (3.0 - 2.0 * fx)
    uy = fy * fy * (3.0 - 2.0 * fy)
    a = hash2(ix, iy)
    b = hash2(ix + 1, iy)
    c = hash2(ix, iy + 1)
    d = hash2(ix + 1, iy + 1)
    return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy


def fbm2(x, y, octaves=3):
    val = 0.0
    amp = 0.5
    freq = 1.0
    for _ in range(octaves):
        val += amp * value_noise(x * freq, y * freq)
        freq *= 2.03
        amp *= 0.5
    return val


def bezier_quad(p0, p1, p2, steps=24):
    pts = []
    for i in range(steps + 1):
        t = i / steps
        mt = 1.0 - t
        pts.append((
            mt * mt * p0[0] + 2.0 * mt * t * p1[0] + t * t * p2[0],
            mt * mt * p0[1] + 2.0 * mt * t * p1[1] + t * t * p2[1],
        ))
    return pts


def bezier_cubic(p0, p1, p2, p3, steps=32):
    pts = []
    for i in range(steps + 1):
        t = i / steps
        mt = 1.0 - t
        pts.append((
            mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0],
            mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1],
        ))
    return pts


# ---------------------------------------------------------------------------
# Signed-distance helpers
# ---------------------------------------------------------------------------

def sdf_round_box(px, py, cx, cy, hx, hy, r):
    qx = abs(px - cx) - (hx - r)
    qy = abs(py - cy) - (hy - r)
    ox = max(qx, 0.0)
    oy = max(qy, 0.0)
    return math.sqrt(ox * ox + oy * oy) + min(max(qx, qy), 0.0) - r


def point_in_poly_dist(px, py, poly):
    """Returns signed distance to polygon (negative inside)."""
    n = len(poly)
    d2 = 1e18
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        ex = xj - xi
        ey = yj - yi
        wx = px - xi
        wy = py - yi
        denom = ex * ex + ey * ey
        t = clamp((wx * ex + wy * ey) / denom) if denom > 1e-8 else 0.0
        bx = wx - ex * t
        by = wy - ey * t
        cand = bx * bx + by * by
        if cand < d2:
            d2 = cand
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi + 1e-12) + xi):
            inside = not inside
        j = i
    d = math.sqrt(d2)
    return -d if inside else d


# ---------------------------------------------------------------------------
# Pure-stdlib RGB Canvas & Rasterizer
# ---------------------------------------------------------------------------

class Canvas:
    def __init__(self, w, h, bg=(240, 224, 198)):
        self.w = w
        self.h = h
        self.stride = w * 3
        self.buf = bytearray(bytes(bg) * (w * h))

    def _blend_pixel(self, idx, r, g, b, a, mode="normal"):
        if a <= 0.0:
            return
        if a > 1.0:
            a = 1.0
        buf = self.buf
        dr = buf[idx]
        dg = buf[idx + 1]
        db = buf[idx + 2]
        if mode == "normal":
            inv = 1.0 - a
            nr = dr * inv + r * a
            ng = dg * inv + g * a
            nb = db * inv + b * a
        elif mode == "add":
            nr = dr + r * a
            ng = dg + g * a
            nb = db + b * a
        elif mode == "screen":
            sr = 255.0 - (255.0 - dr) * (255.0 - r) / 255.0
            sg = 255.0 - (255.0 - dg) * (255.0 - g) / 255.0
            sb = 255.0 - (255.0 - db) * (255.0 - b) / 255.0
            inv = 1.0 - a
            nr = dr * inv + sr * a
            ng = dg * inv + sg * a
            nb = db * inv + sb * a
        elif mode == "multiply":
            mr = dr * r / 255.0
            mg = dg * g / 255.0
            mb = db * b / 255.0
            inv = 1.0 - a
            nr = dr * inv + mr * a
            ng = dg * inv + mg * a
            nb = db * inv + mb * a
        else:
            inv = 1.0 - a
            nr = dr * inv + r * a
            ng = dg * inv + g * a
            nb = db * inv + b * a
        buf[idx] = 0 if nr < 0 else (255 if nr > 255 else int(nr + 0.5))
        buf[idx + 1] = 0 if ng < 0 else (255 if ng > 255 else int(ng + 0.5))
        buf[idx + 2] = 0 if nb < 0 else (255 if nb > 255 else int(nb + 0.5))

    def clamp_box(self, x0, y0, x1, y1):
        ix0 = max(0, int(math.floor(x0)))
        iy0 = max(0, int(math.floor(y0)))
        ix1 = min(self.w - 1, int(math.ceil(x1)))
        iy1 = min(self.h - 1, int(math.ceil(y1)))
        return ix0, iy0, ix1, iy1

    def draw_rect(self, x0, y0, x1, y1, color, alpha=1.0, mode="normal"):
        ix0, iy0, ix1, iy1 = self.clamp_box(x0, y0, x1, y1)
        cr, cg, cb = color
        stride = self.stride
        for y in range(iy0, iy1 + 1):
            row = y * stride
            for x in range(ix0, ix1 + 1):
                self._blend_pixel(row + x * 3, cr, cg, cb, alpha, mode)

    def draw_ellipse(self, cx, cy, rx, ry, color, alpha=1.0, angle=0.0,
                     feather=1.2, mode="normal", shader=None):
        ca = math.cos(angle)
        sa = math.sin(angle)
        pad = feather + 2.0
        ex = math.sqrt((rx * ca) ** 2 + (ry * sa) ** 2) + pad
        ey = math.sqrt((rx * sa) ** 2 + (ry * ca) ** 2) + pad
        ix0, iy0, ix1, iy1 = self.clamp_box(cx - ex, cy - ey, cx + ex, cy + ey)
        stride = self.stride
        inv_f = 1.0 / max(feather, 0.25)
        for y in range(iy0, iy1 + 1):
            row = y * stride
            dy = y - cy
            for x in range(ix0, ix1 + 1):
                dx = x - cx
                lx = dx * ca + dy * sa
                ly = -dx * sa + dy * ca
                nx = lx / rx
                ny = ly / ry
                k2 = nx * nx + ny * ny
                if k2 > 1.45:
                    continue
                k = math.sqrt(k2)
                if k < 1e-6:
                    d = -min(rx, ry)
                else:
                    gx = nx / rx
                    gy = ny / ry
                    d = (k - 1.0) * (k / math.sqrt(gx * gx + gy * gy))
                cov = (0.5 - d) * inv_f
                if cov <= 0.0:
                    continue
                if cov > 1.0:
                    cov = 1.0
                if shader is not None:
                    r, g, b, sa_mul = shader(x, y, nx, ny, d)
                    self._blend_pixel(row + x * 3, r, g, b, cov * alpha * sa_mul, mode)
                else:
                    self._blend_pixel(row + x * 3, color[0], color[1], color[2], cov * alpha, mode)

    def draw_soft_ellipse(self, cx, cy, rx, ry, color, alpha=0.5, angle=0.0,
                          power=1.8, mode="normal"):
        ca = math.cos(angle)
        sa = math.sin(angle)
        ex = math.sqrt((rx * ca) ** 2 + (ry * sa) ** 2) + 2.0
        ey = math.sqrt((rx * sa) ** 2 + (ry * ca) ** 2) + 2.0
        ix0, iy0, ix1, iy1 = self.clamp_box(cx - ex, cy - ey, cx + ex, cy + ey)
        stride = self.stride
        cr, cg, cb = color
        for y in range(iy0, iy1 + 1):
            row = y * stride
            dy = y - cy
            for x in range(ix0, ix1 + 1):
                dx = x - cx
                lx = dx * ca + dy * sa
                ly = -dx * sa + dy * ca
                r2 = (lx / rx) ** 2 + (ly / ry) ** 2
                if r2 >= 1.0:
                    continue
                fall = (1.0 - r2) ** power
                self._blend_pixel(row + x * 3, cr, cg, cb, fall * alpha, mode)

    def draw_round_box(self, cx, cy, hx, hy, r, color, alpha=1.0,
                       feather=1.2, mode="normal", shader=None):
        pad = feather + 2.0
        ix0, iy0, ix1, iy1 = self.clamp_box(cx - hx - pad, cy - hy - pad, cx + hx + pad, cy + hy + pad)
        stride = self.stride
        inv_f = 1.0 / max(feather, 0.25)
        for y in range(iy0, iy1 + 1):
            row = y * stride
            for x in range(ix0, ix1 + 1):
                d = sdf_round_box(x, y, cx, cy, hx, hy, r)
                cov = (0.5 - d) * inv_f
                if cov <= 0.0:
                    continue
                if cov > 1.0:
                    cov = 1.0
                if shader is not None:
                    cr, cg, cb, sm = shader(x, y, d)
                    self._blend_pixel(row + x * 3, cr, cg, cb, cov * alpha * sm, mode)
                else:
                    self._blend_pixel(row + x * 3, color[0], color[1], color[2], cov * alpha, mode)

    def draw_polygon(self, poly, color, alpha=1.0, feather=1.2, mode="normal", shader=None):
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        pad = feather + 2.0
        ix0, iy0, ix1, iy1 = self.clamp_box(min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)
        stride = self.stride
        inv_f = 1.0 / max(feather, 0.25)
        for y in range(iy0, iy1 + 1):
            row = y * stride
            for x in range(ix0, ix1 + 1):
                d = point_in_poly_dist(x, y, poly)
                cov = (0.5 - d) * inv_f
                if cov <= 0.0:
                    continue
                if cov > 1.0:
                    cov = 1.0
                if shader is not None:
                    cr, cg, cb, sm = shader(x, y, d)
                    self._blend_pixel(row + x * 3, cr, cg, cb, cov * alpha * sm, mode)
                else:
                    self._blend_pixel(row + x * 3, color[0], color[1], color[2], cov * alpha, mode)

    def draw_capsule(self, ax, ay, bx, by, r, color, alpha=1.0,
                     feather=1.2, mode="normal", shader=None):
        pad = r + feather + 2.0
        ix0, iy0, ix1, iy1 = self.clamp_box(min(ax, bx) - pad, min(ay, by) - pad,
                                            max(ax, bx) + pad, max(ay, by) + pad)
        bax = bx - ax
        bay = by - ay
        denom = bax * bax + bay * bay
        stride = self.stride
        inv_f = 1.0 / max(feather, 0.25)
        for y in range(iy0, iy1 + 1):
            row = y * stride
            pay = y - ay
            for x in range(ix0, ix1 + 1):
                pax = x - ax
                h = clamp((pax * bax + pay * bay) / denom) if denom > 1e-8 else 0.0
                dx = pax - bax * h
                dy = pay - bay * h
                d = math.sqrt(dx * dx + dy * dy) - r
                cov = (0.5 - d) * inv_f
                if cov <= 0.0:
                    continue
                if cov > 1.0:
                    cov = 1.0
                if shader is not None:
                    cr, cg, cb, sm = shader(x, y, h, d, dx, dy)
                    self._blend_pixel(row + x * 3, cr, cg, cb, cov * alpha * sm, mode)
                else:
                    self._blend_pixel(row + x * 3, color[0], color[1], color[2], cov * alpha, mode)

    def draw_polyline(self, pts, width_fn, color_fn, alpha=1.0, feather=1.2,
                      mode="normal", soft=False):
        n = len(pts) - 1
        if n < 1:
            return
        max_r = 0.0
        for i in range(n + 1):
            max_r = max(max_r, width_fn(i / n))
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        pad = max_r + feather + 2.0
        ix0, iy0, ix1, iy1 = self.clamp_box(min(xs) - pad, min(ys) - pad,
                                            max(xs) + pad, max(ys) + pad)
        segs = []
        for i in range(n):
            ax, ay = pts[i]
            bx, by = pts[i + 1]
            bax = bx - ax
            bay = by - ay
            denom = bax * bax + bay * bay
            segs.append((ax, ay, bax, bay, denom, i / n, (i + 1) / n))
        stride = self.stride
        inv_f = 1.0 / max(feather, 0.25)
        for y in range(iy0, iy1 + 1):
            row = y * stride
            for x in range(ix0, ix1 + 1):
                best_ratio = 1e9
                best_d = 1e9
                best_t = 0.0
                best_nx = 0.0
                best_ny = 0.0
                for ax, ay, bax, bay, denom, t0, t1 in segs:
                    pax = x - ax
                    pay = y - ay
                    h = (pax * bax + pay * bay) / denom if denom > 1e-8 else 0.0
                    if h < 0.0:
                        h = 0.0
                    elif h > 1.0:
                        h = 1.0
                    dx = pax - bax * h
                    dy = pay - bay * h
                    dist = math.sqrt(dx * dx + dy * dy)
                    t = t0 + (t1 - t0) * h
                    rad = max(width_fn(t), 0.25)
                    d = dist - rad
                    if d < best_d:
                        best_d = d
                        best_ratio = dist / rad
                        best_t = t
                        if dist > 1e-5:
                            best_nx = dx / dist
                            best_ny = dy / dist
                        else:
                            best_nx = 0.0
                            best_ny = 0.0
                if soft:
                    if best_ratio >= 1.0:
                        continue
                    cov = (1.0 - best_ratio * best_ratio) ** 1.65
                else:
                    cov = (0.5 - best_d) * inv_f
                    if cov <= 0.0:
                        continue
                    if cov > 1.0:
                        cov = 1.0
                r, g, b, sm = color_fn(x, y, best_t, best_ratio, best_nx, best_ny)
                self._blend_pixel(row + x * 3, r, g, b, cov * alpha * sm, mode)


# ---------------------------------------------------------------------------
# Hand-rolled PNG Encoder (zlib + struct only)
# ---------------------------------------------------------------------------

def _png_chunk(chunk_type, data):
    return (
        struct.pack(">I", len(data))
        + chunk_type
        + data
        + struct.pack(">I", zlib.crc32(chunk_type + data) & 0xFFFFFFFF)
    )


def save_png_rgb(path, canvas):
    w, h = canvas.w, canvas.h
    stride = w * 3
    buf = canvas.buf
    raw = bytearray((stride + 1) * h)
    dst = 0
    for y in range(h):
        raw[dst] = 1  # Sub filter
        dst += 1
        src = y * stride
        row = buf[src:src + stride]
        raw[dst:dst + 3] = row[0:3]
        dst += 3
        for i in range(3, stride):
            raw[dst] = (row[i] - row[i - 3]) & 0xFF
            dst += 1
    compressed = zlib.compress(bytes(raw), level=9)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "wb") as f:
        f.write(png)
    return len(png)


# ---------------------------------------------------------------------------
# Scene Layers
# ---------------------------------------------------------------------------

def draw_background_wall_and_tiles(c):
    """Warm sunlit backsplash transitioning to deeper cool sage-teal behind croissant."""
    wall_bottom = 442
    tile_h = 56
    tile_w = 114
    stride = c.stride
    buf = c.buf

    for y in range(wall_bottom):
        ty = y / wall_bottom
        row = y * stride
        row_idx = y // tile_h
        gy = y % tile_h
        x_off = (tile_w // 2) if (row_idx % 2 == 1) else 0
        in_hgrout = (gy < 3)
        bevel_top = 1.0 if (3 <= gy < 7) else 0.0
        bevel_bot = 1.0 if (gy >= tile_h - 4) else 0.0
        for x in range(c.w):
            tx = x / c.w
            # Deeper cool slate-teal right side so the golden croissant pops HARD!
            warm = lerp_rgb((252, 232, 194), (66, 98, 106), smoothstep(0.16, 0.85, tx))
            vert = lerp_rgb(warm, (warm[0] * 0.78, warm[1] * 0.80, warm[2] * 0.84), ty * 0.65)
            d_win = math.sqrt(((x - 165.0) / 510.0) ** 2 + ((y - 160.0) / 400.0) ** 2)
            glow = max(0.0, 1.0 - d_win) ** 1.75
            r = vert[0] + glow * 48.0
            g = vert[1] + glow * 36.0
            b = vert[2] + glow * 10.0

            if x >= 278:
                col_idx = (x + x_off) // tile_w
                gx = (x + x_off) % tile_w
                in_vgrout = (gx < 3)
                tv = (hash2(col_idx * 7 + 3, row_idx * 13 + 5) - 0.5) * 16.0
                r += tv
                g += tv * 0.92
                b += tv * 0.82
                if in_hgrout or in_vgrout:
                    r = r * 0.62 + 20.0
                    g = g * 0.62 + 18.0
                    b = b * 0.60 + 16.0
                else:
                    if bevel_top or (3 <= gx < 6):
                        r += 15.0
                        g += 14.0
                        b += 12.0
                    elif bevel_bot or (gx >= tile_w - 4):
                        r -= 12.0
                        g -= 11.0
                        b -= 9.0
                    sheen = 0.5 + 0.5 * math.sin((gx / tile_w - gy / tile_h) * 2.4)
                    r += sheen * 5.0
                    g += sheen * 4.5
                    b += sheen * 3.2
            idx = row + x * 3
            buf[idx] = 0 if r < 0 else (255 if r > 255 else int(r))
            buf[idx + 1] = 0 if g < 0 else (255 if g > 255 else int(g))
            buf[idx + 2] = 0 if b < 0 else (255 if b > 255 else int(b))


def draw_window_and_herb(c):
    """Sunny morning kitchen window with cafe curtain drape and lush potted herb."""
    c.draw_rect(278, 0, 312, 386, (56, 42, 32), alpha=0.28, mode="multiply")
    # Outer wood casing
    c.draw_rect(0, 0, 290, 378, (238, 214, 178), alpha=1.0)
    c.draw_rect(264, 0, 290, 378, (198, 162, 122), alpha=1.0)
    c.draw_rect(0, 0, 290, 18, (214, 184, 146), alpha=1.0)

    # Morning sky gradient inside panes
    for y in range(20, 336):
        t = (y - 20) / 316.0
        sky = lerp_rgb((96, 182, 228), (255, 240, 198), t ** 0.88)
        c.draw_rect(0, y, 256, y, sky, alpha=1.0)

    # Layered garden foliage outside
    foliage = [
        (36, 300, 84, 68, (108, 164, 114)),
        (136, 318, 90, 58, (92, 148, 102)),
        (220, 286, 72, 72, (118, 174, 114)),
        (18, 232, 60, 50, (142, 194, 128)),
        (186, 232, 54, 46, (150, 200, 134)),
        (88, 266, 42, 36, (164, 212, 142)),
    ]
    for fx, fy, rx, ry, col in foliage:
        c.draw_ellipse(fx, fy, rx, ry, col, alpha=0.92, feather=3.5)
    # Soft clouds
    c.draw_soft_ellipse(88, 106, 94, 30, (255, 252, 236), alpha=0.76, power=1.5)
    c.draw_soft_ellipse(202, 82, 64, 24, (255, 250, 228), alpha=0.70, power=1.5)
    c.draw_soft_ellipse(130, 155, 190, 200, (255, 248, 210), alpha=0.30, mode="screen", power=1.6)

    # Inner mullions
    c.draw_rect(0, 156, 264, 176, (236, 216, 184), alpha=1.0)
    c.draw_rect(0, 171, 264, 176, (172, 138, 104), alpha=1.0)
    c.draw_rect(122, 0, 142, 342, (236, 216, 184), alpha=1.0)
    c.draw_rect(137, 0, 142, 342, (172, 138, 104), alpha=1.0)
    c.draw_rect(246, 0, 266, 342, (224, 198, 162), alpha=1.0)
    # Glass diagonal sheen
    c.draw_polygon([(10, 20), (62, 20), (14, 156), (0, 156)], (255, 255, 248), alpha=0.18, mode="screen")
    c.draw_polygon([(152, 20), (192, 20), (150, 156), (142, 156)], (255, 255, 248), alpha=0.14, mode="screen")

    # Soft breezy cream linen curtain gathered at far upper-left!
    curtain = [(0, 16), (92, 16), (52, 118), (38, 218), (0, 264)]
    c.draw_polygon(curtain, (252, 242, 222), alpha=0.82, feather=2.2,
                   shader=lambda x, y, d: (
                       252 - math.sin(x * 0.22 + y * 0.04) * 14.0,
                       240 - math.sin(x * 0.22 + y * 0.04) * 14.0,
                       218 - math.sin(x * 0.22 + y * 0.04) * 16.0, 1.0))

    # Warm windowsill ledge with subtle shadow
    c.draw_rect(0, 336, 304, 366, (248, 230, 200), alpha=1.0)
    c.draw_rect(0, 366, 304, 378, (178, 144, 106), alpha=1.0)
    c.draw_soft_ellipse(150, 392, 172, 24, (68, 48, 34), alpha=0.25, mode="multiply")

    # Terracotta herb pot with richer foliage
    px, py = 78, 326
    c.draw_soft_ellipse(px + 8, 344, 40, 9, (58, 38, 26), alpha=0.35, mode="multiply")
    pot_poly = [(px - 24, py - 32), (px + 24, py - 32), (px + 18, py + 14), (px - 18, py + 14)]
    c.draw_polygon(pot_poly, (192, 96, 56), feather=1.0, shader=lambda x, y, d: (
        lerp(228, 126, clamp((x - (px - 24)) / 48.0)),
        lerp(132, 56, clamp((x - (px - 24)) / 48.0)),
        lerp(80, 32, clamp((x - (px - 24)) / 48.0)), 1.0))
    c.draw_round_box(px, py - 34, 27, 7, 4, (204, 108, 66), shader=lambda x, y, d: (
        lerp(238, 138, clamp((x - (px - 27)) / 54.0)),
        lerp(144, 68, clamp((x - (px - 27)) / 54.0)),
        lerp(90, 40, clamp((x - (px - 27)) / 54.0)), 1.0))
    leaf_specs = [
        (-16, -54, 11, 20, -0.58, (72, 134, 58)),
        (16, -52, 11, 20, 0.62, (58, 114, 48)),
        (-4, -70, 12, 24, -0.14, (98, 162, 72)),
        (9, -62, 10, 21, 0.32, (82, 144, 64)),
        (-24, -42, 9, 14, -0.95, (90, 150, 66)),
        (24, -42, 9, 15, 0.92, (70, 126, 54)),
        (-1, -48, 10, 14, 0.05, (124, 184, 88)),
    ]
    for lx, ly, rx, ry, ang, col in leaf_specs:
        c.draw_ellipse(px + lx, py + ly, rx, ry, col, angle=ang, feather=1.0,
                       shader=lambda x, y, nx, ny, d, col=col: (
                           col[0] + (1.0 - ny) * 28.0 - nx * 16.0,
                           col[1] + (1.0 - ny) * 34.0 - nx * 14.0,
                           col[2] + (1.0 - ny) * 14.0 - nx * 10.0, 1.0))


def draw_back_shelf(c):
    """Warm oak wall shelf on upper-right with refined ceramic vessels (zero labels)."""
    c.draw_rect(646, 112, 1024, 138, (28, 36, 40), alpha=0.34, mode="multiply")

    # Left: tiny cream honey/sugar pot with cork lid & spoon hint
    c.draw_ellipse(748, 72, 26, 26, (226, 208, 178), feather=1.4,
                   shader=lambda x, y, nx, ny, d: (
                       242 - nx * 36 - ny * 18,
                       222 - nx * 34 - ny * 18,
                       190 - nx * 30 - ny * 16, 1.0))
    c.draw_round_box(748, 48, 19, 6, 3, (238, 222, 194), feather=1.0)
    c.draw_round_box(748, 38, 14, 6, 3, (172, 116, 68), feather=1.0)

    # Center: terracotta olive-oil bottle with slender neck, handle & dark cork
    c.draw_round_box(846, 68, 22, 28, 11, (186, 102, 76), feather=1.2,
                     shader=lambda x, y, d: (
                         lerp(222, 118, clamp((x - 824) / 44.0)),
                         lerp(132, 62, clamp((x - 824) / 44.0)),
                         lerp(100, 48, clamp((x - 824) / 44.0)), 1.0))
    c.draw_round_box(846, 34, 9, 14, 3, (176, 94, 68), feather=1.0)
    c.draw_round_box(846, 18, 8, 6, 2, (158, 116, 72), feather=1.0)
    hp = bezier_cubic((864, 48), (882, 48), (882, 76), (864, 76), 14)
    c.draw_polyline(hp, lambda t: 3.8, lambda x, y, t, r, nx, ny: (166, 88, 64, 1.0))

    # Right: stacked muted sage & cream ceramic bowls
    c.draw_ellipse(938, 80, 34, 18, (112, 144, 140), feather=1.2,
                   shader=lambda x, y, nx, ny, d: (
                       146 - nx * 30 - ny * 22,
                       178 - nx * 30 - ny * 22,
                       172 - nx * 26 - ny * 18, 1.0))
    c.draw_ellipse(938, 68, 30, 7, (220, 206, 182), feather=1.0)
    c.draw_ellipse(938, 60, 26, 13, (226, 210, 184), feather=1.1,
                   shader=lambda x, y, nx, ny, d: (
                       238 - nx * 28 - ny * 18,
                       222 - nx * 26 - ny * 18,
                       194 - nx * 24 - ny * 14, 1.0))
    c.draw_ellipse(938, 52, 24, 5, (192, 174, 148), feather=1.0)

    # Oak shelf plank with crisp lighting
    c.draw_rect(646, 94, 1024, 114, (148, 92, 50), alpha=1.0)
    c.draw_rect(646, 94, 1024, 99, (196, 138, 80), alpha=1.0)
    c.draw_rect(646, 110, 1024, 116, (92, 52, 26), alpha=1.0)
    # Brass brackets
    c.draw_capsule(714, 114, 714, 154, 4.5, (146, 110, 56))
    c.draw_ellipse(714, 154, 6.0, 4.5, (176, 136, 72))
    c.draw_capsule(966, 114, 966, 154, 4.5, (146, 110, 56))
    c.draw_ellipse(966, 154, 6.0, 4.5, (176, 136, 72))


def draw_countertop(c):
    """Warm honey-oak butcher-block counter with perspective planks & rich sunlight pool."""
    y_top = 438
    y_edge = 924
    stride = c.stride
    buf = c.buf
    vp_x = 460.0
    vp_y = 60.0

    c.draw_rect(0, 428, c.w, 438, (64, 42, 28), alpha=0.58, mode="multiply")

    plank_colors = [
        (206, 144, 82),
        (190, 128, 70),
        (214, 154, 92),
        (178, 116, 62),
        (200, 138, 78),
        (192, 130, 72),
        (212, 150, 88),
    ]

    for y in range(y_top, y_edge):
        ty = (y - y_top) / (y_edge - y_top)
        row = y * stride
        for x in range(c.w):
            px_persp = (x - vp_x) * (420.0 / (y - vp_y + 10.0)) + 480.0
            plank_id = int(math.floor(px_persp / 118.0))
            local_p = (px_persp % 118.0) / 118.0
            base = plank_colors[plank_id % len(plank_colors)]
            gn = math.sin(px_persp * 0.24 + math.sin(y * 0.025 + plank_id) * 2.2) * 0.5 + 0.5
            gn2 = value_noise(px_persp * 0.045, y * 0.012 + plank_id * 3.1)
            grain = (gn * 0.55 + gn2 * 0.45 - 0.5) * 20.0
            r = base[0] + grain
            g = base[1] + grain * 0.82
            b = base[2] + grain * 0.58

            if local_p < 0.022 or local_p > 0.978:
                r *= 0.60
                g *= 0.56
                b *= 0.52
            elif local_p < 0.045:
                r += 11.0
                g += 8.5
                b += 5.0

            joint_y = ((plank_id * 173 + 290) % 340) + y_top + 40
            if abs(y - joint_y) < 1.8:
                r *= 0.66
                g *= 0.62
                b *= 0.58

            dx = (x - 245.0) / 560.0
            dy = (y - 610.0) / 410.0
            sun = max(0.0, 1.0 - math.sqrt(dx * dx + dy * dy)) ** 1.4
            r += sun * 50.0
            g += sun * 36.0
            b += sun * 10.0

            ao = smoothstep(0.0, 0.14, ty)
            shade = 0.76 + 0.24 * ao
            right_shade = 1.0 - 0.22 * smoothstep(0.55, 1.0, x / c.w) * smoothstep(0.15, 1.0, ty)
            r *= shade * right_shade
            g *= shade * right_shade
            b *= shade * (right_shade + 0.03 * (1.0 - right_shade))

            idx = row + x * 3
            buf[idx] = 0 if r < 0 else (255 if r > 255 else int(r))
            buf[idx + 1] = 0 if g < 0 else (255 if g > 255 else int(g))
            buf[idx + 2] = 0 if b < 0 else (255 if b > 255 else int(b))

    c.draw_rect(0, 438, c.w, 442, (238, 198, 142), alpha=0.58, mode="screen")
    c.draw_rect(0, 918, c.w, 932, (244, 202, 138), alpha=0.70, mode="screen")
    for y in range(y_edge, c.h):
        ty = (y - y_edge) / (c.h - y_edge)
        row = y * stride
        for x in range(c.w):
            gn = math.sin(x * 0.03 + y * 0.18 + math.sin(x * 0.015) * 1.4) * 6.5
            sun = max(0.0, 1.0 - abs(x - 280.0) / 580.0) * 28.0
            r = lerp(142, 74, ty) + gn + sun
            g = lerp(86, 40, ty) + gn * 0.7 + sun * 0.7
            b = lerp(44, 22, ty) + gn * 0.4 + sun * 0.3
            idx = row + x * 3
            buf[idx] = 0 if r < 0 else (255 if r > 255 else int(r))
            buf[idx + 1] = 0 if g < 0 else (255 if g > 255 else int(g))
            buf[idx + 2] = 0 if b < 0 else (255 if b > 255 else int(b))


def draw_coffee_mug(c):
    """Deep teal ceramic mug with curved grounded base, glossy sheen & sunlit steam."""
    mx, my = 382, 404
    c.draw_soft_ellipse(mx + 46, my + 86, 88, 22, (52, 30, 16), alpha=0.46, mode="multiply")
    c.draw_soft_ellipse(mx + 6, my + 82, 66, 16, (40, 22, 12), alpha=0.46, mode="multiply")

    # Handle
    h_pts = bezier_cubic((mx - 54, my - 34), (mx - 108, my - 40), (mx - 110, my + 48), (mx - 50, my + 40), 22)
    c.draw_polyline(h_pts, lambda t: 10.5, lambda x, y, t, r, nx, ny: (
        lerp(82, 20, smoothstep(-0.6, 0.8, nx + ny * 0.5)),
        lerp(160, 68, smoothstep(-0.6, 0.8, nx + ny * 0.5)),
        lerp(186, 92, smoothstep(-0.6, 0.8, nx + ny * 0.5)), 1.0))

    # Rounded unglazed cream stoneware base ellipse (fixes flat bottom!)
    c.draw_ellipse(mx, my + 72, 60, 16, (218, 198, 170), feather=1.1,
                   shader=lambda x, y, nx, ny, d: (
                       236 - nx * 42 - ny * 18,
                       214 - nx * 40 - ny * 18,
                       184 - nx * 36 - ny * 14, 1.0))

    # Ceramic cylinder body
    def mug_shader(x, y, d):
        u = clamp((x - (mx - 62)) / 124.0)
        v = clamp((y - (my - 70)) / 146.0)
        lit = math.sin(clamp(u * 1.15, 0.0, 1.0) * math.pi)
        r = lerp(22, 56, lit) + (1.0 - v) * 14.0
        g = lerp(70, 148, lit) + (1.0 - v) * 20.0
        b = lerp(92, 176, lit) + (1.0 - v) * 22.0
        if 0.13 < u < 0.25:
            sp = 1.0 - abs(u - 0.19) / 0.06
            r = lerp(r, 236, sp * 0.74)
            g = lerp(g, 246, sp * 0.74)
            b = lerp(b, 248, sp * 0.74)
        if u > 0.72:
            sh = smoothstep(0.72, 1.0, u)
            r *= 1.0 - sh * 0.38
            g *= 1.0 - sh * 0.34
            b *= 1.0 - sh * 0.28
        return r, g, b, 1.0

    c.draw_round_box(mx, my - 2, 62, 68, 12, (36, 114, 138), shader=mug_shader)
    # Soft curved lower glaze transition over the stoneware base
    c.draw_ellipse(mx, my + 60, 62, 14, (40, 118, 142), feather=1.0,
                   shader=lambda x, y, nx, ny, d: (
                       lerp(56, 22, clamp(nx * 0.5 + 0.5)),
                       lerp(144, 68, clamp(nx * 0.5 + 0.5)),
                       lerp(170, 90, clamp(nx * 0.5 + 0.5)), 1.0))
    # Mug top rim ellipse
    c.draw_ellipse(mx, my - 66, 62, 18, (238, 224, 198), feather=1.1,
                   shader=lambda x, y, nx, ny, d: (
                       246 - nx * 24 + ny * 10,
                       232 - nx * 24 + ny * 10,
                       206 - nx * 22 + ny * 8, 1.0))
    # Rich espresso interior meniscus
    c.draw_ellipse(mx, my - 65, 53, 13, (66, 34, 18), feather=1.0,
                   shader=lambda x, y, nx, ny, d: (
                       lerp(94, 40, clamp(ny * 0.5 + 0.5)),
                       lerp(52, 18, clamp(ny * 0.5 + 0.5)),
                       lerp(28, 10, clamp(ny * 0.5 + 0.5)), 1.0))
    c.draw_ellipse(mx - 10, my - 69, 28, 5.0, (206, 160, 106), alpha=0.64, feather=1.8)

    # Stronger glowing translucent steam wisps catching morning sunbeams!
    steam_paths = [
        [(mx - 20, my - 82), (mx - 48, my - 142), (mx + 6, my - 198), (mx - 18, my - 270)],
        [(mx + 6, my - 84), (mx + 38, my - 150), (mx - 12, my - 216), (mx + 26, my - 296)],
        [(mx + 28, my - 80), (mx + 60, my - 132), (mx + 24, my - 188), (mx + 56, my - 242)],
    ]
    for pts_raw, w0, al in zip(steam_paths, [12.5, 16.5, 10.5], [0.46, 0.50, 0.36]):
        pts = bezier_cubic(*pts_raw, 30)
        c.draw_polyline(
            pts,
            lambda t, w0=w0: w0 * (0.45 + 1.2 * math.sin(t * math.pi * 0.90)),
            lambda x, y, t, r, nx, ny: (255, 248, 232, (1.0 - t * 0.72) * (0.55 + 0.45 * smoothstep(0.0, 0.16, t))),
            alpha=al,
            mode="screen",
            soft=True,
        )


def draw_jam_jar(c):
    """Glossy ruby strawberry jam jar with smooth elliptical seeds & red gingham bonnet."""
    jx, jy = 842, 344
    c.draw_soft_ellipse(jx + 28, jy + 108, 92, 24, (52, 26, 14), alpha=0.46, mode="multiply")

    def glass_shader(x, y, d):
        u = clamp((x - (jx - 68)) / 136.0)
        v = clamp((y - (jy - 82)) / 192.0)
        if v < 0.18:
            lit = lerp(230, 162, u)
            return lit, lit - 4, lit - 8, 0.78
        core = math.exp(-((u - 0.30) / 0.28) ** 2 - ((v - 0.52) / 0.38) ** 2)
        r = lerp(176, 86, smoothstep(0.35, 1.0, u)) + core * 72.0
        g = lerp(22, 8, smoothstep(0.35, 1.0, u)) + core * 34.0
        b = lerp(36, 16, smoothstep(0.35, 1.0, u)) + core * 28.0
        if u < 0.08 or u > 0.92:
            r = lerp(r, 242, 0.35)
            g = lerp(g, 224, 0.35)
            b = lerp(b, 212, 0.35)
        if v > 0.90:
            r = lerp(r, 226, 0.42)
            g = lerp(g, 194, 0.42)
            b = lerp(b, 186, 0.42)
        return r, g, b, 1.0

    c.draw_round_box(jx, jy + 14, 68, 94, 24, (176, 26, 40), shader=glass_shader)

    # Smooth tiny elliptical golden-cream strawberry seeds (NO blocky squares!)
    rng = random.Random(202)
    for _ in range(34):
        sx = jx + rng.uniform(-50, 50)
        sy = jy + rng.uniform(-24, 88)
        ang = rng.uniform(0, math.pi)
        c.draw_ellipse(sx, sy, 2.2, 1.3, (246, 206, 134), alpha=rng.uniform(0.55, 0.85), angle=ang, feather=0.6)

    # Subtle rounded jam meniscus & rich window reflections
    c.draw_ellipse(jx, jy - 44, 62, 10, (242, 92, 92), alpha=0.52, feather=1.8)
    c.draw_capsule(jx - 44, jy - 32, jx - 44, jy + 64, 7.5, (255, 242, 232), alpha=0.56, feather=2.2, mode="screen")
    c.draw_capsule(jx - 28, jy - 20, jx - 28, jy + 16, 3.2, (255, 248, 240), alpha=0.46, feather=1.4, mode="screen")
    c.draw_capsule(jx + 52, jy - 18, jx + 52, jy + 58, 3.5, (255, 192, 160), alpha=0.36, feather=1.6, mode="screen")

    # Plump red-and-cream gingham cloth bonnet over the lid
    def gingham_shader(x, y, d):
        u = clamp((x - (jx - 74)) / 148.0)
        gx = (int(x - jx + 120) // 13) % 2
        gy = (int(y - jy + 180) // 13) % 2
        if gx and gy:
            base = (168, 26, 36)
        elif gx or gy:
            base = (218, 86, 84)
        else:
            base = (250, 238, 216)
        fold = math.sin((x - jx) * 0.24) * 14.0
        sh = 1.0 - 0.28 * smoothstep(0.45, 1.0, u)
        return (base[0] + fold) * sh, (base[1] + fold * 0.7) * sh, (base[2] + fold * 0.6) * sh, 1.0

    bonnet_poly = [
        (jx - 56, jy - 102), (jx + 56, jy - 102),
        (jx + 60, jy - 68), (jx + 75, jy - 44),
        (jx + 58, jy - 36), (jx + 42, jy - 46),
        (jx + 20, jy - 34), (jx, jy - 44),
        (jx - 22, jy - 34), (jx - 44, jy - 46),
        (jx - 62, jy - 35), (jx - 76, jy - 46),
        (jx - 60, jy - 68),
    ]
    c.draw_polygon(bonnet_poly, (220, 62, 62), feather=1.0, shader=gingham_shader)
    c.draw_ellipse(jx, jy - 101, 56, 15, (238, 192, 182), feather=1.0,
                   shader=lambda x, y, nx, ny, d: gingham_shader(x, y, d))
    c.draw_capsule(jx - 56, jy - 66, jx + 56, jy - 66, 4.5, (196, 148, 86),
                   shader=lambda x, y, h, d, dx, dy: (
                       222 - abs(dy) * 14 + (14 if math.sin(x * 0.9) > 0 else -12),
                       176 - abs(dy) * 12 + (10 if math.sin(x * 0.9) > 0 else -10),
                       108 - abs(dy) * 10, 1.0))
    c.draw_ellipse(jx - 16, jy - 62, 15, 8, (206, 158, 92), angle=-0.35, feather=1.0)
    c.draw_ellipse(jx + 16, jy - 62, 15, 8, (186, 138, 76), angle=0.35, feather=1.0)
    c.draw_ellipse(jx, jy - 65, 6.5, 6.5, (222, 174, 108), feather=1.0)


def draw_gingham_towel_and_plate(c):
    """Folded red gingham towel with soft hem, bakery plate, jam smear & butter knife."""
    towel_poly = [
        (652, 496), (1024, 480), (1024, 846), (694, 826), (628, 718),
    ]
    c.draw_polygon([(p[0] + 6, p[1] + 10) for p in towel_poly], (48, 26, 12), alpha=0.34, feather=5.5, mode="multiply")

    def towel_shader(x, y, d):
        u = x - 640.0 + (y - 500.0) * 0.24
        v = y - 485.0 - (x - 640.0) * 0.08
        gx = (int(u) // 22) % 2
        gy = (int(v) // 22) % 2
        if gx and gy:
            base = (162, 30, 36)
        elif gx or gy:
            base = (210, 82, 78)
        else:
            base = (244, 228, 200)
        wave = math.sin(u * 0.032 + v * 0.015) * 14.0
        sh = lerp(1.0, 0.72, clamp((y - 500.0) / 340.0))
        return (base[0] + wave) * sh, (base[1] + wave * 0.7) * sh, (base[2] + wave * 0.6) * sh, 1.0

    c.draw_polygon(towel_poly, (230, 120, 110), feather=1.6, shader=towel_shader)
    # Subtle stitched cream hem line along the front towel edge
    c.draw_capsule(696, 816, 1020, 836, 1.4, (252, 240, 216), alpha=0.58)
    c.draw_capsule(634, 716, 696, 816, 1.4, (252, 240, 216), alpha=0.52)

    # Cream rimmed bakery plate
    px, py = 892, 628
    c.draw_soft_ellipse(px + 12, py + 20, 204, 110, (56, 30, 14), alpha=0.46, mode="multiply")
    c.draw_ellipse(px, py + 5, 198, 104, (194, 178, 154), feather=1.3)
    c.draw_ellipse(px, py, 196, 100, (246, 236, 216), feather=1.3,
                   shader=lambda x, y, nx, ny, d: (
                       250 - nx * 18 - ny * 18,
                       240 - nx * 18 - ny * 18,
                       220 - nx * 16 - ny * 14, 1.0))
    c.draw_ellipse(px, py, 172, 86, (44, 96, 134), alpha=0.76, feather=1.2)
    c.draw_ellipse(px, py, 164, 81, (244, 234, 214), feather=1.2)
    c.draw_ellipse(px, py + 3, 136, 64, (220, 206, 182), feather=3.5,
                   shader=lambda x, y, nx, ny, d: (
                       228 + ny * 18,
                       214 + ny * 18,
                       190 + ny * 16, 1.0))

    # Glistening ruby strawberry jam dollop on the lower-left plate rim! (extra charm)
    c.draw_soft_ellipse(786, 686, 28, 12, (124, 14, 24), alpha=0.42, angle=0.18, mode="multiply")
    c.draw_ellipse(786, 685, 22, 10, (176, 24, 38), angle=0.18, feather=1.8,
                   shader=lambda x, y, nx, ny, d: (
                       lerp(222, 132, clamp(ny * 0.6 + 0.5)),
                       lerp(36, 12, clamp(ny * 0.6 + 0.5)),
                       lerp(48, 22, clamp(ny * 0.6 + 0.5)), 1.0))
    c.draw_ellipse(779, 682, 5.5, 1.9, (255, 228, 224), alpha=0.58, angle=0.16, feather=1.0)

    # Refined butter knife with rounded blade tip & riveted wood handle
    c.draw_soft_ellipse(928, 796, 98, 9, (52, 24, 12), alpha=0.36, angle=0.14, mode="multiply")
    k_blade = bezier_quad((826, 774), (878, 782), (918, 788), 10)
    c.draw_polyline(k_blade, lambda t: 8.5 + 3.0 * math.sin(t * math.pi),
                    lambda x, y, t, r, nx, ny: (218 + ny * 30, 224 + ny * 30, 232 + ny * 30, 1.0))
    k_handle = bezier_quad((914, 788), (966, 796), (1016, 804), 10)
    c.draw_polyline(k_handle, lambda t: 10.5 + 1.5 * t,
                    lambda x, y, t, r, nx, ny: (138 - ny * 28, 82 - ny * 20, 44 - ny * 12, 1.0))
    # Tiny brass rivets on handle
    for rx, ry in ((938, 792), (976, 798)):
        c.draw_ellipse(rx, ry, 2.8, 2.8, (226, 188, 108), feather=0.6)


def draw_flour_and_tracks(c):
    """Organic flour dusting, skid grooves, and tiny paw prints under the hamster."""
    rng = random.Random(42)
    puffs = [
        (165, 815, 168, 66, 0.34),
        (285, 822, 134, 52, 0.30),
        (108, 795, 114, 48, 0.26),
        (368, 798, 94, 36, 0.20),
        (232, 858, 152, 40, 0.24),
    ]
    for cx, cy, rx, ry, al in puffs:
        c.draw_soft_ellipse(cx, cy, rx, ry, (255, 246, 228), alpha=al, power=1.7)

    for _ in range(215):
        fx = rng.gauss(225, 94)
        fy = rng.gauss(820, 32)
        if 15 < fx < 520 and 720 < fy < 915:
            rad = rng.uniform(1.0, 3.0)
            c.draw_ellipse(fx, fy, rad, rad * rng.uniform(0.5, 0.9),
                           (255, 248, 234), alpha=rng.uniform(0.18, 0.48), feather=1.0)

    # Skid grooves swept forward toward croissant
    for y_off, alpha in ((0, 0.34), (24, 0.26)):
        pts = bezier_quad((396, 780 + y_off), (308, 818 + y_off), (222, 840 + y_off), 18)
        c.draw_polyline(pts, lambda t: 3.5 + t * 1.5, lambda x, y, t, r, nx, ny: (146, 98, 56, 1.0),
                        alpha=alpha, mode="multiply", soft=True)

    # Crisp four-toed paw prints
    prints = [(352, 812), (318, 834), (274, 824), (230, 852)]
    for ppx, ppy in prints:
        c.draw_ellipse(ppx, ppy, 8.5, 5.5, (148, 96, 52), alpha=0.44, angle=-0.25, mode="multiply", feather=1.4)
        for tx, ty in ((-9, -6), (-3, -8.5), (4, -8), (9, -4)):
            c.draw_ellipse(ppx + tx, ppy + ty, 3.0, 2.3, (148, 96, 52), alpha=0.42, mode="multiply", feather=1.0)


def _croissant_segment_poly(cx, cy, w_top, w_bot, h, tilt, curve_bulge):
    """Builds a sculpted curved tapered croissant pastry shell polygon."""
    pts = []
    # Top arching ridge (left to right)
    n = 10
    for i in range(n + 1):
        t = i / n
        lx = lerp(-w_top, w_top, t)
        ly = -h * 0.56 - curve_bulge * math.sin(t * math.pi)
        pts.append((lx, ly))
    # Right tucked rounded flank
    for i in range(1, 5):
        t = i / 4.0
        a = lerp(-0.5, 0.85, t)
        lx = lerp(w_top, w_bot, t) + math.cos(a) * (w_top * 0.16)
        ly = lerp(-h * 0.52, h * 0.46, t)
        pts.append((lx, ly))
    # Bottom plump crescent belly
    for i in range(n, -1, -1):
        t = i / n
        lx = lerp(-w_bot, w_bot, t)
        ly = h * 0.48 + curve_bulge * 0.45 * math.sin(t * math.pi)
        pts.append((lx, ly))
    # Left tucked rounded flank
    for i in range(3, 0, -1):
        t = i / 4.0
        a = lerp(-0.5, 0.85, t)
        lx = lerp(-w_top, -w_bot, t) - math.cos(a) * (w_top * 0.16)
        ly = lerp(-h * 0.52, h * 0.46, t)
        pts.append((lx, ly))

    ca = math.cos(tilt)
    sa = math.sin(tilt)
    return [(cx + lx * ca - ly * sa, cy + lx * sa + ly * ca) for lx, ly in pts]


def draw_giant_croissant(c):
    """
    STAGE 2 OVERHAUL: sculpted, unmistakable French bakery croissant!
    True curved crescent made of 7 overlapping laminated tapered shells with
    crisp caramelized tuck creases, flaky edges, and golden butter sheen.
    """
    # Deep grounded shadows across counter and plate
    c.draw_soft_ellipse(672, 704, 305, 82, (52, 24, 8), alpha=0.56, angle=-0.11, mode="multiply", power=1.9)
    c.draw_soft_ellipse(636, 728, 248, 54, (36, 14, 4), alpha=0.52, angle=-0.13, mode="multiply", power=2.1)
    c.draw_soft_ellipse(438, 692, 82, 32, (36, 16, 6), alpha=0.50, angle=0.16, mode="multiply", power=2.0)

    # Comic drag/slide scuff streaks sweeping behind the sliding croissant
    for dy_s, x0, x1 in ((-8, 672, 875), (14, 708, 924), (36, 646, 836)):
        pts = bezier_quad((x0, 742 + dy_s), ((x0 + x1) * 0.5, 732 + dy_s), (x1, 708 + dy_s), 14)
        c.draw_polyline(pts, lambda t: 2.4 + (1.0 - t) * 2.2,
                        lambda x, y, t, r, nx, ny: (255, 242, 206, 1.0 - t),
                        alpha=0.44, mode="screen", soft=True)

    # 7 sculpted crescent shells: outer pointed horns first -> towering center belly last!
    # (cx, cy, w_top, w_bot, h, tilt, bulge, roast)
    shells = [
        # Right curved pointed horn resting onto the plate
        (952, 628, 30, 22, 46, 1.02, 16, 0.36),
        (916, 586, 56, 44, 82, 0.80, 24, 0.22),
        (856, 536, 84, 68, 128, 0.54, 34, 0.12),
        # Left curved pointed horn dipping heavy to the counter
        (410, 668, 32, 22, 48, -0.94, 16, 0.38),
        (456, 616, 62, 48, 88, -0.68, 26, 0.24),
        (518, 560, 90, 72, 138, -0.38, 36, 0.13),
        # Broad plump shoulder rolls
        (780, 496, 108, 90, 178, 0.28, 46, 0.05),
        (596, 514, 114, 96, 186, -0.14, 48, 0.03),
        # Towering laminated hero center roll!
        (686, 488, 126, 106, 204, 0.06, 54, -0.04),
    ]

    for idx, (cx, cy, wt, wb, h, tilt, bulge, roast) in enumerate(shells):
        poly = _croissant_segment_poly(cx, cy, wt, wb, h, tilt, bulge)
        # Crisp tucked dark caramelized crease shadow under each overlapping lip!
        sh_poly = [(p[0] + (5 if cx >= 686 else -4), p[1] + 9) for p in poly]
        c.draw_polygon(sh_poly, (66, 24, 4), alpha=0.64, feather=3.5, mode="multiply")

        ca = math.cos(tilt)
        sa = math.sin(tilt)
        def shell_shader(x, y, d, cx=cx, cy=cy, wt=wt, h=h, ca=ca, sa=sa, roast=roast):
            dx = x - cx
            dy = y - cy
            lx = dx * ca + dy * sa
            ly = -dx * sa + dy * ca
            nx = lx / max(wt, 1.0)
            ny = ly / max(h * 0.65, 1.0)
            # Strong crisp directional lighting from sunlit upper-left window
            lit = clamp(0.56 - nx * 0.36 - ny * 0.60)
            # Subtle flaky laminated striations curving across the dough roll
            lam = math.sin(ny * 7.5 + nx * 1.6) * 0.065
            n = fbm2(x * 0.055, y * 0.055, octaves=2) - 0.5
            t = clamp(lit + lam + n * 0.14 - roast * 0.52)
            # Rich French bakery golden-amber-chestnut palette
            if t < 0.28:
                col = lerp_rgb((96, 36, 6), (172, 82, 14), t / 0.28)
            elif t < 0.66:
                col = lerp_rgb((172, 82, 14), (234, 152, 38), (t - 0.28) / 0.38)
            else:
                col = lerp_rgb((234, 152, 38), (255, 228, 128), (t - 0.66) / 0.34)
            # Crisp dark toasted rim edge where laminated shell tucks under!
            edge_ao = smoothstep(-10.0, 0.0, d) * (0.42 if ny > -0.1 else 0.20)
            r = col[0] * (1.0 - edge_ao)
            g = col[1] * (1.0 - edge_ao * 1.06)
            b = col[2] * (1.0 - edge_ao * 1.12)
            # Butter-gloss warm specular sheen across upper rolled ridge
            sp = math.exp(-((nx + 0.26) / 0.34) ** 2 - ((ny + 0.44) / 0.24) ** 2)
            r += sp * 42.0
            g += sp * 34.0
            b += sp * 14.0
            return r, g, b, 1.0

        c.draw_polygon(poly, (220, 134, 34), feather=1.4, shader=shell_shader)

        # Crisp toasted crescent seam highlight along the lip edge (NOT floating ovals!)
        if idx in (1, 2, 4, 5, 6, 7, 8):
            p0 = (cx - wt * 0.72 * ca + h * 0.22 * sa, cy - wt * 0.72 * sa - h * 0.22 * ca)
            p1 = (cx + h * 0.56 * sa, cy - h * 0.56 * ca - bulge * 0.32)
            p2 = (cx + wt * 0.70 * ca + h * 0.14 * sa, cy + wt * 0.70 * sa - h * 0.14 * ca)
            lip_pts = bezier_quad(p0, p1, p2, 18)
            c.draw_polyline(lip_pts, lambda t: 2.2 + 2.8 * math.sin(t * math.pi),
                            lambda x, y, t, r, nx, ny: (255, 232, 148, 0.58 * math.sin(t * math.pi)),
                            alpha=0.56, mode="screen", soft=True)

    # Extra crisp golden window rim highlight along top-left arch
    rim_pts = bezier_cubic((452, 578), (528, 396), (678, 326), (812, 384), 28)
    c.draw_polyline(rim_pts, lambda t: 6.5 * math.sin(t * math.pi) + 1.5,
                    lambda x, y, t, r, nx, ny: (255, 244, 182, 0.68),
                    alpha=0.54, mode="screen", soft=True)


def _jagged_flake(cx, cy, size, rng):
    n = rng.randint(5, 7)
    ang0 = rng.uniform(0, math.pi)
    pts = []
    for i in range(n):
        a = ang0 + (i / n) * math.tau + rng.uniform(-0.22, 0.22)
        rad = size * rng.uniform(0.55, 1.18)
        pts.append((cx + math.cos(a) * rad, cy + math.sin(a) * rad * rng.uniform(0.45, 0.82)))
    return pts


def draw_crumb_trail(c):
    """Angular flaky pastry shards & golden crumbs sweeping behind the sliding croissant."""
    rng = random.Random(101)
    # Foreground chunky irregular flaky shards
    shards = [
        (522, 728, 17), (576, 756, 21), (636, 770, 15),
        (694, 744, 19), (766, 764, 23), (826, 726, 17),
        (486, 704, 13), (748, 706, 14), (882, 694, 16),
        (600, 796, 16), (668, 816, 12), (452, 738, 11),
    ]
    for cx, cy, sz in shards:
        poly = _jagged_flake(cx, cy, sz, rng)
        sh_poly = [(p[0] + 3, p[1] + 5) for p in poly]
        c.draw_polygon(sh_poly, (52, 22, 6), alpha=0.45, feather=2.0, mode="multiply")
        c.draw_polygon(poly, (232, 152, 46), feather=0.9,
                       shader=lambda x, y, d, cx=cx, cy=cy, sz=sz: (
                           lerp(255, 142, clamp((y - (cy - sz * 0.6)) / (sz * 1.2))),
                           lerp(212, 72, clamp((y - (cy - sz * 0.6)) / (sz * 1.2))),
                           lerp(106, 18, clamp((y - (cy - sz * 0.6)) / (sz * 1.2))), 1.0))

    # Medium & fine angular flakes trailing behind
    for _ in range(95):
        t = rng.random()
        bx = lerp(418, 960, t)
        by = lerp(708, 768, t) + rng.gauss(0, 32)
        sz = rng.uniform(2.8, 7.6)
        poly = _jagged_flake(bx, by, sz, rng)
        col = rng.choice([(246, 186, 68), (224, 140, 36), (186, 98, 22), (254, 218, 112)])
        c.draw_polygon([(p[0] + 1.5, p[1] + 2.5) for p in poly], (52, 22, 6), alpha=0.28, mode="multiply")
        c.draw_polygon(poly, col, feather=0.8)

    # Airborne golden flakes popping off the sliding belly
    for ax, ay, sz in ((504, 666, 7.5), (548, 684, 5.5), (464, 686, 6.2), (794, 678, 7.5), (838, 658, 5.5)):
        c.draw_polygon(_jagged_flake(ax, ay, sz, rng), (252, 208, 98), feather=0.8)


def _barber_stripe(pos, scale=0.38):
    s = math.sin(pos * scale)
    return s > 0.28


def _twine_shader_capsule(x, y, h, d, dx, dy):
    # Diagonal stripe wrapping cleanly ACROSS the taut cable!
    is_red = _barber_stripe(h * 115.0 + (dx + dy) * 0.28, scale=0.52)
    lit = clamp(0.68 - (dy * 0.09 + dx * 0.03))
    if is_red:
        return lerp(132, 226, lit), lerp(26, 54, lit), lerp(24, 48, lit), 1.0
    return lerp(168, 246, lit), lerp(128, 210, lit), lerp(78, 148, lit), 1.0


def draw_rescue_rope(c):
    """Twine wrapped cleanly around the croissant's waist over the top crest & under the belly."""
    # Back-to-front snug harness loops wrapping OVER the upper silhouette crest!
    loop1 = bezier_cubic((574, 384), (492, 442), (476, 602), (534, 658), 34)
    loop2 = bezier_cubic((592, 376), (512, 434), (496, 594), (552, 650), 34)
    for lp, off in ((loop1, 0.0), (loop2, 1.4)):
        c.draw_polyline(lp, lambda t: 8.8, lambda x, y, t, r, nx, ny: (58, 22, 6, 1.0),
                        alpha=0.56, mode="multiply", soft=True)
        c.draw_polyline(lp, lambda t: 6.0, lambda x, y, t, r, nx, ny, off=off: (
            (218, 46, 40, 1.0) if math.sin(t * 58.0 + off) > 0.26 else (240, 200, 136, 1.0)))

    # Soft cast shadow of the taut cable on the wood counter
    c.draw_capsule(512, 664, 248, 748, 5.5, (52, 26, 10), alpha=0.22, feather=4.5, mode="multiply")

    # TAUT main pulling cable with crisp cross-wrapped barber stripes!
    knot_x, knot_y = 492, 604
    grip_x, grip_y = 248, 686
    c.draw_capsule(knot_x, knot_y, grip_x, grip_y, 6.2, (228, 186, 120), feather=1.0, shader=_twine_shader_capsule)

    # Cute tiny curly dangling rope tail ends fluttering from the knot
    tail1 = bezier_quad((knot_x, knot_y + 4), (knot_x + 18, knot_y + 26), (knot_x + 8, knot_y + 42), 14)
    tail2 = bezier_quad((knot_x + 4, knot_y + 2), (knot_x + 28, knot_y + 12), (knot_x + 36, knot_y + 26), 14)
    for tl in (tail1, tail2):
        c.draw_polyline(tl, lambda t: 3.6 * (1.0 - t * 0.25), lambda x, y, t, r, nx, ny: (
            (214, 46, 40, 1.0) if math.sin(t * 18.0) > 0.26 else (242, 204, 140, 1.0)))

    # Chunky cinched knot
    c.draw_ellipse(knot_x + 2, knot_y + 4, 14, 12, (60, 24, 6), alpha=0.48, mode="multiply", feather=2.2)
    c.draw_ellipse(knot_x, knot_y, 12.5, 10.5, (224, 178, 112), feather=1.0,
                   shader=lambda x, y, nx, ny, d: (
                       236 - nx * 40 - ny * 46,
                       188 - nx * 36 - ny * 40 if math.sin((nx + ny) * 6.0) < 0.35 else 52,
                       120 - nx * 28 - ny * 32 if math.sin((nx + ny) * 6.0) < 0.35 else 44, 1.0))

    # Crisp tension vibration arcs along the taut cable
    shiver_1 = bezier_quad((326, 642), (372, 626), (416, 614), 12)
    shiver_2 = bezier_quad((338, 676), (384, 660), (428, 646), 12)
    c.draw_polyline(shiver_1, lambda t: 2.3 * math.sin(t * math.pi) + 0.5,
                    lambda x, y, t, r, nx, ny: (255, 248, 224, 0.78), alpha=0.76, mode="screen", soft=True)
    c.draw_polyline(shiver_2, lambda t: 2.1 * math.sin(t * math.pi) + 0.4,
                    lambda x, y, t, r, nx, ny: (255, 248, 224, 0.70), alpha=0.68, mode="screen", soft=True)


def draw_determined_hamster(c):
    """
    Polished Stage-2 Syrian hamster: attached cotton tail, seamless hip/leg blend,
    body-hugging twine chest harness, puffed cheeks, furrowed brows & flying sweat!
    """
    c.draw_soft_ellipse(186, 846, 128, 30, (56, 28, 12), alpha=0.48, mode="multiply", power=1.9)
    c.draw_soft_ellipse(274, 838, 42, 16, (48, 24, 10), alpha=0.46, mode="multiply", power=2.0)

    # Kicked-up flour dust puffs at skidding heels
    for dx, dy, rx, ry, al in ((286, 832, 28, 16, 0.66), (314, 822, 20, 13, 0.50),
                               (254, 846, 22, 12, 0.44), (328, 808, 13, 9, 0.36)):
        c.draw_soft_ellipse(dx, dy, rx, ry, (255, 246, 226), alpha=al, power=1.5)

    def fur_shader(base_col, dark_col, light_col):
        def _sh(x, y, nx, ny, d):
            lit = clamp(0.56 - nx * 0.46 - ny * 0.48)
            fn = (value_noise(x * 0.22, y * 0.22) - 0.5) * 0.14
            t = clamp(lit + fn)
            if t < 0.45:
                col = lerp_rgb(dark_col, base_col, t / 0.45)
            else:
                col = lerp_rgb(base_col, light_col, (t - 0.45) / 0.55)
            edge = smoothstep(0.68, 1.0, math.sqrt(nx * nx + ny * ny))
            rim = edge * clamp(-nx * 0.7 - ny * 0.7) * 0.46
            return col[0] + rim * 66, col[1] + rim * 58, col[2] + rim * 36, 1.0
        return _sh

    cinn_base = (214, 128, 54)
    cinn_dark = (126, 60, 22)
    cinn_light = (246, 184, 108)
    cream_base = (250, 232, 202)
    cream_dark = (206, 174, 136)
    cream_light = (255, 248, 234)
    pink_base = (238, 162, 160)
    pink_dark = (176, 98, 98)
    pink_light = (255, 204, 198)

    # Attached cute fluffy cotton tail tucked snugly into the rump!
    c.draw_ellipse(122, 808, 16, 15, cream_base, feather=1.6,
                   shader=fur_shader(cream_base, cream_dark, cream_light))

    # Back hind leg (far side)
    c.draw_capsule(186, 788, 256, 822, 15, cinn_dark, feather=1.2)
    c.draw_ellipse(264, 830, 18, 9, pink_dark, angle=0.22, feather=1.0)

    # Far arm gripping taut twine
    c.draw_capsule(182, 706, 252, 686, 12, cinn_dark, feather=1.0)

    # Plump pear-shaped body tilted heroically backward
    body_cx, body_cy = 166, 756
    c.draw_ellipse(body_cx, body_cy, 62, 78, cinn_base, angle=-0.52, feather=1.4,
                   shader=fur_shader(cinn_base, cinn_dark, cinn_light))
    c.draw_ellipse(body_cx - 28, body_cy - 6, 22, 54, cinn_dark, alpha=0.38, angle=-0.52, feather=8.0)

    # Soft cream belly
    c.draw_ellipse(body_cx + 22, body_cy + 12, 42, 58, cream_base, angle=-0.48, feather=2.4,
                   shader=fur_shader(cream_base, cream_dark, cream_light))

    # Body-hugging baker's-twine shoulder harness wrapping snugly INSIDE the torso silhouette!
    strap = bezier_cubic((116, 738), (154, 736), (194, 720), (222, 702), 18)
    c.draw_polyline(strap, lambda t: 5.0, lambda x, y, t, r, nx, ny: (
        (214, 46, 40, 1.0) if math.sin(t * 28.0) > 0.3 else (244, 206, 146, 1.0)))
    strap2 = bezier_cubic((136, 774), (170, 758), (200, 734), (222, 702), 18)
    c.draw_polyline(strap2, lambda t: 4.8, lambda x, y, t, r, nx, ny: (
        (206, 42, 38, 1.0) if math.sin(t * 26.0 + 1.2) > 0.3 else (238, 198, 138, 1.0)))

    # Seamless near hind leg & thigh smoothly blending into body fur
    c.draw_ellipse(180, 796, 31, 27, cinn_base, angle=-0.25, feather=2.8,
                   shader=fur_shader(cinn_base, cinn_dark, cinn_light))
    c.draw_capsule(198, 804, 240, 828, 15, cinn_base, feather=1.2,
                   shader=lambda x, y, h, d, dx, dy: (
                       lerp(222, 144, clamp(dy * 0.06 + 0.5)),
                       lerp(144, 76, clamp(dy * 0.06 + 0.5)),
                       lerp(72, 32, clamp(dy * 0.06 + 0.5)), 1.0))
    c.draw_ellipse(249, 834, 20, 10, pink_base, angle=0.14, feather=1.0,
                   shader=fur_shader(pink_base, pink_dark, pink_light))
    for tx, ty in ((265, 829), (269, 835), (264, 841)):
        c.draw_ellipse(tx, ty, 6.5, 4.0, pink_light, angle=0.15, feather=0.9)

    # Back ear pinned backward
    c.draw_ellipse(166, 616, 17, 21, cinn_base, angle=0.38, feather=1.1,
                   shader=fur_shader(cinn_base, cinn_dark, cinn_light))
    c.draw_ellipse(168, 618, 10, 13, pink_base, angle=0.38, feather=1.0)

    # Head
    hx, hy = 152, 662
    c.draw_ellipse(hx, hy, 54, 48, cinn_base, angle=-0.38, feather=1.3,
                   shader=fur_shader(cinn_base, cinn_dark, cinn_light))

    # Front rounded ear pinned back
    c.draw_ellipse(116, 636, 19, 22, cinn_base, angle=-0.78, feather=1.1,
                   shader=fur_shader(cinn_base, cinn_dark, cinn_light))
    c.draw_ellipse(119, 639, 11, 13, pink_base, angle=-0.78, feather=1.0,
                   shader=fur_shader(pink_base, pink_dark, pink_light))

    # Puffed-up determined cheek pouches (soft seamless feather)
    c.draw_ellipse(194, 674, 28, 24, cream_base, angle=-0.22, feather=2.2,
                   shader=fur_shader(cream_base, cream_dark, cream_light))
    c.draw_ellipse(158, 694, 30, 23, cream_base, angle=-0.28, feather=2.4,
                   shader=fur_shader(cream_base, cream_dark, cream_light))
    c.draw_soft_ellipse(194, 676, 18, 14, (238, 122, 114), alpha=0.44)
    c.draw_soft_ellipse(154, 692, 16, 12, (238, 122, 114), alpha=0.38)

    # Snout & button nose
    c.draw_ellipse(186, 662, 18, 14, cream_light, angle=-0.24, feather=1.8)
    c.draw_ellipse(198, 654, 7.5, 5.5, (148, 56, 62), angle=-0.25, feather=0.9)
    c.draw_ellipse(196, 652, 2.8, 1.8, (255, 224, 224), alpha=0.85, feather=0.8)

    # Gritted effort mouth & tiny white buck tooth
    m_pts = bezier_quad((176, 674), (190, 670), (204, 668), 10)
    c.draw_polyline(m_pts, lambda t: 2.8, lambda x, y, t, r, nx, ny: (116, 48, 42, 1.0))
    c.draw_round_box(192, 674, 4.5, 4.0, 1.5, (255, 252, 244), feather=0.7)

    # Whiskers
    for wy0, wx1, wy1 in ((660, 228, 648), (664, 232, 660), (668, 226, 674)):
        c.draw_capsule(198, wy0, wx1, wy1, 1.1, (255, 244, 228), alpha=0.85, feather=0.7)

    # Determined eyes with window spark
    for ex, ey, er in ((164, 650, 9.2), (186, 638, 7.6)):
        c.draw_ellipse(ex, ey, er, er * 1.04, (28, 18, 14), feather=0.9)
        c.draw_ellipse(ex - er * 0.30, ey - er * 0.32, er * 0.36, er * 0.32, (255, 252, 246), feather=0.7)
        c.draw_ellipse(ex + er * 0.28, ey + er * 0.28, er * 0.16, er * 0.16, (226, 238, 248), alpha=0.8, feather=0.7)

    # Fierce angled V-brows
    c.draw_capsule(148, 636, 174, 643, 3.6, (94, 42, 16), feather=0.9)
    c.draw_capsule(178, 637, 196, 622, 3.2, (94, 42, 16), feather=0.9)

    # Foreground arm gripping taut baker's twine
    c.draw_capsule(174, 720, 238, 690, 12.5, cinn_base, feather=1.2,
                   shader=lambda x, y, h, d, dx, dy: (
                       lerp(228, 142, clamp(dy * 0.08 + 0.5)),
                       lerp(148, 74, clamp(dy * 0.08 + 0.5)),
                       lerp(76, 32, clamp(dy * 0.08 + 0.5)), 1.0))
    c.draw_ellipse(252, 685, 11, 9.5, pink_dark, feather=0.9)
    c.draw_ellipse(240, 690, 12, 10.5, pink_base, feather=0.9,
                   shader=fur_shader(pink_base, pink_dark, pink_light))
    for fx, fy in ((236, 685), (242, 684), (248, 684)):
        c.draw_ellipse(fx, fy, 3.6, 4.4, pink_light, angle=-0.3, feather=0.8)

    # Sunlit warm rim crest along head & back
    tuft_pts = bezier_quad((102, 684), (112, 650), (144, 622), 14)
    c.draw_polyline(tuft_pts, lambda t: 3.4 * math.sin(t * math.pi) + 0.8,
                    lambda x, y, t, r, nx, ny: (255, 234, 178, 0.72),
                    alpha=0.58, mode="screen", soft=True)

    # Flying glistening sweat droplets!
    for sx, sy, rx, ry, ang in ((92, 614, 10.5, 6.2, 0.62), (72, 646, 7.6, 4.5, 0.35), (108, 594, 5.5, 3.5, 0.85)):
        c.draw_ellipse(sx, sy, rx + 1.5, ry + 1.2, (56, 114, 146), alpha=0.55, angle=ang, feather=1.0)
        c.draw_ellipse(sx, sy, rx, ry, (186, 234, 255), angle=ang, feather=0.9)
        c.draw_ellipse(sx - rx * 0.25, sy - ry * 0.25, rx * 0.35, ry * 0.32, (255, 255, 255), alpha=0.92, angle=ang)


def draw_sunbeams_and_atmosphere(c):
    """Golden morning sunbeams streaming across the scene + dust motes + subtle vignette."""
    beams = [
        ([(0, 30), (248, 12), (855, 920), (300, 920)], 0.16),
        ([(40, 140), (274, 88), (975, 820), (540, 920)], 0.11),
        ([(0, 220), (204, 178), (528, 920), (112, 920)], 0.09),
    ]
    for poly, al in beams:
        c.draw_polygon(poly, (255, 238, 176), alpha=al, feather=18.0, mode="screen")

    rng = random.Random(77)
    for _ in range(42):
        mx = rng.uniform(100, 730)
        my = rng.uniform(70, 620)
        if my > 0.35 * mx + 40 and my < 1.65 * mx + 260:
            rad = rng.uniform(1.4, 3.6)
            c.draw_soft_ellipse(mx, my, rad * 2.1, rad * 2.1, (255, 248, 212),
                                alpha=rng.uniform(0.24, 0.50), mode="screen", power=1.8)

    stride = c.stride
    buf = c.buf
    for y in range(c.h):
        ny = (y - 540.0) / 560.0
        ny2 = ny * ny
        row = y * stride
        for x in range(c.w):
            nx = (x - 480.0) / 590.0
            r2 = nx * nx + ny2
            if r2 < 0.72:
                continue
            v = clamp((r2 - 0.72) * 0.46, 0.0, 0.30)
            inv = 1.0 - v
            idx = row + x * 3
            buf[idx] = int(buf[idx] * inv + 42 * v)
            buf[idx + 1] = int(buf[idx + 1] * inv + 22 * v)
            buf[idx + 2] = int(buf[idx + 2] * inv + 12 * v)


def render_scene(out_path):
    c = Canvas(WIDTH, HEIGHT)
    draw_background_wall_and_tiles(c)
    draw_back_shelf(c)
    draw_window_and_herb(c)
    draw_countertop(c)
    draw_coffee_mug(c)
    draw_jam_jar(c)
    draw_gingham_towel_and_plate(c)
    draw_flour_and_tracks(c)
    draw_giant_croissant(c)
    draw_crumb_trail(c)
    draw_rescue_rope(c)
    draw_determined_hamster(c)
    draw_sunbeams_and_atmosphere(c)
    size = save_png_rgb(out_path, c)
    return size


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "/output/entry.png"
    size = render_scene(out_path)
    print(f"Wrote {out_path} ({WIDTH}x{HEIGHT}, {size} bytes)")


if __name__ == "__main__":
    main()
