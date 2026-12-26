#!/usr/bin/env python3
"""Generate crisp 2K architectural signage, retail display interiors, road markings,
and botanical leaf textures for the Casablanca Twin Center 100m Blender/UE5 Digital Twin.
"""
from __future__ import annotations

import math
import random
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT_DIR = Path("/home/antigravity/casa3d-pipeline/blender_twin/textures/signage")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def find_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont:
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


SANS_BOLD = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
]
SANS_REG = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
]
SERIF_BOLD = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSerifBold.ttf",
]
SERIF_REG = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
]


def draw_centered_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    cx: float,
    cy: float,
    fill,
    tracking: int = 0,
):
    if tracking == 0:
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text((cx - tw / 2 - bbox[0], cy - th / 2 - bbox[1]), text, font=font, fill=fill)
        return
    widths = []
    max_h = 0
    y_off = 0
    for ch in text:
        bb = draw.textbbox((0, 0), ch, font=font)
        widths.append((bb[2] - bb[0], bb[0]))
        max_h = max(max_h, bb[3] - bb[1])
        y_off = bb[1]
    total_w = sum(w for w, _ in widths) + tracking * (len(text) - 1)
    x = cx - total_w / 2
    y = cy - max_h / 2 - y_off
    for ch, (w, x0) in zip(text, widths):
        draw.text((x - x0, y), ch, font=font, fill=fill)
        x += w + tracking


def make_sign(
    filename: str,
    text: str,
    bg_rgb: tuple[int, int, int],
    fg_rgb: tuple[int, int, int],
    *,
    w: int = 2048,
    h: int = 512,
    font_list: list[str] = SANS_BOLD,
    font_size: int = 190,
    tracking: int = 18,
    subtitle: str | None = None,
    accent_bar: tuple[int, int, int] | None = None,
    border_rgb: tuple[int, int, int] | None = None,
    logo_fn=None,
):
    img = Image.new("RGB", (w, h), bg_rgb)
    draw = ImageDraw.Draw(img)
    # Subtle architectural vertical gradient for realism (not flat MS Paint!)
    for y in range(h):
        f = (y / max(1, h - 1)) - 0.5
        shade = 1.0 - f * 0.14
        col = tuple(max(0, min(255, int(c * shade))) for c in bg_rgb)
        draw.line([(0, y), (w, y)], fill=col)

    if accent_bar:
        draw.rectangle([0, h - 26, w, h], fill=accent_bar)
    if border_rgb:
        draw.rectangle([16, 16, w - 17, h - 17], outline=border_rgb, width=6)

    if logo_fn:
        logo_fn(draw, w, h)

    font = find_font(font_list, font_size)
    cy = h * (0.43 if subtitle else 0.50)
    cx = w * (0.60 if logo_fn else 0.50)
    # Subtle drop shadow on lighter backgrounds
    if sum(bg_rgb) > 420:
        draw_centered_text(draw, text, font, cx + 4, cy + 5, (180, 184, 190), tracking=tracking)
    draw_centered_text(draw, text, font, cx, cy, fg_rgb, tracking=tracking)

    if subtitle:
        sfont = find_font(SANS_REG, max(36, int(font_size * 0.28)))
        draw_centered_text(draw, subtitle, sfont, cx, h * 0.77, fg_rgb, tracking=10)

    img.save(OUT_DIR / filename, quality=95)


def planet_logo(draw, w, h):
    # Sleek ringed planet icon cleanly spaced on the far left of PLANET SPORT sign
    cx, cy, r = int(w * 0.13), int(h * 0.50), int(h * 0.21)
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(32, 36, 44))
    ring_pts = []
    for i in range(60):
        a = i / 59.0 * math.tau
        rx = math.cos(a) * r * 1.62
        ry = math.sin(a) * r * 0.45
        ang = -0.36
        px = cx + rx * math.cos(ang) - ry * math.sin(ang)
        py = cy + rx * math.sin(ang) + ry * math.cos(ang)
        ring_pts.append((px, py))
    draw.line(ring_pts, fill=(235, 92, 32), width=16)


def make_boutique_interior(filename: str, theme: str = "fashion"):
    """Create a rich, warm, realistically-lit retail boutique interior backdrop texture
    to place recessed behind real physical glass panes (adds huge realism!)."""
    w, h = 1024, 1024
    if theme == "sport":
        wall_top, wall_bot = (232, 234, 238), (168, 174, 182)
        accent = (232, 92, 38)
        rack_cols = [(30, 35, 45), (225, 60, 45), (240, 240, 245), (30, 115, 200), (245, 190, 45)]
    elif theme == "luxury":
        wall_top, wall_bot = (242, 232, 214), (176, 158, 134)
        accent = (196, 158, 92)
        rack_cols = [(36, 32, 30), (226, 218, 204), (140, 96, 68), (52, 46, 44), (204, 184, 152)]
    elif theme == "cafe":
        wall_top, wall_bot = (78, 52, 38), (44, 28, 20)
        accent = (245, 198, 118)
        rack_cols = [(210, 165, 110), (160, 110, 72), (240, 224, 198), (92, 62, 44)]
    elif theme == "bank":
        wall_top, wall_bot = (236, 240, 246), (174, 184, 198)
        accent = (220, 128, 32)
        rack_cols = [(45, 62, 84), (218, 224, 232), (195, 120, 40)]
    else:  # modern fashion
        wall_top, wall_bot = (238, 234, 228), (162, 156, 148)
        accent = (42, 46, 54)
        rack_cols = [(28, 32, 38), (228, 224, 218), (176, 148, 118), (62, 82, 108), (164, 52, 56)]

    img = Image.new("RGB", (w, h), wall_top)
    draw = ImageDraw.Draw(img)

    # Vertical gradient wall + floor plane
    floor_y = int(h * 0.78)
    for y in range(floor_y):
        t = y / floor_y
        c = tuple(int(wall_top[i] * (1 - t) + wall_bot[i] * t) for i in range(3))
        draw.line([(0, y), (w, y)], fill=c)
    for y in range(floor_y, h):
        t = (y - floor_y) / (h - floor_y)
        c = tuple(int((148 - 52 * t), ) for _ in range(3))
        draw.line([(0, y), (w, y)], fill=(int(155 - 45 * t), int(146 - 42 * t), int(134 - 38 * t)))

    # Warm overhead recessed spotlight cones
    glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow)
    for sx in (180, 512, 844):
        gdraw.polygon([(sx - 24, 24), (sx + 24, 24), (sx + 190, floor_y + 60), (sx - 190, floor_y + 60)], fill=(255, 240, 205, 58))
        gdraw.ellipse([sx - 38, 6, sx + 38, 42], fill=(255, 250, 230, 235))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=28))
    img = Image.alpha_composite(img.convert("RGBA"), glow).convert("RGB")
    draw = ImageDraw.Draw(img)

    # Architectural back shelving units / clothing displays / cafe counter
    rng = random.Random(hash(filename) & 0xFFFF)
    if theme == "cafe":
        # Warm backlit menu board + wood counter + pendant lamps
        draw.rectangle([120, 140, 904, 420], fill=(34, 24, 20), outline=accent, width=6)
        for bx in range(160, 860, 140):
            draw.rectangle([bx, 180, bx + 110, 380], fill=(56, 40, 32))
        draw.rectangle([80, 560, 944, 810], fill=(116, 78, 48), outline=(72, 46, 26), width=5)
        draw.rectangle([90, 548, 934, 574], fill=(232, 224, 212))  # marble counter top
        # Pendant lamps
        for px in (240, 512, 784):
            draw.line([(px, 0), (px, 280)], fill=(25, 25, 28), width=4)
            draw.ellipse([px - 44, 272, px + 44, 336], fill=(255, 224, 152), outline=(60, 44, 28), width=4)
    else:
        # Back wall illuminated display niches
        for bx in (90, 370, 650):
            draw.rectangle([bx, 140, bx + 260, floor_y - 20], fill=(246, 242, 236), outline=(140, 134, 128), width=4)
            for sy in (240, 360, 480, 600):
                draw.line([(bx + 12, sy), (bx + 248, sy)], fill=(120, 114, 108), width=5)
                for ix in range(bx + 24, bx + 230, 46):
                    col = rng.choice(rack_cols)
                    ih = rng.randint(48, 84)
                    draw.rectangle([ix, sy - ih - 4, ix + 30, sy - 4], fill=col)

        # Foreground boutique podiums & minimalist mannequin silhouettes
        for mx in (240, 512, 784):
            # Podium
            draw.rectangle([mx - 76, floor_y - 36, mx + 76, floor_y + 42], fill=(236, 232, 226), outline=(185, 180, 172), width=3)
            # Stylized mannequin torso + head
            mc = rng.choice(rack_cols)
            draw.ellipse([mx - 22, 310, mx + 22, 362], fill=(228, 220, 210))
            draw.polygon([(mx - 48, 372), (mx + 48, 372), (mx + 34, 565), (mx - 34, 565)], fill=mc)
            draw.rectangle([mx - 28, 565, mx - 4, floor_y - 36], fill=(42, 44, 50))
            draw.rectangle([mx + 4, 565, mx + 28, floor_y - 36], fill=(42, 44, 50))

    # Top accent fascia reflection bar
    draw.rectangle([0, 0, w, 46], fill=(30, 32, 38))
    img = img.filter(ImageFilter.GaussianBlur(radius=1.2))
    img.save(OUT_DIR / filename, quality=92)


def make_office_interior():
    """Subtle architectural office/apartment room interior atlas behind upper floor glass."""
    w, h = 1024, 1024
    img = Image.new("RGB", (w, h), (38, 48, 60))
    draw = ImageDraw.Draw(img)
    rng = random.Random(42)
    cols, rows = 4, 4
    cw, ch = w // cols, h // rows
    for r in range(rows):
        for c in range(cols):
            x0, y0 = c * cw, r * ch
            lit = rng.random() < 0.42
            if lit:
                bg = rng.choice([(195, 188, 172), (178, 186, 196), (212, 194, 162)])
            else:
                bg = rng.choice([(34, 46, 58), (46, 58, 72), (56, 66, 78)])
            draw.rectangle([x0 + 4, y0 + 4, x0 + cw - 4, y0 + ch - 4], fill=bg)
            # Ceiling light bar or blinds
            if lit:
                draw.rectangle([x0 + 36, y0 + 18, x0 + cw - 36, y0 + 36], fill=(252, 245, 224))
            # Subtle venetian blind horizontal lines in upper third
            if rng.random() < 0.6:
                for ly in range(y0 + 12, y0 + ch // 2, 14):
                    draw.line([(x0 + 10, ly), (x0 + cw - 10, ly)], fill=(bg[0] - 16, bg[1] - 16, bg[2] - 16), width=3)
            # Dark desk / silhouette at bottom
            draw.rectangle([x0 + 24, y0 + int(ch * 0.72), x0 + cw - 24, y0 + ch - 8], fill=(22, 28, 36))
    img = img.filter(ImageFilter.GaussianBlur(radius=2.0))
    img.save(OUT_DIR / "office_interior_grid.jpg", quality=92)


def make_crosswalk_texture():
    """Casablanca iconic burgundy-red pedestrian crosswalk with white zebra bars and sawtooth edges."""
    w, h = 2048, 1024
    # Deep Casablanca terracotta/burgundy asphalt coating
    img = Image.new("RGB", (w, h), (122, 52, 58))
    draw = ImageDraw.Draw(img)
    rng = random.Random(77)
    # Subtle micro-grain noise
    px = img.load()
    for _ in range(95000):
        x = rng.randrange(w)
        y = rng.randrange(h)
        d = rng.randint(-14, 14)
        px[x, y] = (max(0, min(255, 122 + d)), max(0, min(255, 52 + d)), max(0, min(255, 58 + d)))

    # Crisp white zebra bars along X
    bar_h = 84
    gap_h = 68
    margin_x = 120
    y = 44
    while y + bar_h < h - 30:
        draw.rectangle([margin_x, y, w - margin_x, y + bar_h], fill=(236, 236, 232))
        y += bar_h + gap_h

    # Signature white sawtooth border triangles on left & right approaches
    tri_h = 96
    for ty in range(20, h - tri_h, tri_h + 16):
        draw.polygon([(20, ty), (105, ty + tri_h // 2), (20, ty + tri_h)], fill=(232, 232, 228))
        draw.polygon([(w - 20, ty), (w - 105, ty + tri_h // 2), (w - 20, ty + tri_h)], fill=(232, 232, 228))

    # Light tire wear darkening along driving lanes
    wear = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    wdraw = ImageDraw.Draw(wear)
    for wy in (210, 420, 630, 840):
        wdraw.rectangle([0, wy - 48, w, wy + 48], fill=(28, 28, 32, 42))
    wear = wear.filter(ImageFilter.GaussianBlur(radius=22))
    img = Image.alpha_composite(img.convert("RGBA"), wear).convert("RGB")
    img.save(OUT_DIR / "casablanca_crosswalk.jpg", quality=94)


def make_moroccan_flag():
    """Crisp Moroccan national flag texture (crimson red with green interlaced pentagram)."""
    w, h = 1024, 680
    img = Image.new("RGB", (w, h), (193, 39, 45))
    draw = ImageDraw.Draw(img)
    cx, cy = w / 2.0, h / 2.0
    R = h * 0.25
    pts = []
    for k in range(5):
        ang = -math.pi / 2 + k * (2 * math.pi / 5)
        pts.append((cx + R * math.cos(ang), cy + R * math.sin(ang)))
    order = [0, 2, 4, 1, 3, 0]
    for i in range(5):
        draw.line([pts[order[i]], pts[order[i + 1]]], fill=(0, 98, 51), width=26)
    img.save(OUT_DIR / "morocco_flag.jpg", quality=95)


def make_palm_frond_texture():
    """Generate a lush, full high-res transparent PNG botanical palm frond texture."""
    w, h = 512, 1024
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    cx = w // 2
    for y in range(h - 1, 32, -1):
        t = (h - 1 - y) / float(h - 32)
        sw = max(3, int(16 * (1.0 - t * 0.78)))
        col = (int(82 - 20 * t), int(116 - 10 * t), int(44 - 12 * t), 255)
        draw.line([(cx - sw, y), (cx + sw, y)], fill=col)

    rng = random.Random(101)
    n_pairs = 58
    for i in range(n_pairs):
        t = i / float(n_pairs - 1)
        y_base = int((h - 70) * (1.0 - t) + 38)
        envelope = math.sin(min(1.0, (t + 0.08) * math.pi * 0.94)) ** 0.62
        length = int(248 * envelope * (0.90 + 0.16 * rng.random()))
        width = max(7, int(22 * (0.72 + 0.28 * envelope)))
        for side in (-1, 1):
            angle = side * (0.76 + 0.32 * (1.0 - t))
            x_tip = cx + side * length * math.sin(abs(angle))
            y_tip = y_base - length * math.cos(abs(angle)) * (0.58 + 0.36 * t)
            xm = (cx + x_tip) * 0.5
            ym = (y_base + y_tip) * 0.5 - 10
            g_var = rng.randint(-12, 12)
            leaf_col = (
                max(18, min(120, 44 + g_var)),
                max(52, min(155, 106 + g_var)),
                max(16, min(80, 32 + g_var // 2)),
                255,
            )
            hi_col = (
                min(155, leaf_col[0] + 22),
                min(185, leaf_col[1] + 26),
                min(98, leaf_col[2] + 14),
                255,
            )
            poly_upper = [(cx, y_base - width // 2), (xm, ym - width // 2), (x_tip, y_tip), (xm, ym)]
            poly_lower = [(cx, y_base + width // 2), (xm, ym + width // 2), (x_tip, y_tip), (xm, ym)]
            draw.polygon(poly_upper, fill=hi_col)
            draw.polygon(poly_lower, fill=leaf_col)
    img.save(OUT_DIR / "palm_frond_alpha.png")


def make_context_facade_texture():
    """Generate a seamless 1024x1024 Casablanca architectural context building facade tile
    (represents 12m wide x 12m tall = 4 floors x 3 window bays with cream plaster & recessed balconies)."""
    w, h = 1024, 1024
    img = Image.new("RGB", (w, h), (226, 219, 206))
    draw = ImageDraw.Draw(img)
    rng = random.Random(303)
    # Subtle plaster mottling
    px = img.load()
    for _ in range(70000):
        x, y = rng.randrange(w), rng.randrange(h)
        d = rng.randint(-6, 6)
        px[x, y] = (226 + d, 219 + d, 206 + d)

    rows, cols = 4, 3
    rh, cw = h // rows, w // cols
    for r in range(rows):
        y0 = r * rh
        # Horizontal floor cornice band & subtle soffit shadow
        draw.rectangle([0, y0, w, y0 + 18], fill=(238, 232, 222))
        draw.rectangle([0, y0 + 18, w, y0 + 28], fill=(192, 184, 172))
        for c in range(cols):
            x0 = c * cw
            # Recessed modern Casablanca window opening with dark shadow surround
            wx0, wy0 = x0 + 38, y0 + 52
            wx1, wy1 = x0 + cw - 38, y0 + rh - 34
            draw.rectangle([wx0 - 6, wy0 - 6, wx1 + 6, wy1 + 6], fill=(168, 162, 152))
            # Tinted glass reflection gradient
            glass_c = rng.choice([(52, 68, 84), (62, 78, 94), (44, 58, 72)])
            draw.rectangle([wx0, wy0, wx1, wy1], fill=glass_c)
            # Subtle sky reflection band in upper half of glass
            draw.rectangle([wx0 + 4, wy0 + 4, wx1 - 4, wy0 + (wy1 - wy0) // 2], fill=(glass_c[0] + 18, glass_c[1] + 24, glass_c[2] + 30))
            # Dark aluminum center mullion & window frame
            xm = (wx0 + wx1) // 2
            draw.rectangle([xm - 4, wy0, xm + 4, wy1], fill=(32, 36, 42))
            draw.rectangle([wx0, wy0, wx1, wy1], outline=(32, 36, 42), width=6)
            # Crisp sunlit white windowsill
            draw.rectangle([wx0 - 10, wy1, wx1 + 10, wy1 + 12], fill=(242, 238, 230))
            draw.rectangle([wx0 - 10, wy1 + 12, wx1 + 10, wy1 + 20], fill=(176, 168, 156))
    img.save(OUT_DIR / "context_facade_casablanca.jpg", quality=92)


def main():
    # Iconic Boulevard Al Massira & Twin Center signs
    make_sign("sign_twin_center.jpg", "TWIN CENTER", (28, 34, 44), (242, 224, 182),
              font_list=SERIF_BOLD, font_size=185, tracking=26, subtitle="CASABLANCA · SHOPPING & BUSINESS",
              accent_bar=(198, 162, 92))
    make_sign("sign_kenzi_tower.jpg", "KENZI TOWER HOTEL", (22, 30, 46), (242, 212, 138),
              font_list=SERIF_BOLD, font_size=132, tracking=16, subtitle="★★★★★   CASABLANCA",
              border_rgb=(198, 162, 92))
    make_sign("sign_aldo.jpg", "ALDO", (20, 22, 26), (248, 248, 250),
              font_list=SANS_BOLD, font_size=240, tracking=64)
    make_sign("sign_planet_sport.jpg", "PLANET SPORT", (245, 246, 248), (28, 32, 40),
              font_list=SANS_BOLD, font_size=156, tracking=12, accent_bar=(235, 92, 32), logo_fn=planet_logo)
    make_sign("sign_lc_waikiki.jpg", "LC WAIKIKI", (18, 88, 184), (255, 255, 255),
              font_list=SANS_BOLD, font_size=205, tracking=22, accent_bar=(255, 255, 255))
    make_sign("sign_zara.jpg", "ZARA", (246, 244, 240), (18, 18, 20),
              font_list=SERIF_REG, font_size=255, tracking=92, border_rgb=(32, 32, 36))
    make_sign("sign_casablanca_center.jpg", "CASABLANCA CENTER", (236, 230, 218), (44, 48, 56),
              font_list=SANS_BOLD, font_size=132, tracking=18, subtitle="GALERIE COMMERCIALE · BUREAUX")
    make_sign("sign_intimissimi.jpg", "INTIMISSIMI", (244, 238, 228), (38, 34, 34),
              font_list=SERIF_REG, font_size=178, tracking=34)
    make_sign("sign_venezia_ice.jpg", "VENEZIA ICE", (58, 36, 28), (248, 232, 198),
              font_list=SERIF_BOLD, font_size=186, tracking=22, subtitle="CAFÉ · GLACIER · PÂTISSERIE",
              accent_bar=(214, 168, 92))
    make_sign("sign_sidi_ali.jpg", "Sidi Ali", (44, 62, 88), (244, 248, 252),
              font_list=SERIF_BOLD, font_size=220, tracking=16, subtitle="EAU MINÉRALE NATURELLE · CASABLANCA",
              accent_bar=(68, 148, 218))
    make_sign("sign_attijariwafa.jpg", "Attijariwafa bank", (244, 244, 246), (42, 40, 44),
              font_list=SANS_BOLD, font_size=148, tracking=8, accent_bar=(232, 134, 24))
    make_sign("sign_maroc_telecom.jpg", "Maroc Telecom", (236, 108, 24), (255, 255, 255),
              font_list=SANS_BOLD, font_size=168, tracking=12, accent_bar=(18, 94, 168))
    make_sign("sign_winxo.jpg", "WINXO", (0, 122, 118), (255, 255, 255),
              font_list=SANS_BOLD, font_size=230, tracking=36, accent_bar=(242, 122, 28))

    # Rich backlit boutique interiors + office interior grid + OSM context facades
    make_boutique_interior("interior_fashion.jpg", "fashion")
    make_boutique_interior("interior_sport.jpg", "sport")
    make_boutique_interior("interior_luxury.jpg", "luxury")
    make_boutique_interior("interior_cafe.jpg", "cafe")
    make_boutique_interior("interior_bank.jpg", "bank")
    make_office_interior()
    make_context_facade_texture()

    # Street markings, flag & botanical palm frond
    make_crosswalk_texture()
    make_moroccan_flag()
    make_palm_frond_texture()

    print(f"Generated {len(list(OUT_DIR.iterdir()))} signage & ArchViz textures in {OUT_DIR}")


if __name__ == "__main__":
    main()
