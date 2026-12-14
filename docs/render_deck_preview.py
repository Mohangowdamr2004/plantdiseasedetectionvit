"""Approximate renderer for docs/Plantify_Final_Presentation.pptx (no PowerPoint / LibreOffice is available on this machine).
Draws every slide to a 1280 x 720 PNG with Pillow using the real Calibri / Cambria fonts: filled shapes, wrapped text (bold runs, bullets, paragraph spacing), tables, and a labelled box for each
chart.  Text that does not fit its box is outlined in RED and listed; tables that grow past the footer line are listed.  It is a layout check, not a pixel-exact rendering.

    python docs/render_deck_preview.py <pptx> <out-dir>        (needs python-pptx, lxml, Pillow)
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.util import Emu

FONT_DIR = Path("C:/Windows/Fonts")
PX_PER_IN = 128.0
CAMBRIA = {False: "cambria.ttc", True: "cambriab.ttf"}
CALIBRI = {False: "calibri.ttf", True: "calibrib.ttf"}
_cache = {}


def font(face, size_pt, bold):
    key = (face, round(size_pt, 1), bold)
    if key not in _cache:
        table = CAMBRIA if "Cambria" in (face or "") else CALIBRI
        _cache[key] = ImageFont.truetype(str(FONT_DIR / table[bool(bold)]), max(6, int(round(size_pt / 72 * PX_PER_IN))))
    return _cache[key]


def rgb(c, default=(27, 43, 34)):
    try:
        return tuple(int(str(c)[i:i + 2], 16) for i in (0, 2, 4))
    except Exception:
        return default


def layout_paragraphs(tf, width_px, default_size=14, default_face="Calibri", default_bold=False):
    """-> list of lines [(x_offset, [(text, font, color)], line_height_px)], total height in px"""
    lines, total = [], 0.0
    for para in tf.paragraphs:
        runs = para.runs
        ppr = para._p.pPr
        bullet = ppr is not None and ppr.find("{http://schemas.openxmlformats.org/drawingml/2006/main}buChar") is not None
        indent = 0.25 * PX_PER_IN if bullet else 0
        spc = 0.0
        if ppr is not None:
            sa = ppr.find("{http://schemas.openxmlformats.org/drawingml/2006/main}spcAft")
            if sa is not None:
                pts = sa.find("{http://schemas.openxmlformats.org/drawingml/2006/main}spcPts")
                if pts is not None:
                    spc = int(pts.get("val")) / 100 / 72 * PX_PER_IN
        words = []
        for r in runs:
            size = r.font.size.pt if r.font.size else default_size
            face = r.font.name or default_face
            bold = r.font.bold if r.font.bold is not None else default_bold
            col = rgb(r.font.color.rgb) if (r.font.color and r.font.color.type is not None and r.font.color.type == 1) else (27, 43, 34)
            for i, w in enumerate(r.text.split(" ")):
                words.append((w, font(face, size, bold), col, size))
        if not words:
            h = default_size / 72 * PX_PER_IN * 1.2
            lines.append((0, [], h))
            total += h + spc
            continue
        cur, cur_w, max_size = [], 0.0, 0
        first = True
        avail = width_px - indent
        for w, f, col, size in words:
            ww = f.getlength(w + " ")
            if cur and cur_w + ww > avail + 1:
                lh = max_size / 72 * PX_PER_IN * 1.2
                lines.append((indent if (bullet) else 0, cur, lh))
                total += lh
                cur, cur_w, max_size = [], 0.0, 0
            cur.append((w + " ", f, col))
            cur_w += ww
            max_size = max(max_size, size)
        lh = max_size / 72 * PX_PER_IN * 1.2
        lines.append((indent if bullet else 0, cur, lh))
        lines[-1] = lines[-1] + (bullet and first,)
        total += lh + spc
        if lines:
            lines[-1] = (lines[-1][0], lines[-1][1], lines[-1][2] + spc) if len(lines[-1]) == 3 else lines[-1][:3]
    return lines, total


def render(pptx, out):
    prs = Presentation(pptx)
    out.mkdir(parents=True, exist_ok=True)
    problems = []
    W, H = int(Emu(prs.slide_width).inches * PX_PER_IN), int(Emu(prs.slide_height).inches * PX_PER_IN)
    for n, slide in enumerate(prs.slides, 1):
        dark = "DARK" in slide.slide_layout.name
        img = Image.new("RGB", (W, H), (31, 61, 43) if dark else (255, 255, 255))
        d = ImageDraw.Draw(img)
        for sh in slide.shapes:
            x, y, w, h = [Emu(v).inches * PX_PER_IN for v in (sh.left or 0, sh.top or 0, sh.width or 0, sh.height or 0)]
            if sh.shape_type is not None and "AUTO_SHAPE" in str(sh.shape_type) and sh.fill.type == 1:
                try:
                    col = rgb(sh.fill.fore_color.rgb) if sh.fill.fore_color.type == 1 else (238, 243, 234)
                except Exception:
                    col = (238, 243, 234)
                if "OVAL" in str(sh.auto_shape_type):
                    d.ellipse([x, y, x + w, y + h], fill=col)
                elif "ROUNDED" in str(sh.auto_shape_type):
                    d.rounded_rectangle([x, y, x + w, y + h], radius=14, fill=col)
                else:
                    d.rectangle([x, y, x + w, y + h], fill=col)
            if sh.has_chart if hasattr(sh, "has_chart") else False:
                d.rectangle([x, y, x + w, y + h], outline=(150, 170, 150), width=2, fill=(250, 252, 249))
                ch = sh.chart
                names = [s.name for s in ch.plots[0].series]
                d.text((x + 10, y + 8), f"[chart] {len(names)} series: " + "; ".join(str(s)[:34] for s in names), fill=(60, 80, 60), font=font("Calibri", 11, False))
                try:  # tiny bar preview
                    cats = list(ch.plots[0].categories)
                    vals = [list(s.values) for s in ch.plots[0].series]
                    mx = max(v for vv in vals for v in vv if v is not None) or 1
                    bw = (w - 40) / max(1, len(cats)) / (len(vals) + 0.5)
                    for ci in range(len(cats)):
                        for si, vv in enumerate(vals):
                            v = vv[ci] or 0
                            bx = x + 20 + ci * (w - 40) / len(cats) + si * bw
                            d.rectangle([bx, y + h - 30 - (h - 90) * v / mx, bx + bw * 0.9, y + h - 30], fill=[(63, 125, 78), (47, 111, 143), (217, 142, 4)][si % 3])
                except Exception:
                    pass
                continue
            if sh.has_table if hasattr(sh, "has_table") else False:
                tbl, yy = sh.table, y
                for r in tbl.rows:
                    xx, row_h = x, Emu(r.height).inches * PX_PER_IN
                    need = 0
                    for ci, c in enumerate(r.cells):
                        cw = Emu(tbl.columns[ci].width).inches * PX_PER_IN
                        lines, th = layout_paragraphs(c.text_frame, cw - 14, 10.5)
                        need = max(need, th + 8)
                        try:
                            fillc = rgb(c.fill.fore_color.rgb) if c.fill.type == 1 else None
                        except Exception:
                            fillc = None
                        d.rectangle([xx, yy, xx + cw, yy + max(row_h, need)], outline=(200, 212, 200), fill=fillc)
                        yy2 = yy + 4
                        for off, segs, lh, *_ in lines:
                            cx = xx + 7 + off
                            for t, f, col in segs:
                                d.text((cx, yy2), t, fill=col, font=f)
                                cx += f.getlength(t)
                            yy2 += lh
                        xx += cw
                    yy += max(row_h, need)
                if yy > 5.25 * PX_PER_IN:
                    problems.append(f"slide {n}: table '{sh.name}' ends at {yy / PX_PER_IN:.2f} in (> footer line 5.25 in)")
                continue
            if sh.has_text_frame and sh.text_frame.text.strip() and not sh.name.startswith("Slide Number"):
                tf = sh.text_frame
                is_title = sh.is_placeholder
                lines, th = layout_paragraphs(tf, w - 2, 28 if is_title else 14, "Cambria" if is_title else "Calibri", is_title)
                anchor = (tf._txBody.bodyPr.get("anchor") or "t")
                ty = y + (h - th) / 2 if anchor == "ctr" else (y + h - th if anchor == "b" else y)
                if is_title:
                    ty = y + (h - th) / 2
                for off, segs, lh, *_ in lines:
                    cx = x + off
                    if off:
                        d.text((x + 4, ty), "•", fill=(27, 43, 34) if not dark else (238, 243, 234), font=font("Calibri", 12, False))
                    for t, f, col in segs:
                        d.text((cx, ty), t, fill=(238, 243, 234) if dark and col == (27, 43, 34) else col, font=f)
                        cx += f.getlength(t)
                    ty += lh
                if th > h + 3:
                    d.rectangle([x, y, x + w, y + h], outline=(220, 30, 30), width=3)
                    problems.append(f"slide {n}: '{sh.name}' needs {th / PX_PER_IN:.2f} in but the box is {h / PX_PER_IN:.2f} in: {tf.text[:50]!r}")
                elif y + th > H - 0.1 * PX_PER_IN:
                    problems.append(f"slide {n}: '{sh.name}' text runs off the slide bottom")
        img.save(out / f"slide_{n:02d}.png")
    return problems


if __name__ == "__main__":
    probs = render(sys.argv[1], Path(sys.argv[2]))
    print("\n".join(probs) if probs else "no overflow detected")
    print("problems:", len(probs))
