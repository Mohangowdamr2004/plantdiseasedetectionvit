"""Estimates text overflow in docs/Plantify_Final_Presentation.pptx without a renderer: average glyph width ~0.52 em (Calibri) / 0.56 em (Cambria), line height 1.2 em, paragraph gaps from
paraSpaceAfter. A box is flagged when the estimated height exceeds the box height. A conservative estimate, not a rendering. python docs/check_deck_fit.py"""
import math
import sys

from pptx import Presentation
from pptx.util import Emu

p = Presentation(sys.argv[1] if len(sys.argv) > 1 else "docs/Plantify_Final_Presentation.pptx")
bad = 0
for n, slide in enumerate(p.slides, 1):
    for sh in slide.shapes:
        if not sh.has_text_frame or not sh.text_frame.text.strip():
            continue
        w_in, h_in = Emu(sh.width).inches, Emu(sh.height).inches
        need = 0.0
        for para in sh.text_frame.paragraphs:
            text = "".join(r.text for r in para.runs)
            size = max([r.font.size.pt for r in para.runs if r.font.size] or [30 if (sh.is_placeholder and "TITLE" in str(sh.placeholder_format.type)) else 14])
            face = next((r.font.name for r in para.runs if r.font.name), "") or ""
            em = 0.56 if "Cambria" in face or size >= 28 else 0.48
            bullet = 0.25 if para._p.pPr is not None and para._p.pPr.find("{http://schemas.openxmlformats.org/drawingml/2006/main}buChar") is not None else 0
            cpl = max(1, int((w_in - bullet) * 72 / (em * size)))
            lines = max(1, math.ceil(len(text) / cpl))
            need += lines * 1.2 * size / 72 + 0.04
        ratio = need / h_in
        if ratio > 1.0:
            bad += 1
            print(f"slide {n}: '{sh.name}' est. {need:.2f} in > box {h_in:.2f} in (x{ratio:.2f}): {sh.text_frame.text[:60]!r}")
print("flagged boxes:", bad)
