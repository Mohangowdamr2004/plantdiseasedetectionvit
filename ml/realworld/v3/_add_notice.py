"""One-off: inserts the Stage A correction notice after the title of the two historical report generators (no number is changed)."""
from pathlib import Path

NOTE = ('    w("> **CORRECTION NOTICE (Stage A; see `docs/PLANTDOC_EXTENDED_CORRECTION.md`).** The numbers below are the historical results and are left as reported. Afterwards it was found that the '
        '`plantdoc_extended` source (the only source of Tomato spider mites / target spot photographs) consists of verified PlantVillage-style copies, and that 135 more such copies exist in other '
        'sources: they are **not field photographs**. The per-class results for those two classes and the `plantdoc_extended` source row are **no longer supported as field evidence**; the '
        '2,345-image test set is also no longer untouched (it influenced development).\\n")\n')
for p, title in (("ml/realworld/make_report_models.py", 'w("# Original vs real-world fine-tuned models (identical independent test images)\\n")\n'),
                 ("ml/realworld/make_report_data.py", 'w("# Real-world study: scope audit and data (Phases 1-2)\\n")\n')):
    f = Path(p)
    s = f.read_text(encoding="utf-8")
    assert title in s, p
    if "CORRECTION NOTICE" not in s:
        s = s.replace(title, title + NOTE, 1)
        f.write_text(s, encoding="utf-8")
print("ok")
