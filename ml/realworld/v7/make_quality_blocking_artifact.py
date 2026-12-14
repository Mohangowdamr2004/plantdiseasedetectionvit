"""Writes backend/validation_artifacts/quality_blocking_v7.json: the MEASURED behaviour of the three blocking checks (resolution, blur, darkness), quoted next to the blocking advice so that
the user and the lecturer see how conservative each check is.  Sources: ml/reports/v6/quality_validation.json (brightness_lo, min_side_lo) and ml/reports/v7/quality_scenarios.json
(synthetic camera degradations of 600 real development photographs).  Nothing here changes a threshold.   python -m ml.realworld.v7.make_quality_blocking_artifact"""
import json

from ml.common.plantvillage_data import PROJECT_ROOT

R = PROJECT_ROOT / "ml" / "reports"


def main():
    v6 = json.load(open(R / "v6/quality_validation.json", encoding="utf-8"))
    qs = json.load(open(R / "v7/quality_scenarios.json", encoding="utf-8"))["conditions"]
    dark = v6["brightness_lo"]["dev_test"]
    out = {
        "provenance": "ml/realworld/v7/make_quality_blocking_artifact.py from ml/reports/v6/quality_validation.json and ml/reports/v7/quality_scenarios.json; development data, not an independent test",
        "too_dark": {"evidence": (f"In development testing, photographs this dark were right {100 * dark['accuracy_flagged']:.0f}% of the time versus {100 * dark['accuracy_unflagged']:.0f}% for other photographs "
                                  f"({100 * dark['flagged_share']:.1f}% of photographs; the gap is not statistically certain). Plantify declines them to stay on the safe side, so this check can decline photographs that would have been classified correctly.")},
        "blurry": {"evidence": (f"When ordinary development photographs were blurred this strongly, the models were right {100 * qs['blur_strong']['accuracy_all']:.0f}% of the time versus {100 * qs['clean']['accuracy_all']:.0f}% unblurred. "
                                f"The check is also cautious about light blur: {100 * qs['blur_light']['blocked_share']:.0f}% of lightly blurred photographs were declined although they were right {100 * qs['blur_light']['accuracy_all']:.0f}% of the time.")},
        "low_resolution": {"evidence": (f"In a synthetic test, ordinary development photographs reduced to 96 px on the short side were still right {100 * qs['lowres_96']['accuracy_all']:.0f}% of the time versus {100 * qs['clean']['accuracy_all']:.0f}% at full size; "
                                        "the models resize every photograph to 224 x 224, so this check is a general input requirement rather than a measured error signal.")},
    }
    (PROJECT_ROOT / "backend/validation_artifacts/quality_blocking_v7.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
