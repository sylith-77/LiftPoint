"""Aggregate-only UI smoke checks; never print customer-bearing widgets."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import sys

from streamlit.testing.v1 import AppTest


def clean(app):
    if len(app.exception):
        # Avoid serializing widget state or local customer records in an error.
        raise AssertionError("Streamlit UI raised an exception; inspect locally")
    if len(app.error):
        raise AssertionError("Streamlit UI displayed an error; inspect locally")


def forbidden_modules():
    prefixes = ("tensorflow", "keras", "inference", "joblib", "sklearn")
    return sorted(name for name in sys.modules if name.split(".")[0] in prefixes)


def run(live=False):
    app = AppTest.from_file(str(Path(__file__).with_name("streamlit_app.py")), default_timeout=120).run()
    clean(app)
    assert app.radio(key="mode").value == "저장 예측 재생"
    assert app.radio(key="screen").value == "문자 발송 대상 선정"
    assert len(app.text_input) == 0, "Customer details appeared before the selection button"
    checks = {"default_replay": True, "introduction_has_no_customer_widgets": True}
    for model in ("DL", "ML"):
        app.selectbox(key="model").select(model).run()
        clean(app)
        app.button(key="show_selection").click().run()
        clean(app)
        assert len(app.text_input) == 1
        detail = next(item for item in app.selectbox if item.key != "model")
        assert len(detail.options) == 20
        detail.select_index(1).run()
        clean(app)
        app.text_input(key="customer_search").set_value("NO-MATCH-PLACEHOLDER").run()
        clean(app)
        assert len(app.info) >= 1
        app.text_input(key="customer_search").set_value("").run()
        clean(app)
        checks[model + "_replay_selection_detail_search"] = True
    app.radio(key="screen").set_value("확정된 최종 검증 결과").run()
    clean(app)
    rendered = "\n".join(item.value for item in app.markdown)
    assert "+0.4501%p" in rendered
    assert "-1.0374" in rendered and "+1.8991" in rendered
    assert "5.2803%p" in rendered and "4.8303%p" in rendered
    assert len(app.get("download_button")) == 0
    checks["fixed_aggregate_screen_and_ci"] = True
    imported = forbidden_modules()
    assert not imported, "Replay imported a model loader"
    checks["replay_no_model_library_imports"] = True
    checks["no_download_button"] = True
    if live:
        from artifacts import load_config, load_replay
        replay = load_replay(load_config())
        expected = {"receipt_count", "amount_total", "recency_days", "recent30_receipts", "previous30_receipts"}
        assert set(replay.summaries) == expected
        assert all(len(values) == 40008 and all(math.isfinite(float(value)) for value in values) for values in replay.summaries.values()), "Original-unit summary preparation has not passed"
        assert "원자료" in replay.meta["summary_status"]
        checks["all_five_original_unit_summaries_available"] = True
        app.radio(key="screen").set_value("문자 발송 대상 선정").run()
        app.radio(key="mode").set_value("실제 모델 추론").run()
        clean(app)
        for model in ("DL", "ML"):
            app.selectbox(key="model").select(model).run()
            clean(app)
            assert not app.button(key="show_selection").disabled, "Current model reproduction gate is not enabled"
            app.button(key="show_selection").click().run()
            clean(app)
            assert "복원 불가" not in "\n".join(item.value for item in app.markdown)
            assert "확인 불가" not in "\n".join(item.value for item in app.markdown)
            saved = app.session_state["selection_result"]["probabilities"]
            detail = next(item for item in app.selectbox if item.key != "model")
            detail.select_index(1).run()
            clean(app)
            assert app.session_state["selection_result"]["probabilities"] is saved
            checks[model + "_live_selection_and_detail_no_repeat"] = True
        app.radio(key="mode").set_value("저장 예측 재생").run()
        app.button(key="show_selection").click().run()
        clean(app)
        checks["replay_after_live"] = True
    return {"status": "passed", "scope": "UI behavior only; no performance evaluation", "checks": checks,
            "tested_ui_sha256": hashlib.sha256(Path(__file__).with_name("streamlit_app.py").read_bytes()).hexdigest(),
            "test_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    result = run(args.live)
    folder = Path(__file__).parent / ".local" / "ui_checks"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ("live.json" if args.live else "replay.json")
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
