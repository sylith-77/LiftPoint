"""Fault-inject content readers without changing any finalized artifact.

Only aggregate booleans are logged. This command never loads a model.
"""
from pathlib import Path
import hashlib
import json
import sys

import artifacts


def run():
    config = artifacts.load_config()
    paths = artifacts.artifact_paths(config)
    models = {
        "DL": Path(paths["freeze"]["dl"]["checkpoint_path"]).resolve(),
        "ML": Path(paths["freeze"]["ml"]["model_paths"]["p0"]).resolve(),
    }
    assert all(artifacts.inference_status(config, model)["enabled"] for model in models), "Current reproduction records must pass before fault injection"
    real_sha256 = artifacts.sha256
    checks = {"baseline_both_models_enabled": True}
    for target in ("DL", "ML"):
        other = "ML" if target == "DL" else "DL"
        for failure in ("missing", "changed"):
            def injected(path, target_path=models[target], failure_mode=failure):
                if Path(path).resolve() == target_path:
                    if failure_mode == "missing":
                        raise FileNotFoundError("Test-only simulated unavailable model")
                    return "0" * 64
                return real_sha256(path)
            try:
                artifacts.sha256 = injected
                assert not artifacts.inference_status(config, target)["enabled"]
                assert artifacts.inference_status(config, other)["enabled"]
                replay = artifacts.load_replay(config)
                assert len(replay.ids) == 40008
                checks[target + "_" + failure + "_model_disables_only_target_replay_ok"] = True
            finally:
                artifacts.sha256 = real_sha256
    builder_source = Path(__file__).with_name("prepare_summaries.py").resolve()
    original_replay_digest = artifacts.replay_fingerprint(config)["digest"]
    def changed_builder_source(path):
        return "0" * 64 if Path(path).resolve() == builder_source else real_sha256(path)
    try:
        artifacts.sha256 = changed_builder_source
        assert artifacts.replay_fingerprint(config)["digest"] != original_replay_digest
        checks["changed_summary_builder_invalidates_replay_cache_digest"] = True
    finally:
        artifacts.sha256 = real_sha256
    inference_source = Path(__file__).with_name("inference.py").resolve()
    def changed_source(path):
        return "0" * 64 if Path(path).resolve() == inference_source else real_sha256(path)
    try:
        artifacts.sha256 = changed_source
        assert all(not artifacts.inference_status(config, model)["enabled"] for model in models)
        assert len(artifacts.load_replay(config).ids) == 40008
        checks["changed_inference_code_invalidates_both_gates_replay_ok"] = True
    finally:
        artifacts.sha256 = real_sha256
    assert all(artifacts.inference_status(config, model)["enabled"] for model in models)
    checks["fault_injection_did_not_change_actual_files_or_records"] = True
    prefixes = {"tensorflow", "keras", "inference", "joblib", "sklearn"}
    assert not any(name.split(".")[0] in prefixes for name in sys.modules)
    checks["replay_gate_checks_import_no_model_libraries"] = True
    return {"status": "passed", "scope": "In-memory fault injection only; original files unchanged; no performance evaluation", "checks": checks,
            "test_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "model_gate_digests": {model: artifacts.inference_status(config, model)["fingerprint"]["digest"] for model in models}}


if __name__ == "__main__":
    result = run()
    folder = Path(__file__).parent / ".local" / "ui_checks"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "gate.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
