from __future__ import annotations

import pathlib
import tempfile

from api.audit_store import add_annotation, compute_cohens_kappa, init_db, log_epoch_run
from api.eeg_pipeline import analyze_eeg_epoch, generate_preset_epoch
from api.eval_neuro_benchmark import run_benchmark


def test_alpha_baseline_clean_and_dominant():
    ep = generate_preset_epoch("alpha_rest_eyes_closed")
    res = analyze_eeg_epoch(ep["signals"], montage="CAR")
    assert res["rejected"] is False
    assert res["rejection_reason"] == "CLEAN"
    assert res["bands"]["alpha"] > 0.55
    assert res["snr_db"] > 8.0


def test_bipolar_montage_labels_and_traces():
    ep = generate_preset_epoch("alpha_rest_eyes_closed")
    res = analyze_eeg_epoch(ep["signals"], montage="BIPOLAR_BANANA")
    assert res["labels"][0] == "Fp1-C3"
    assert len(res["traces"]) == 8
    assert len(res["window_quality"]) == 8


def test_eog_blink_rejected_and_auditable_override():
    ep = generate_preset_epoch("eog_blink_artifact")
    r_raw = analyze_eeg_epoch(ep["signals"], montage="RAW", override_artifact=False)
    assert r_raw["rejected"] is True
    assert r_raw["rejection_reason"] == "EOG_BLINK"
    r_over = analyze_eeg_epoch(ep["signals"], montage="RAW", override_artifact=True)
    assert r_over["rejected"] is False
    assert r_over["override_applied"] is True


def test_temporal_ied_spike_detected_with_confidence():
    ep = generate_preset_epoch("temporal_ied_spike")
    res = analyze_eeg_epoch(ep["signals"], montage="CAR")
    assert len(res["spikes"]) >= 2
    assert any(sp["channel"] == "C3" and sp["confidence"] >= 0.70 for sp in res["spikes"])


def test_sqlite_audit_and_cohens_kappa():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        db = pathlib.Path(td) / "test.sqlite3"
        init_db(db)
        ep = generate_preset_epoch("temporal_ied_spike")
        res = analyze_eeg_epoch(ep["signals"], montage="CAR")
        run_id = log_epoch_run("temporal_ied_spike", res, db_path=db)
        assert run_id >= 1
        add_annotation("EP-007", "CLEAN", "CLEAN", "Verified resting alpha", db_path=db)
        kappa = compute_cohens_kappa(db_path=db)
        assert kappa["n_pairs"] == 7
        assert kappa["cohens_kappa"] > 0.75


def test_60_epoch_neuro_benchmark_metrics():
    summary = run_benchmark()
    assert summary["total_epochs"] == 60
    assert summary["spike_sensitivity"] == 1.0
    assert summary["artifact_rejection_accuracy"] == 1.0
    assert summary["spike_f1"] >= 0.90
    assert len(summary["honest_edge_cases"]) == 2
