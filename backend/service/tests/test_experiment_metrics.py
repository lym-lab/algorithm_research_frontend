import csv
import json
from types import SimpleNamespace

import numpy as np
import pytest

from backend.service import runner
from backend.service.attacks import AttackSpec
from backend.service.engine_adapter import ExtractResult, hex_to_bits
from backend.service.metrics import compute_snr_db, evaluate_run
from payload import PayloadBlockResult


CORRECT = "A1B2C3D4"
WRONG = "A1B2C3D5"
AUDIO = np.ones((8, 2), dtype=np.float64) / 4


def extraction(ids, code=None, planned=None):
    blocks = tuple(
        PayloadBlockResult(True, tuple(map(int, hex_to_bits(value))), value, None)
        if value else PayloadBlockResult(False, None, None, "sync_mismatch")
        for value in ids
    )
    recovered = next((value for value in ids if value), None) if code is None else None
    return ExtractResult(code is None, recovered, code, code or "OK", blocks, {
        "total_blocks": len(ids) if planned is None else planned, "extracted_bits": 64 * len(ids),
    })


@pytest.mark.parametrize(("ids", "code", "wrong", "compared", "covered", "valid", "status"), [
    ([CORRECT] * 3, None, 0, 96, 96, 3, "correct"),
    ([None, CORRECT, None], None, 0, 32, 32, 1, "correct"),
    ([WRONG, None, None], None, 1, 32, 32, 1, "incorrect"),
    ([None] * 3, "NO_VALID_SYNC", 0, 0, 0, 0, "unavailable"),
    ([CORRECT, WRONG, None], "PAYLOAD_CONFLICT", 1, 64, 64, 2, "conflict"),
    ([None, CORRECT, None, CORRECT], None, 0, 64, 32, 2, "correct"),
    ([CORRECT, CORRECT], None, 0, 64, 64, 2, "correct"),
    ([], "EXTRACTION_FAILED", 0, 0, 0, 0, "unavailable"),
])
def test_counts_and_denominators(ids, code, wrong, compared, covered, valid, status):
    result = evaluate_run(CORRECT, extraction(ids, code, planned=6), AUDIO, AUDIO / 2, 0,
                          expected_blocks=3)
    assert result.ber_synced == (wrong / compared if compared else None)
    assert result.sync_success_rate == (valid / len(ids) if ids else None)
    assert result.coverage == covered / 96
    assert (result.expected_blocks, result.expected_payload_bits, result.total_blocks) == (3, 96, len(ids))
    assert (result.valid_blocks, result.wrong_bits, result.compared_bits) == (valid, wrong, compared)
    assert result.extra_detected_blocks == max(0, len(ids) - 3)
    assert result.id_status == status


def test_snr_and_missing_expected_count():
    assert compute_snr_db(AUDIO, AUDIO / 2) == pytest.approx(10 * np.log10(4))
    assert compute_snr_db(AUDIO, AUDIO[:-1]) is None
    assert compute_snr_db(AUDIO, AUDIO) is None
    assert evaluate_run(CORRECT, extraction([CORRECT]), AUDIO, AUDIO, 0).coverage is None


def test_runner_exports_same_stats_and_failures(tmp_path, monkeypatch):
    source = tmp_path / "fixture.wav"
    source.write_bytes(b"fixture")
    monkeypatch.setattr(runner, "read_stereo_wav", lambda _: (AUDIO, 44100))
    monkeypatch.setattr(runner, "write_stereo_wav", lambda *args, **kwargs: {"clipped_samples": 0})
    monkeypatch.setattr(runner, "embed_audio", lambda *args: SimpleNamespace(
        ok=True, audio=AUDIO, metadata={"repeat_count": 3, "embedded_bits": 192}))
    monkeypatch.setattr(runner, "smooth_embedding_boundaries", lambda *args: AUDIO)
    cases = iter([
        extraction([CORRECT] * 3),
        extraction([None, CORRECT, None, CORRECT]),
        extraction([None] * 3, "NO_VALID_SYNC"),
    ])
    monkeypatch.setattr(runner, "extract_audio", lambda *args, **kwargs: next(cases))

    def attack(audio, sample_rate, spec):
        if spec.name == "unavailable":
            raise RuntimeError("dependency unavailable")
        return SimpleNamespace(audio=audio / 2, sample_rate=sample_rate, metadata={})

    monkeypatch.setattr(runner, "apply_attack", attack)
    files = runner.run_experiment_suite(
        [source, tmp_path / "missing.wav"], tmp_path / "out",
        attacks=[AttackSpec(name, {}) for name in ("amp_scale", "fourier_resample", "none", "unavailable")],
        reframe_modes=(False,), boundary_smoothing=True,
    )
    with open(files["csv_path"], encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    with open(files["json_path"], encoding="utf-8") as stream:
        records = json.load(stream, parse_constant=lambda token: pytest.fail(f"Nonstandard JSON: {token}"))
    assert len(rows) == len(records) == 5
    assert float(rows[0]["coverage"]) == 1
    assert records[0]["attack_snr_db"] == pytest.approx(10 * np.log10(4))
    assert records[0]["boundary_smoothing"] is True
    assert float(rows[1]["coverage"]) == records[1]["coverage"] == pytest.approx(1 / 3)
    assert rows[1]["expected_blocks"] == "3"
    assert rows[1]["total_blocks"] == "4"
    assert rows[1]["compared_bits"] == "64"
    assert records[1]["attack_snr_db"] is None
    assert rows[2]["ber_synced"] == "N/A" and records[2]["ber_synced"] is None
    assert rows[2]["sync_rate"] == "0.0"
    assert records[3]["status"] == "attack_failed" and records[3]["sync_rate"] is None
    assert records[4]["status"] == "input_failed" and records[4]["expected_blocks"] is None
