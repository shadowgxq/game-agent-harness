"""End-to-end tests for raw screenshot ingestion, CSV annotation generation/import, and freezing."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from game_agent_harness.cli import main as cli_main
from tests.test_dataset_and_evals import _write_tiny_png

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_full_collect_csv_review_import_and_freeze_pipeline(tmp_path: Path, capsys) -> None:
    work_dir = tmp_path / "work"
    csv_paths: list[str] = []

    # Simulate 3 independent sessions of user-collected screenshots
    for s_idx in range(1, 4):
        src_dir = tmp_path / f"raw_shots_s{s_idx}"
        for f_idx in range(1, 4):
            _write_tiny_png(src_dir / f"shot_{f_idx:02d}.png", s_idx * 40, f_idx * 50, 100)

        assert cli_main([
            "dataset", "ingest-images",
            "--source-dir", str(src_dir),
            "--output-dir", str(work_dir),
            "--session-id", f"session_{s_idx:02d}",
            "--episode-id", "episode_001",
        ]) == 0
        capsys.readouterr()

        csv_out = tmp_path / f"session_{s_idx:02d}.csv"
        assert cli_main([
            "dataset", "make-csv",
            "--frame-index", str(work_dir / "frame_index.json"),
            "--output-csv", str(csv_out),
            "--scene-config", str(REPO_ROOT / "configs" / "scenes" / "ori2_room_a.yaml"),
            "--goal", "到达 P2 平台",
            "--id-prefix", f"s{s_idx:02d}_",
        ]) == 0
        capsys.readouterr()

        # Simulate human reviewing CSV in Excel: approve 2 rows, mark 1 row sensitive/risk
        rows = list(csv.DictReader(csv_out.open("r", encoding="utf-8-sig", newline="")))
        assert len(rows) == 3
        rows[0]["choice"] = "move_right"
        rows[0]["review_status"] = "approved"
        rows[1]["choice"] = "jump"
        rows[1]["review_status"] = "approved"
        rows[2]["is_risk_or_sensitive"] = "true"
        with csv_out.open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        csv_paths.append(str(csv_out))

    # Import all 3 CSVs -> 6 approved samples, 3 risk/sensitive excluded
    raw_jsonl = work_dir / "raw_samples.jsonl"
    assert cli_main([
        "dataset", "import-csv",
        "--csv", *csv_paths,
        "--output-jsonl", str(raw_jsonl),
    ]) == 0
    imp_out = json.loads(capsys.readouterr().out)
    assert imp_out["imported_samples"] == 6
    assert imp_out["excluded_risk_or_sensitive"] == 3

    # Freeze into session-grouped splits
    curated_dir = tmp_path / "curated"
    assert cli_main([
        "dataset", "freeze",
        "--samples", str(raw_jsonl),
        "--root", str(work_dir),
        "--output", str(curated_dir),
    ]) == 0
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["total_samples"] == 6
    assert manifest["unique_sessions"] == 3
    assert sum(manifest["split_counts"].values()) == 6
