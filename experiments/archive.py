"""Locate selection records: prefer a newly regenerated results/ file, else the frozen checkout copy."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FROZEN = {
    "90h_combo/table.json": ROOT / "records/90h_combo/table.json",
    "91_holdout2/entrants.json": ROOT / "records/91_holdout2/entrants.json",
    "91_holdout2/holdout2.json": ROOT / "records/91_holdout2/holdout2.json",
    "final_combo2.json": ROOT / "records/final_combo2.json",
    "final_build2.json": ROOT / "records/final_build2.json",
}


def record_path(rel: str) -> Path:
    live = ROOT / "results" / rel
    if live.is_file():
        return live
    frozen = FROZEN.get(rel)
    if frozen is not None and frozen.is_file():
        return frozen
    return live
