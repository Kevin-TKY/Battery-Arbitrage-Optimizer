"""Paths relative to the checkout or the extracted submission."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DATA = ROOT / "data"
MANIFEST = ROOT / "saved_models" / "manifest.json"
