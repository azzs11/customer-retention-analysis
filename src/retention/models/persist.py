"""Save and load the deployed model as plain files: LightGBM text, calibration JSON, model card.

No pickles: the format holds data, not code, and every file diffs cleanly. That is not a licence to
load a stranger's model: LightGBM's text parser does not validate node indices (CVE-2026-92786), so
load only files written by ``save_model``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from retention.ml import FloatArray, LoadedBooster, booster_from_text
from retention.models.base import feature_matrix

MODEL_FILE = "lightgbm.txt"
CALIBRATION_FILE = "calibration.json"
CARD_FILE = "model_card.json"


def save_model(
    directory: Path,
    model_text: str,
    calibration: tuple[list[float], list[float]],
    features: list[str],
    card: dict[str, Any],
) -> None:
    """Write the three model files."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / MODEL_FILE).write_text(model_text, encoding="utf-8")
    xs, ys = calibration
    (directory / CALIBRATION_FILE).write_text(
        json.dumps({"features": features, "x": xs, "y": ys}, indent=2) + "\n", encoding="utf-8"
    )
    (directory / CARD_FILE).write_text(
        json.dumps(card, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


@dataclass(frozen=True, slots=True)
class DeployedModel:
    """A loaded model that scores feature tables exactly as it did when saved."""

    booster: LoadedBooster
    features: list[str]
    cal_x: FloatArray
    cal_y: FloatArray
    card: dict[str, Any]

    def predict(self, frame: pl.DataFrame) -> FloatArray:
        """Calibrated churn probability (isotonic map, clipped at its ends)."""
        _, x = feature_matrix(frame, self.features)
        return np.asarray(
            np.interp(self.booster.proba(x), self.cal_x, self.cal_y), dtype=np.float64
        )

    def contributions(self, frame: pl.DataFrame) -> FloatArray:
        """TreeSHAP contributions per feature plus a base-value column."""
        _, x = feature_matrix(frame, self.features)
        return self.booster.contributions(x)


def load_model(directory: Path) -> DeployedModel:
    """Load the three model files; fail with the missing file's name."""
    missing = [f for f in (MODEL_FILE, CALIBRATION_FILE, CARD_FILE) if not (directory / f).exists()]
    if missing:
        msg = f"model files missing in {directory}: {', '.join(missing)}; run `retention decide`"
        raise FileNotFoundError(msg)
    cal = json.loads((directory / CALIBRATION_FILE).read_text(encoding="utf-8"))
    return DeployedModel(
        booster=booster_from_text((directory / MODEL_FILE).read_text(encoding="utf-8")),
        features=list(cal["features"]),
        cal_x=np.asarray(cal["x"], dtype=np.float64),
        cal_y=np.asarray(cal["y"], dtype=np.float64),
        card=json.loads((directory / CARD_FILE).read_text(encoding="utf-8")),
    )
