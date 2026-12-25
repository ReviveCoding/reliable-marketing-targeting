"""Score unlabeled Census Income rows with the calibrated practical model."""
import argparse
import hashlib
import io
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

from evaluate_from_artifacts import ROOT, apply_calibrator

EXPECTED = "d009ab5b1b620d8cc3bd2ef86fa59b2a7e293c80488b5fff7e877509f516771f"
DEFAULT = ROOT / "artifacts/practical/final_practical_model_bundle.joblib"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=DEFAULT)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--csv", type=Path)
    source.add_argument("--example", action="store_true", help="Print synthetic input CSV")
    source.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    data = args.weights.read_bytes()
    if hashlib.sha256(data).hexdigest() != EXPECTED:
        parser.error("Unexpected practical model SHA-256")
    bundle = joblib.load(io.BytesIO(data))
    encoder = bundle["feature_encoder"]
    # The fitted encoder stores the original columns first, followed by derived features.
    numbers = encoder.numeric_cols[:12]
    categories = encoder.categorical_cols[:28]
    if args.csv:
        frame = pd.read_csv(args.csv, dtype={k: str for k in categories}, keep_default_na=False)
        if frame.empty or set(frame) != set(numbers + categories):
            parser.error("Expected the 40 input columns printed by --example")
    else:
        row = dict.fromkeys(numbers, 0)
        row.update(dict.fromkeys(categories, "?"))
        row.update(age=36, year=95)
        frame = pd.DataFrame([row, {**row, "age": 52, "weeks worked in year": 52,
                                     "capital gains": 8000}])
        if args.example:
            frame.to_csv(sys.stdout, index=False)
            return
    frame[numbers] = frame[numbers].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(frame[numbers]).all().all():
        parser.error("Non-finite numeric input")
    x = encoder.transform(frame[numbers + categories])
    raw = bundle["lightgbm_model"].predict_proba(x, num_threads=1)[:, 1]
    scores = apply_calibrator(bundle["sigmoid_calibrator"], raw, "logit")
    if not np.all((scores >= 0) & (scores <= 1)):
        raise ValueError("Invalid calibrated probability")
    pd.DataFrame({"row_id": frame.index, "score": scores}).to_csv(sys.stdout, index=False)


if __name__ == "__main__":
    main()
