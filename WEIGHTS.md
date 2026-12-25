# Calibrated LightGBM for Census Income

The practical model bundles its feature encoder, LightGBM classifier and sigmoid calibrator. The release file and the tracked model have identical bytes. Keep the original Python classes in the checkout and use a trusted copy of the script. Joblib can execute code when loading a file. The script checks the pinned SHA-256 before deserialization.

## Score unlabeled records

Use Python 3.12 and run these commands from the repository root in a fresh environment.

```bash
python -m pip install -r requirements.txt
python scripts/infer_practical.py --example > example.csv
python scripts/infer_practical.py --csv example.csv
```

The two synthetic records should score about 0.00063414 and 0.00392053. Replace the example with a CSV that has the same 40 headers. Use the original Census coding, including `?` for unknown categories. Omit the label and population weight. Output rows follow input order and start at zero. To use a separate release download, add `--weights final_practical_model_bundle.joblib` to the scoring command.

## Recompute the held-out metrics

Place the original `TakeHomeProject.zip` under `data/` in a clean checkout. The row order must match the supplied split indices. Run the following command with the tracked bundle or its identical release copy in `artifacts/practical/`.

```bash
python scripts/evaluate_from_artifacts.py --models practical
```

The calibration and test sets each contain 39,905 rows. Check the practical row of `outputs/metrics/recomputed_selected_four_model_comparison.csv` against population-weighted AP 0.6953, ROC-AUC 0.9550 and Brier loss 0.0327. The example only checks the scoring path. The source archive is distributed separately from this model.
