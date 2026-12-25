# Practical LightGBM weights

This release packages the final practical model, its fitted encoder and its probability calibration in one Joblib file. The three comparison models remain in the repository.

Run `python scripts/infer_practical.py --smoke` after installing the repository requirements. The [scoring and evaluation guide](https://github.com/ReviveCoding/reliable-marketing-targeting/blob/main/WEIGHTS.md) covers unlabeled CSV input and the original held-out split. The reported AP of 0.6953 requires the original Census Income archive. No source records are attached.

SHA-256 for `final_practical_model_bundle.joblib` is `d009ab5b1b620d8cc3bd2ef86fa59b2a7e293c80488b5fff7e877509f516771f`.
