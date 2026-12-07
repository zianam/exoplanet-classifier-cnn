import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score, confusion_matrix, precision_score,
    recall_score, roc_auc_score,
)

from src.config import (
    PROCESSED_DIR, PROCESSED_FILE, DATASET_FILE, SPLIT_FILE,
    RF_MODEL_FILE, RF_PREDICTIONS_FILE, FEATURES_FILE, RANDOM_SEED,
)
from src.features import FEATURE_NAMES

# catalog columns, no av_* columns b/c those are the autovetter predictions and leak the label
CATALOG_FEATURES = [
    "tce_period", "tce_duration", "tce_depth", "tce_model_snr", "tce_prad",
    "tce_impact", "tce_ror", "tce_dor", "tce_num_transits", "tce_max_mult_ev",
]

# "catalog w/ features" adds our own checks from features.py (local view spread,
# secondary eclipse depth) and is the main baseline we compare w/ the cnn
FEATURE_SETS = {
    "catalog": CATALOG_FEATURES,
    "catalog w/ features": CATALOG_FEATURES + FEATURE_NAMES,
}

#tuned on val
PARAM_GRID = {
    "max_depth": [None, 10, 20],
    "min_samples_leaf": [1, 5, 20],
    "max_features": ["sqrt", 0.5],
}


def main():
    db = np.load(PROCESSED_DIR / DATASET_FILE)
    y = db["label"]
    #line catalog rows up with dataset.npz so split.npz indices work
    keys = pd.DataFrame({"kepid": db["kepid"], "tce_plnt_num": db["tce_plnt_num"]})
    table = pd.read_csv(PROCESSED_DIR / PROCESSED_FILE)
    rows = keys.merge(table, on=["kepid", "tce_plnt_num"], how="left")

    assert (rows["label"].values == y).all(), "catalog rows misaligned with dataset.npz"

    # add our features (features.npz is already in dataset.npz order)
    feats = np.load(PROCESSED_DIR / FEATURES_FILE)
    assert (feats["kepid"] == db["kepid"]).all() and (feats["tce_plnt_num"] == db["tce_plnt_num"]).all()
    for j, name in enumerate(feats["feature_names"]):
        rows[name] = feats["X"][:, j]

    s = np.load(PROCESSED_DIR / SPLIT_FILE)
    train_i, val_i, test_i = s["train"], s["val"], s["test"]
    test_probs = {}

    for name, columns in FEATURE_SETS.items():
        X = rows[columns].to_numpy(dtype=float)

        # pick params w/ best val auc-pr, same metric as cnn
        best_score = -1
        best_params = None
        model = None
        for depth in PARAM_GRID["max_depth"]:
            for max_feat in PARAM_GRID["max_features"]:
                for leaf in PARAM_GRID["min_samples_leaf"]:
                    candidate = RandomForestClassifier(
                        n_estimators=500,
                        max_depth=depth,
                        max_features=max_feat,
                        min_samples_leaf=leaf,
                        class_weight="balanced",  # approx 23% of TCEs actually planets
                        random_state=RANDOM_SEED,
                        n_jobs=-1,
                    )
                    candidate.fit(X[train_i], y[train_i])
                    val_prob = candidate.predict_proba(X[val_i])[:, 1]
                    score = average_precision_score(y[val_i], val_prob)
                    if score > best_score:
                        best_score = score
                        best_params = {"max_depth": depth, "max_features": max_feat, "min_samples_leaf": leaf}
                        model = candidate

        prob = model.predict_proba(X[test_i])[:, 1]
        pred = (prob >= 0.5).astype(int)
        test_probs[name] = prob

        print(f"\n-- {name} --")
        print("best params:", best_params, "| val AUC-PR", round(best_score, 3))
        print(f"auc_roc: {roc_auc_score(y[test_i], prob):.3f}")
        print(f"auc_pr: {average_precision_score(y[test_i], prob):.3f}")
        print(f"precision: {precision_score(y[test_i], pred):.3f}")
        print(f"recall: {recall_score(y[test_i], pred):.3f}")

        print(pd.DataFrame(confusion_matrix(y[test_i], pred),
                           index=["true non-planet", "true planet"],
                           columns=["pred non-planet", "pred planet"]))

        print("feature importances:")
        importances = sorted(zip(columns, model.feature_importances_), key=lambda t: t[1], reverse=True)
        for feat, imp in importances:
            print(f"{feat}: {imp:.3f}")

        if name == "catalog w/ features":
            joblib.dump(model, PROCESSED_DIR / RF_MODEL_FILE)
            final_columns = columns

    # test probs for every feature set so we can compare them all
    np.savez(PROCESSED_DIR / RF_PREDICTIONS_FILE,
             test_i=test_i, y_true=y[test_i], prob=test_probs["catalog w/ features"],
             features=np.array(final_columns),
             set_names=np.array(list(test_probs)),
             set_probs=np.array(list(test_probs.values())))


if __name__ == "__main__":
    main()