import numpy as np
import pandas as pd

from src.config import (
    PROCESSED_DIR, DATASET_FILE, PROCESSED_FILE, FEATURES_FILE, GLOBAL_BINS
)

FEATURE_NAMES = ["local_std", "sec_depth"]

def main():
    db = np.load(PROCESSED_DIR / DATASET_FILE)
    # line catalog rows up with dataset.npz to get period/duration per row
    keys = pd.DataFrame({"kepid": db["kepid"], "tce_plnt_num": db["tce_plnt_num"]})
    table = pd.read_csv(PROCESSED_DIR / PROCESSED_FILE)
    rows = keys.merge(table, on=["kepid", "tce_plnt_num"], how="left")

    assert (rows["label"].values == db["label"]).all(), "catalog rows misaligned with dataset.npz"

    global_views, local_views = db["global_view"], db["local_view"]
    period = rows["tce_period"].to_numpy()
    duration = rows["tce_duration"].to_numpy() / 24

    # how far each bin is from the center of transit
    global_center = (GLOBAL_BINS - 1) / 2

    X = []

    for i in range(len(rows)):
        # spread of whole local view
        local_std = np.std(local_views[i])

        # mean flux at phase 0.5 (both edges of the global view), over one transit width
        width = np.ceil(duration[i] / period[i] * GLOBAL_BINS)
        edge = []

        for j in range(GLOBAL_BINS):
            if abs(j - global_center) > global_center - width / 2:
                edge.append(global_views[i][j])
        sec_depth = -np.mean(edge)

        X.append([local_std, sec_depth])

    X = np.array(X)
    y = db["label"]
    kepid = db["kepid"]
    tce_plnt_num =  db["tce_plnt_num"]

    bad = ~np.isfinite(X)
    print("non-finite values per feature:", dict(zip(FEATURE_NAMES, bad.sum(axis=0))))

    # check that features actually separate planets from non-planets
    medians = pd.DataFrame(X, columns=FEATURE_NAMES).groupby(y).median().T
    medians.columns = ["non-planet", "planet"]
    print(medians[["planet", "non-planet"]].round(3))

    np.savez(PROCESSED_DIR / FEATURES_FILE, X=X, feature_names=np.array(FEATURE_NAMES),
             kepid=kepid, tce_plnt_num=tce_plnt_num)
    print("saved", PROCESSED_DIR / FEATURES_FILE)


if __name__ == "__main__":
    main()