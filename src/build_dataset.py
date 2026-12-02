import json

import lightkurve as lk
import numpy as np
import pandas as pd

from src.binning import global_view, local_view
from src.config import (
    DATASET_FILE,
    FOLDED_LIGHT_CURVE_DIR,
    PROCESSED_DIR,
    PROCESSED_FILE,
)


def build_dataset():
    # Index the labels by (kepid, tce_plnt_num) so each lookup is one line
    label_table = pd.read_csv(PROCESSED_DIR / PROCESSED_FILE)
    label_lookup = label_table.set_index(["kepid", "tce_plnt_num"])["label"]

    global_views, local_views = [], []
    labels, kepids, tce_numbers = [], [], []
    failed = 0

    json_paths = sorted(FOLDED_LIGHT_CURVE_DIR.glob("*.json"))

    for json_path in json_paths:
        try:
            data = json.loads(json_path.read_text())
            curve = lk.read(json_path.with_suffix(".fits"))
            time, flux = curve.time.value, curve.flux.value

            global_view_array = global_view(time, flux, data["period_days"])
            local_view_array = local_view(time, flux, data["period_days"], data["duration_days"])
            label = label_lookup[(data["kepid"], data["tce_plnt_num"])]
            
            # Append together, after nothing can fail, so rows stay aligned
            global_views.append(global_view_array)
            local_views.append(local_view_array)
            labels.append(int(label))
            kepids.append(data["kepid"])
            tce_numbers.append(data["tce_plnt_num"])

        except Exception as e:
            failed += 1
            print(f"Failed {json_path.name}: {e}")

    out_path = PROCESSED_DIR / DATASET_FILE
    np.savez(
        out_path,
        global_view=np.array(global_views),
        local_view=np.array(local_views),
        label=np.array(labels),
        kepid=np.array(kepids),
        tce_plnt_num=np.array(tce_numbers),
    )

    print(f"Saved {out_path}")
    print(f"Successful: {len(labels)}, Failed: {failed}")


if __name__ == "__main__":
    build_dataset()