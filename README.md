# exoplanet-classifier-cnn

A 1D CNN that classifies Kepler threshold-crossing events (TCEs) as planet or
non-planet from phase-folded light curves. A scaled-down replication of
Shallue & Vanderburg (2018), "Identifying Exoplanets with Deep Learning."
Compared against a random forest baseline on catalog values plus the light curve spread and secondary eclipse depth.

## Results

Evaluated on a held-out test set of 1,560 TCEs, 386 of them planets, split by star.

| Model | AUC-ROC | AUC-PR | Precision | Recall |
|---|---|---|---|---|
| Random forest (catalog) | 0.963 | 0.876 | 0.834 | 0.832 |
| Random forest (catalog w/ features) | 0.976 | 0.900 | 0.869 | 0.860 |
| 1D CNN (global + local views) | 0.983 | 0.925 | 0.838 | 0.951 |

Precision and recall at threshold 0.5. CNN minus catalog w/ features
random forest AUC-PR is 0.025, 95% CI [-0.009, 0.059] from a bootstrap over stars.


## Setup

```bash
python -m venv .venv
source .venv/bin/activate  
pip install -r requirements.txt
```

## Reproducing

Run every command from the repo root with the virtual environment active

1. `python -m src.download_catalogue_input` downloads the DR24 TCE catalog to `data/raw/`
2. `python -m src.labels` builds `data/processed/dr24_TCE_with_labels.csv`
3. `python -m src.preprocess` downloads, flattens and folds the light curves
4. `python -m src.build_dataset` bins the folded curves into global and local views, saved to `data/processed/dataset.npz`
5. `python -m src.split` makes the 70/20/10 train/val/test split by star
6. `python -m src.train` trains the CNN and saves the model and history
7. `python -m src.features` computes our hand-made features, saved to `data/processed/features.npz`
8. `python -m src.baseline_rf` tunes and tests the random forest baseline, saves the model and test predictions

Expected after step 2: 15,737 labeled TCEs (3,600 PC, 9,596 AFP, 2,541 NTP),
i.e. 3,600 with `label` = 1 and 12,137 with `label` = 0

All 15,737 TCEs from 9,865 stars were preprocessed

### Preprocessing

Each TCE is processed independently, even when several TCEs share a star:

1. Download and cache the star's light curve, reused for its other TCEs.
2. Mask the expected transits using the TCE's period, duration and epoch,
   plus the transits of the star's other known planets.
3. Flatten the light curve to remove long-term trends, with the masked
   transits excluded from the baseline fit.
4. Fold on the TCE's period and epoch so repeated transits align.
5. Save the folded light curve as FITS and its parameters as JSON.

### Views and model

- Global view: 2,001 bins over the full period. Local view: 201 bins over
  ±4 transit durations. Median-binned, empty bins filled with the median
  of all the folded flux, then median-centered and scaled so the minimum is -1.
- Two Conv1D towers (global: 4 blocks, local: 2 blocks), concatenated into
  dense layers with dropout and a sigmoid output.
- Class-weighted binary cross-entropy, Adam with learning rate 1e-4, early stopping on
  validation AUC-PR, random time-reversal of both views as augmentation.
- Random forest: 500 trees with balanced class weights. Max depth, min samples
  per leaf and features per split chosen by grid search on validation AUC-PR.

### Split

70/20/10 train/val/test (11,014 / 3,163 / 1,560 TCEs), stratified by label and
grouped by `kepid` so no star appears in more than one set. Both models use the
same split, and the test set is only used after training and tuning

## Layout

```
src/
  config.py            shared paths and settings
  download_catalogue_input.py  fetch the catalog from the NASA Exoplanet Archive
  labels.py            filter to labeled TCEs, add the binary label
  preprocess.py        download, flatten and fold light curves
  binning.py           global and local view binning
  build_dataset.py     build dataset.npz from the folded curves
  split.py             grouped 70/20/10 split
  train.py             model definition and training
  features.py          hand-made features for the random forest
  baseline_rf.py       random forest baseline
notebook/
  01-08                data checks, preprocessing, CNN training and evaluation (07 deleted for redundancy)
  09                   checks on the hand-made features
  10                   random forest vs CNN comparison on the test set
data/                  not committed
```

## Units

`tce_period` is in days, `tce_time0bk` is in BKJD, and `tce_duration` is in
hours, so divide by 24 before using it with times in days.

## Deviations from the paper

- Light curves fetched with lightkurve, and flattening uses lightkurve's
  `flatten` with transits masked, not the paper's BIC-selected spline
- Smaller network than the paper's
- Train/val/test split grouped by star, the paper's split differs
- Binned arrays saved as `.npz`, and TensorFlow 2 / Keras instead of TensorFlow 1
- No automated hyperparameter search for the CNN, the paper used Google Vizier
- No ensembling, one model instead of the paper's ten

## Credits

Binning in `src/binning.py` and CNN general design, time-reversal augmentation in
`src/train.py` are adapted from Shallue & Vanderburg's open source AstroNet,
https://github.com/google-research/exoplanet-ml (Copyright 2018 The Exoplanet
ML Authors, Apache 2.0), with modifications.
Shallue & Vanderburg (2018), "Identifying Exoplanets with Deep Learning."
