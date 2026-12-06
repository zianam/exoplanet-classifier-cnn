# exoplanet-classifier-cnn

A 1D CNN that classifies Kepler threshold-crossing events (TCEs) as planet or
non-planet from phase-folded light curves. A scaled-down replication of
Shallue & Vanderburg (2018), "Identifying Exoplanets with Deep Learning."

## Results

Evaluated on a held-out test set of 149 TCEs (27 planets), split by star.

| Model | Test AUC-PR |
|---|---|
| 1D CNN (global + local views)| 0.846 |


## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproducing

Run every command from the repo root with the virtual environment active.

1. `python -m src.download_catalog` downloads the DR24 TCE catalog to `data/raw/`
2. `python -m src.labels` builds `data/processed/dr24_TCE_with_labels.csv`
3. `python -m src.preprocess` downloads, flattens and folds the light curves
4. `python -m src.build_dataset` bins the folded curves into global and local views, saved to `data/processed/dataset.npz`
5. `python -m src.split` makes the 70/20/10 train/val/test split by star
6. `python -m src.train` trains the CNN and saves the model and history

Expected after step 2: 15,737 labeled TCEs (3,600 PC, 9,596 AFP, 2,541 NTP),
i.e. 3,600 with `label` = 1 and 12,137 with `label` = 0.

Only a subset was preprocessed: 1,565 TCEs from 979 stars (about 19% planets).

### Preprocessing

Each TCE is processed independently, even when several TCEs share a star:

1. Download and cache the star's light curve (reused for its other TCEs).
2. Mask the expected transits using the TCE's period, duration and epoch,
   plus the transits of the star's other known planets.
3. Flatten the light curve to remove long-term trends, with the masked
   transits excluded from the baseline fit.
4. Fold on the TCE's period and epoch so repeated transits align.
5. Save the folded light curve as FITS and its parameters as JSON.

### Views and model

- Global view: 2,001 bins over the full period. Local view: 201 bins over
  ±4 transit durations. Median-binned, empty bins filled with the median,
  then median-centered and scaled so the minimum is -1.
- Two Conv1D towers (global: 4 blocks, local: 2 blocks), concatenated into
  dense layers with dropout and a sigmoid output.
- Class-weighted binary cross-entropy, Adam (1e-4), early stopping on
  validation AUC-PR, random time-reversal of both views as augmentation.

### Split

70/20/10 train/val/test (1,115 / 301 / 149 TCEs), stratified by label and
grouped by `kepid` so no star appears in more than one set. The test set is
only used once, in the notebook, after training.

## Layout

```
src/
  config.py            shared paths and settings
  download_catalog.py  fetch the catalog from the NASA Exoplanet Archive
  labels.py            filter to labeled TCEs, add the binary label
  preprocess.py        download, flatten and fold light curves
  binning.py           global and local view binning
  build_dataset.py     build dataset.npz from the folded curves
  split.py         grouped 70/20/10 split
  train.py          model definition and training
notebook/
  train.ipynb          data checks, training curves, test evaluation
data/                  not committed; created by the scripts
```

## Units

`tce_period` is in days, `tce_time0bk` is in BKJD, and `tce_duration` is in
**hours** (divide by 24 before using it with times in days).

## Deviations from the paper

- Smaller subset of the catalog (1,565 of 15,737 labeled TCEs).
- Light curves fetched with lightkurve; flattening uses lightkurve's
  `flatten` with transits masked, not the paper's BIC-selected spline.
- Other planets' transits are masked using labels (confirmed planets only),
  which the paper does not do. This uses ground truth during preprocessing,
  so it would not be available for unlabeled TCEs at inference time.
- Smaller network than the paper's.
- Train/val/test split grouped by star; the paper's split differs.
- Binned arrays saved as `.npz`; TensorFlow 2 / Keras instead of TensorFlow 1.
- No scalar features (e.g. SNR) and no ensembling.