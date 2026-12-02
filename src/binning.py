import numpy as np
from src.config import GLOBAL_BINS, LOCAL_BINS, LOCAL_NUM_DURATIONS

LOCAL_BIN_WIDTH_FACTOR = 0.16   # bin width as a fraction of duration (from the reference code)


def bin_view(time, flux, num_bins, bin_width, t_min, t_max, normalize=True):
    """Median-bin a folded light curve into num_bins values over [t_min, t_max]."""
    if t_max <= t_min:
        raise ValueError("t_max must be greater than t_min")

    # Drop NaNs and make sure time is sorted (searchsorted requires it)
    good = np.isfinite(time) & np.isfinite(flux)
    time, flux = time[good], flux[good]
    order = np.argsort(time)
    time, flux = time[order], flux[order]

    spacing = (t_max - t_min) / num_bins
    centers = t_min + spacing / 2 + spacing * np.arange(num_bins)

    view = np.zeros(num_bins)
    count = np.zeros(num_bins, dtype=int)

    for i, center in enumerate(centers):
        left = center - bin_width / 2
        right = center + bin_width / 2
        start = np.searchsorted(time, left)
        end = np.searchsorted(time, right)
        count[i] = end - start
        if count[i] > 0:
            view[i] = np.median(flux[start:end])

    # Empty bins fall back to the median of all flux (as in the reference code)
    view[count == 0] = np.median(flux)

    if normalize:
        view -= np.median(view)          # baseline -> 0
        scale = np.abs(view.min())       # deepest point -> -1
        if scale > 0:
            view /= scale

    return view


def global_view(time, flux, period):
    return bin_view(time, flux,
                    num_bins=GLOBAL_BINS,
                    bin_width=period / GLOBAL_BINS,
                    t_min=-period / 2,
                    t_max=period / 2)


def local_view(time, flux, period, duration):
    return bin_view(time, flux,
                    num_bins=LOCAL_BINS,
                    bin_width=duration * LOCAL_BIN_WIDTH_FACTOR,
                    t_min=max(-period / 2, -duration * LOCAL_NUM_DURATIONS),
                    t_max=min(period / 2, duration * LOCAL_NUM_DURATIONS))