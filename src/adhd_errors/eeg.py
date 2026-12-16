"""Slackline EEG preprocessing and time-frequency decomposition (guide section 5.1)."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, decimate, filtfilt, get_window, iirnotch, sosfiltfilt

from . import config as C


def resample_uniform(t: np.ndarray, x: np.ndarray, fs: float = C.FS_RAW):
    """Linearly interpolate irregularly time-stamped channels onto a regular grid.

    ``t`` is in seconds, ``x`` has shape (channels, samples). The mean of each
    channel is removed. Returns (t_new starting at 0, x_new).
    """
    t = np.asarray(t, float)
    tn = np.arange(t[0], t[-1], 1.0 / fs)
    out = np.vstack([np.interp(tn, t, ch) for ch in x])
    out -= out.mean(axis=1, keepdims=True)
    return tn - tn[0], out


def bandpass(x, fs, lo=C.BANDPASS[0], hi=C.BANDPASS[1], order=4):
    sos = butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def notch(x, fs, f0=C.NOTCH_HZ, q=C.NOTCH_Q):
    b, a = iirnotch(f0, q, fs=fs)
    return filtfilt(b, a, x, axis=-1)


def lowpass(x, fs, hz=C.ERP_LOWPASS, order=4):
    sos = butter(order, hz, btype="low", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def preprocess(x: np.ndarray, fs: int = C.FS_RAW):
    """Band-pass 1-45 Hz, notch 50 Hz (both zero phase), decimate 500 -> 250 Hz.

    Returns the filtered 250 Hz data and the new sampling rate.
    """
    x = bandpass(x, fs)
    x = notch(x, fs)
    x = decimate(x, fs // C.FS_PROC, axis=-1, zero_phase=True)
    return x, C.FS_PROC


def find_bad_channels(x: np.ndarray) -> np.ndarray:
    """Boolean mask: SD above 3x or below 0.2x the median SD across channels."""
    sd = x.std(axis=1)
    med = np.median(sd)
    return (sd > C.BAD_SD_HIGH * med) | (sd < C.BAD_SD_LOW * med)


def common_average(x: np.ndarray, bad: np.ndarray) -> np.ndarray:
    """Subtract the mean of the good channels; bad channels become NaN."""
    x = x.copy()
    x[bad] = np.nan
    return x - np.nanmean(x, axis=0, keepdims=True)


def spectrogram(x: np.ndarray, fs: int = C.FS_PROC):
    """Short-time power (1-s Hann window, 0.25-s step) between 1 and 40 Hz.

    Returns
    -------
    power : (channels, frames, freqs) array, NaN for bad channels
    freqs : (freqs,) in Hz
    frame_times : (frames,) centre of each frame in seconds
    artefact : (frames,) bool, True if any good channel exceeds 150 uV in the frame
    """
    good = ~np.isnan(x).any(axis=1)
    w = int(C.WIN_S * fs)
    # 0.25 s is 62.5 samples at 250 Hz: place frames on the exact 0.25 s grid
    # (alternating 62/63-sample hops) so frame times never drift from k * 0.25 s.
    hop = C.STEP_S * fs
    n_frames = int((x.shape[1] - w) // hop) + 1
    starts = np.round(np.arange(n_frames) * hop).astype(int)
    idx = starts[:, None] + np.arange(w)[None, :]
    seg = x[good][:, idx]                                   # (g, frames, w)
    artefact = np.abs(seg).max(axis=(0, 2)) > C.ARTEFACT_UV
    win = get_window("hann", w)
    spec = np.fft.rfft(seg * win, axis=-1)
    psd = np.abs(spec) ** 2 / (fs * (win ** 2).sum())
    freqs = np.fft.rfftfreq(w, 1.0 / fs)
    keep = (freqs >= C.FMIN) & (freqs <= C.FMAX)
    out = np.full((x.shape[0], len(starts), keep.sum()), np.nan)
    out[good] = psd[..., keep]
    frame_times = np.arange(n_frames) * C.STEP_S + C.WIN_S / 2
    return out, freqs[keep], frame_times, artefact


def to_db_relative(power: np.ndarray, artefact: np.ndarray) -> np.ndarray:
    """10*log10 power minus each channel/frequency mean over artefact-free frames."""
    db = 10 * np.log10(power + 1e-20)
    db[np.isnan(power)] = np.nan
    ref = np.nanmean(db[:, ~artefact, :], axis=1, keepdims=True)
    return db - ref


def band_region_series(db, freqs, ch_names, artefact, regions=None, bands=None):
    """Average dB into bands, then into regions. Artefact frames become NaN.

    Returns (series, region_names, band_names) with series (regions, bands, frames).
    """
    regions = regions or C.REGIONS
    bands = dict(bands or C.BANDS)
    bands[C.ALIGN_BAND[0]] = C.ALIGN_BAND[1]
    ch_idx = {c: i for i, c in enumerate(ch_names)}
    band_arr = np.stack(
        [np.nanmean(db[:, :, (freqs >= lo) & (freqs < hi)], axis=2) for lo, hi in bands.values()],
        axis=1,
    )                                                       # (ch, bands, frames)
    rows = []
    for chans in regions.values():
        sel = [ch_idx[c] for c in chans if c in ch_idx]
        with np.errstate(all="ignore"):
            rows.append(np.nanmean(band_arr[sel], axis=0))
    series = np.stack(rows)                                 # (regions, bands, frames)
    series[:, :, artefact] = np.nan
    return series, list(regions), list(bands)


def region_waveforms(x_lowpassed: np.ndarray, ch_names, regions=None):
    """Average channels into regional waveforms (used for ERPs); NaN-aware."""
    regions = regions or C.ERP_REGIONS
    ch_idx = {c: i for i, c in enumerate(ch_names)}
    out = {}
    for name, chans in regions.items():
        sel = [ch_idx[c] for c in chans if c in ch_idx]
        with np.errstate(all="ignore"):
            out[name] = np.nanmean(x_lowpassed[sel], axis=0)
    return out
