import numpy as np
import pytest

from adhd_errors import config as C
from adhd_errors import eeg


def test_resample_uniform_recovers_sine():
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0, 10, 4000))            # irregular time stamps
    x = np.sin(2 * np.pi * 5 * t)[None] + 3.0
    tn, y = eeg.resample_uniform(t, x, fs=500)
    assert abs(np.diff(tn).mean() - 1 / 500) < 1e-9
    assert abs(y.mean()) < 1e-9                       # DC removed
    assert y.std() == pytest.approx(1 / np.sqrt(2), rel=0.05)


def test_preprocess_removes_line_noise_and_drift():
    fs = 500
    t = np.arange(0, 20, 1 / fs)
    sig = np.sin(2 * np.pi * 10 * t)
    x = (sig + 5 * np.sin(2 * np.pi * 50 * t) + 8 * np.sin(2 * np.pi * 0.1 * t))[None]
    y, fs2 = eeg.preprocess(x, fs)
    assert fs2 == 250 and y.shape[1] == x.shape[1] // 2
    core = slice(250, -250)
    ref = sig[::2][None][:, core]
    assert np.corrcoef(y[0, core], ref[0])[0, 1] > 0.98


def test_bad_channel_detection_and_car():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(10, 5000))
    x[2] *= 10      # too noisy
    x[7] *= 0.01    # flat
    bad = eeg.find_bad_channels(x)
    assert bad.tolist() == [i in (2, 7) for i in range(10)]
    y = eeg.common_average(x, bad)
    assert np.isnan(y[bad]).all()
    assert np.nanmean(y, axis=0) == pytest.approx(np.zeros(5000), abs=1e-9)


def test_spectrogram_peak_and_artefact_flag():
    fs = 250
    t = np.arange(0, 30, 1 / fs)
    x = np.vstack([10 * np.sin(2 * np.pi * 10 * t) for _ in range(4)])
    x[:, 5 * fs : 5 * fs + 10] += 400                  # big artefact at ~5 s
    power, freqs, ft, art = eeg.spectrogram(x, fs)
    assert power.shape[0] == 4 and freqs[0] == 1 and freqs[-1] == 40
    mean_spec = np.nanmean(power[0, ~art], axis=0)
    assert freqs[np.argmax(mean_spec)] == 10
    assert art.any() and not art.all()
    flagged = ft[art]
    assert flagged.min() > 3.5 and flagged.max() < 6.5   # frames covering the artefact only


def test_db_relative_is_zero_mean_over_clean_frames():
    rng = np.random.default_rng(2)
    power = rng.uniform(0.5, 2.0, size=(3, 50, 40))
    art = np.zeros(50, bool); art[:5] = True
    db = eeg.to_db_relative(power, art)
    assert np.nanmean(db[:, ~art, :], axis=1) == pytest.approx(np.zeros((3, 40)), abs=1e-9)


def test_band_region_series_shapes():
    rng = np.random.default_rng(3)
    names = ["Fz", "F3", "F4", "Cz", "C3", "C4", "Pz", "P3", "P4", "O1", "O2", "Oz", "T7", "T8", "P7", "P8"]
    db = rng.normal(size=(len(names), 20, 40))
    freqs = np.arange(1, 41)
    art = np.zeros(20, bool); art[3] = True
    series, regions, bands = eeg.band_region_series(db, freqs, names, art)
    assert series.shape == (len(C.REGIONS), len(C.BANDS) + 1, 20)
    assert np.isnan(series[:, :, 3]).all()
    assert "beta" in bands and regions[0] == "frontal"
    # frontopolar channels are absent here -> all NaN, but must not raise
    assert np.isnan(series[regions.index("frontopolar")]).all()
