"""
Second audit: each test proves a bug that exists on master and FAILS until it is fixed.
"""
import contextlib
import io

import numpy as np
import pytest

from plotdsa import config
from plotdsa.config import UserConfig
from plotdsa.io.eeg_file import compute_dsa_columns, read_eeg_channels

FS = config.SAMPLE_RATE_HZ


def _dsa(timestamps, values):
    with contextlib.redirect_stdout(io.StringIO()):
        return compute_dsa_columns(timestamps, values, UserConfig())


def _low_band_db(psd):
    return 10 * np.log10(np.mean(psd[:7]))  # 0.5-3.5 Hz


# --------------------------------------------------------------------------------------
# VSCaptureWave writes ~1 s blocks of a constant "no data" value (-82, or -819 in the
# 10x-scaled June captures). The importer reads them as EEG, so every block becomes a
# step to -82 uV and back, and the DSA windows around it show strong fake delta power.
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("marker, scale", [(-82, 1), (-819, 10)])
def test_vscapture_invalid_marker_blocks_do_not_paint_fake_power(tmp_path, marker, scale):
    rng = np.random.default_rng(0)
    n = 40 * FS
    eeg = np.round(rng.normal(0.0, 5.0 * scale, n))  # integer values, like the captures
    block = slice(20 * FS, 20 * FS + 398)  # 398 samples: the longest block in the captures
    eeg[block] = marker
    lines = []
    for i, v in enumerate(eeg):
        sec = 10 * 3600 + i / FS
        lines.append(f"{int(sec // 3600):02d}:{int(sec % 3600 // 60):02d}:{sec % 60:07.4f},{int(v)}")
    path = tmp_path / "DESKTOP_capture.csv"
    path.write_text("\n".join(lines) + "\n")

    timestamps, values, _ = read_eeg_channels(str(path))
    columns = _dsa(timestamps, values[0])
    block_start, block_end = timestamps[block.start], timestamps[block.stop - 1]
    window_sec = UserConfig().window_sec

    hit, clean = [], []
    for ts, psd, _ in columns:
        if np.isnan(psd).all():
            continue  # a gap is fine
        overlaps = ts <= block_end and ts + window_sec >= block_start
        (hit if overlaps else clean).append(_low_band_db(psd))
    baseline = np.median(clean)
    excess = max(hit, default=baseline) - baseline
    assert excess < 6.0, f"window with the {marker} block shows +{excess:.1f} dB fake delta power"


# --------------------------------------------------------------------------------------
# Files sampled faster than 400 Hz are resampled with np.interp and no anti-alias
# low-pass, so activity above 200 Hz folds back into the DSA band.
# --------------------------------------------------------------------------------------
def test_downsampling_does_not_alias_into_dsa(tmp_path):
    fs_file = 1000
    t = np.arange(30 * fs_file) / fs_file
    eeg = 50 * np.sin(2 * np.pi * 360 * t) + np.random.default_rng(1).normal(0, 1, len(t))
    path = tmp_path / "eeg_1000hz.csv"
    path.write_text("\n".join(f"{ti:.3f},{xi:.3f}" for ti, xi in zip(t, eeg)) + "\n")

    timestamps, values, _ = read_eeg_channels(str(path))
    psd_db = 10 * np.log10(np.median([psd for _, psd, _ in _dsa(timestamps, values[0])], axis=0))
    peak = int(np.argmax(psd_db))
    excess = psd_db[peak] - np.median(psd_db)
    # 360 Hz is above the 200 Hz Nyquist limit of the 400 Hz grid and must not appear at all.
    assert excess < 6.0, (
        f"360 Hz activity shows up at {config.FREQ_BINS[peak]:.1f} Hz, {excess:.1f} dB over the median"
    )
