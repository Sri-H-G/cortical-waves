"""
wave_core.py

Shared loading / mask / preprocessing / phase-gradient code used by
wave_compare.py (viewer), wave_extract.py (wave table + .mat export) and
wave_view.py (waves-only viewer). No GUI here, safe to import.

Order of operations (same everywhere):
    load dF/F (JEDI is sign-flipped to -dF/F)
    -> optional shared-signal removal -> light spatial smoothing
    -> band-pass (Butterworth order 3, filtfilt) -> Hilbert -> phase / envelope
    -> wrapped phase differences between neighbouring pixels
"""
import glob
import os
import re

import numpy as np
from scipy import ndimage
from scipy.signal import butter, filtfilt

from detection import load_true_mask, _variance_mask_from_std

# ----------------------------------------------------------------- settings
FS = 200
PIXEL_MM = 0.2              # UNCONFIRMED (0.1 or 0.2): ask Dieter
SMOOTH_SIGMA = 1.0          # light spatial smoothing (pixels)
EDGE_S = 0.25               # filter edge effects: ignored at each end of a trial
MIDLINE = "auto"            # "auto" (mirror symmetry of the mask), "vertical" or "horizontal"

# The EMXJ21 PNG mask matches the data equally well "rotated 90 deg" and
# "flipped, rotated 270 deg" (IoU 0.77 both), so the automatic guess flipped
# between trials. Fix it here instead of guessing.
MASK_ORIENT = "rotated 90 deg"

EMXJ21_MASK = "data/masks/EMXJ21_20220406_true_mask.png"   # 0406 mask; ask Dieter for 0321's
# session folder name prefix -> mask PNG, or "auto" (built from the JEDI data)
SESSION_MASKS = {"EMXJ21": EMXJ21_MASK, "EMXJ19": "auto"}

# Dieter's 4 Nov email: (session, trial) -> (first frame, last frame)
TRIAL_WINDOWS = {("EMXJ21_0321", 59): (1143, 1454),
                 ("EMXJ21_0321", 90): (830, 1133)}
FRAMES_ARE_MATLAB = True    # Dieter's frame numbers start at 1 -> subtract 1

CHANNELS = {"JEDI": "datBRLSreg", "mCherry": "imAdetrended"}


# ----------------------------------------------------------------- loading
def list_files(folder):
    return sorted(glob.glob(os.path.join(folder, "**", "*.mat"), recursive=True))


def has_channel(path, channel):
    import h5py
    with h5py.File(path, "r") as f:
        return CHANNELS[channel] in f


def load_channel(path, channel="JEDI"):
    """(Y, X, T), NaN -> 0. JEDI is sign-flipped to -dF/F. For mCherry analysis
    use load_mcherry_dff instead (keeps NaN, converts raw units to F/F0 - 1)."""
    import h5py
    key = CHANNELS[channel]
    with h5py.File(path, "r") as f:
        if key not in f:
            raise KeyError(f"'{key}' is not in this file (has: {', '.join(f.keys())})")
        raw = f[key][:]
    data = np.transpose(raw, (1, 2, 0)).astype(float)
    if channel == "JEDI":
        data = -data
    return np.nan_to_num(data)


def load_mcherry_dff(path):
    """mCherry ('imAdetrended', raw camera units) as dF/F = F / F0 - 1, with
    F0 = each pixel's mean over its VALID (finite) frames. Pixels are valid
    only if every frame is finite and F0 > 0; invalid pixels stay NaN (they
    are never turned into zeros here -- callers must restrict the analysis
    to valid pixels). Returns (dff (Y, X, T), valid (Y, X)) or (None, None)."""
    import h5py
    with h5py.File(path, "r") as f:
        if CHANNELS["mCherry"] not in f:
            return None, None
        raw = np.transpose(f[CHANNELS["mCherry"]][:], (1, 2, 0)).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        f0 = np.nanmean(raw, axis=2)
        dff = raw / f0[:, :, None] - 1
    valid = np.isfinite(raw).all(axis=2) & np.isfinite(f0) & (f0 > 0)
    dff[~valid] = np.nan
    return dff, valid


def trial_number(path):
    m = re.search(r"(\d+)\.mat$", os.path.basename(path))
    return int(m.group(1)) if m else None


def trial_name(path):
    return os.path.splitext(os.path.basename(path))[0]


def trial_window(path, n_frames):
    """Dieter's window for this trial as 0-based (first, last) frames, or None."""
    trial = trial_number(path)
    for (sess, tr), (a, b) in TRIAL_WINDOWS.items():
        if sess in os.path.basename(path) and tr == trial:
            off = 1 if FRAMES_ARE_MATLAB else 0
            return max(0, a - off), min(n_frames - 1, b - off)
    return None


# ----------------------------------------------------------------- masks
def orient_mask(m, orient=MASK_ORIENT):
    """Apply an orientation like 'rotated 90 deg' or 'flipped, rotated 270 deg':
    flipud first if 'flipped', then np.rot90 by k = deg / 90."""
    deg = int(re.search(r"(\d+)\s*deg", orient).group(1)) if "rotated" in orient else 0
    if "flipped" in orient:
        m = np.flipud(m)
    return np.ascontiguousarray(np.rot90(m, deg // 90))


def mask_png_for(folder):
    base = os.path.basename(os.path.normpath(folder))
    for prefix, png in SESSION_MASKS.items():
        if base.startswith(prefix):
            if png != "auto" and not os.path.isfile(png):
                print(f"mask {png} not found, using auto mask")
                return "auto"
            return png
    return "auto"


def session_mask(files, mask_png="auto", verbose=True):
    """ONE mask per session, always from the JEDI channel, to be reused for
    every trial and for mCherry (same pixels, same time -> same mask).
    PNG: fixed orientation MASK_ORIENT (the overlap with the first trial's
    variance map is only printed as a check). 'auto': variance map averaged
    over all trials of the session."""
    if mask_png != "auto":
        ref = load_channel(files[0], "JEDI") if files else None
        return load_true_mask(mask_png, ref, verbose=verbose, orient=MASK_ORIENT)
    std = np.mean([load_channel(f, "JEDI").std(axis=2) for f in files], axis=0)
    m = _variance_mask_from_std(std)
    if verbose:
        print(f"auto mask from {len(files)} JEDI trials: {int(m.sum())} pixels "
              f"(rough; ask Dieter for the real one)")
    return m


# ----------------------------------------------------------------- filtering
def preprocess(data, mask, remove_shared=True):
    """Optional shared-signal removal, then mask-normalised Gaussian smoothing."""
    d = data - data[mask].mean(axis=0)[None, None, :] if remove_shared else data
    if SMOOTH_SIGMA > 0:
        w = ndimage.gaussian_filter(mask.astype(float), SMOOTH_SIGMA)
        num = ndimage.gaussian_filter(d * mask[:, :, None],
                                      sigma=(SMOOTH_SIGMA, SMOOTH_SIGMA, 0))
        d = num / np.maximum(w, 1e-6)[:, :, None]
    return d * mask[:, :, None]


def band_edges(centre, width):
    """(lo, hi) for a band of full width `width` Hz around `centre`."""
    lo = max(0.5, centre - width / 2)
    hi = min(FS / 2 - 1, centre + width / 2)
    if hi <= lo:
        raise ValueError(f"empty band: centre {centre} Hz, width {width} Hz")
    return lo, hi


def bandpass(data, lo, hi, order=3):
    b, a = butter(order, [lo / (FS / 2), hi / (FS / 2)], btype="band")
    return filtfilt(b, a, data, axis=2)


def highpass(data, hz=0.5, order=3):
    b, a = butter(order, hz / (FS / 2), btype="high")
    return filtfilt(b, a, data, axis=2)


def gradients(phase):
    """Phase differences between neighbours, wrapped to (-pi, pi], in rad/mm.
    Returns gx, gy of shape (Y-1, X-1, T)."""
    gx = np.angle(np.exp(1j * (phase[:, 1:, :] - phase[:, :-1, :])))[:-1]
    gy = np.angle(np.exp(1j * (phase[1:, :, :] - phase[:-1, :, :])))[:, :-1]
    return gx / PIXEL_MM, gy / PIXEL_MM


def region_pgd(gx, gy, region):
    """PGD and direction over time for the pixels in `region` (Y-1, X-1 bool).
    Same definition as detection.phase_gradient_detect, vectorised."""
    vx, vy = gx[region], gy[region]                 # (N, T)
    mx, my = vx.mean(0), vy.mean(0)
    mag = np.hypot(vx, vy).mean(0)
    pgd = np.hypot(mx, my) / np.maximum(mag, 1e-9)
    direction = np.degrees(np.arctan2(-my, -mx)) % 360
    return pgd, direction


def split_hemispheres(mask):
    """Find the mirror-symmetry axis of the mask (= midline) and split it.
    Returns (half1, half2, axis, centre, names, symmetry IoU). Image halves,
    not anatomical L/R."""
    ys, xs = np.nonzero(mask)
    best = None
    for axis in (("vertical", "horizontal") if MIDLINE == "auto" else (MIDLINE,)):
        c = xs.mean() if axis == "vertical" else ys.mean()
        idx = np.arange(mask.shape[1 if axis == "vertical" else 0])
        mirror_idx = np.clip(np.round(2 * c - idx).astype(int), 0, len(idx) - 1)
        mirrored = mask[:, mirror_idx] if axis == "vertical" else mask[mirror_idx, :]
        iou = (mask & mirrored).sum() / max(1, (mask | mirrored).sum())
        if best is None or iou > best[0]:
            best = (iou, axis, c)
    iou, axis, c = best
    yy, xx = np.mgrid[0:mask.shape[0], 0:mask.shape[1]]
    pos = xx if axis == "vertical" else yy
    names = ("image-left", "image-right") if axis == "vertical" else ("image-top", "image-bottom")
    return (mask & (pos < c), mask & (pos > c), axis, c, names, iou)
