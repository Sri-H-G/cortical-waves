"""
check_mcherry.py
Sanity check of the mCherry channel ('imAdetrended') against JEDI
('datBRLSreg') for one EMXJ19 trial:

  1. shapes, NaN fraction, min / max / mean / std of both channels
     -> is mCherry dF/F (values around 0, small) or raw camera units?
  2. does the mCherry signal map line up with JEDI? "Signal pixels" = the
     most variable pixels (same rough-mask rule as detection._variance_mask,
     NaN pixels excluded). IoU of JEDI's signal pixels with mCherry's as
     stored, transposed, rotated and flipped (all 8 orientations).
  3. whole-cortex power spectrum of both channels; is there a sharp mCherry
     peak at 8-13 Hz (mouse heartbeat)?

Saves check_mcherry_<trial>.png (3 panels).

Run:
  python check_mcherry.py                                   (first EMXJ19 trial)
  python check_mcherry.py data/EMXJ19_0321_2022/EMXJ19_0321-010.mat
"""
import glob
import os
import sys
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage
from scipy.signal import welch

FS = 200
DEFAULT_FOLDER = "data/EMXJ19_0321_2022"
HEART_BAND = (8.0, 13.0)


def load_raw(path, key):
    import h5py
    with h5py.File(path, "r") as f:
        return np.transpose(f[key][:], (1, 2, 0)).astype(float)   # (Y, X, T)


def describe(name, a):
    fin = a[np.isfinite(a)]
    nan_px = np.isnan(a).all(axis=2).sum()
    print(f"{name:8s} shape {a.shape}  NaN {100 * np.isnan(a).mean():5.1f}% "
          f"({nan_px} all-NaN pixels)  min {fin.min():10.4g}  max {fin.max():10.4g}  "
          f"mean {fin.mean():10.4g}  std {fin.std():10.4g}")
    # per-pixel temporal stats: dF/F should have a per-pixel mean near 0
    pix_mean = np.nanmean(a, axis=2)
    pix_std = np.nanstd(a, axis=2)
    ok = np.isfinite(pix_mean)
    print(f"{'':8s} per-pixel mean over time: median {np.median(pix_mean[ok]):.4g}, "
          f"per-pixel std: median {np.median(pix_std[ok]):.4g}, "
          f"std/|mean| median {np.median(pix_std[ok] / np.maximum(np.abs(pix_mean[ok]), 1e-12)):.3g}")


def signal_pixels(a, keep_fraction=0.56):
    """Most variable `keep_fraction` of the non-NaN pixels (largest blob,
    holes filled). Returns (bool map, std map with NaN outside)."""
    std = np.nanstd(a, axis=2)
    valid = np.isfinite(std) & (std > 0)
    thr = np.percentile(std[valid], 100 * (1 - keep_fraction))
    m = ndimage.binary_fill_holes(valid & (std > thr))
    lab, n = ndimage.label(m)
    if n > 1:
        m = lab == (1 + int(np.argmax(ndimage.sum(m, lab, range(1, n + 1)))))
    return m & valid, np.where(valid, std, np.nan)


ORIENTS = [("as stored", lambda m: m),
           ("transposed", lambda m: m.T),
           ("rot90", lambda m: np.rot90(m, 1)),
           ("rot180", lambda m: np.rot90(m, 2)),
           ("rot270", lambda m: np.rot90(m, 3)),
           ("flipud", np.flipud),
           ("fliplr", np.fliplr),
           ("anti-transposed", lambda m: np.rot90(m, 2).T)]


def iou(a, b):
    return (a & b).sum() / max(1, (a | b).sum())


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    path = args[0] if args else sorted(glob.glob(os.path.join(DEFAULT_FOLDER, "*.mat")))[0]
    name = os.path.splitext(os.path.basename(path))[0]
    print("file:", path)
    jedi = -load_raw(path, "datBRLSreg")               # -dF/F like everywhere else
    try:
        mch = load_raw(path, "imAdetrended")
    except KeyError:
        raise SystemExit("this file has no 'imAdetrended' (mCherry); use an EMXJ19 file")

    print("\n1) VALUES")
    describe("JEDI", jedi)
    describe("mCherry", mch)
    fin = mch[np.isfinite(mch)]
    looks_dff = abs(np.median(np.nanmean(mch, axis=2))) < 1 and fin.std() < 50
    verdict = ("looks like dF/F (values near 0)" if looks_dff else
               "looks like RAW camera units (large, positive, not centred on 0) -> NOT dF/F")
    print(f"=> mCherry {verdict}")

    print("\n2) ALIGNMENT (IoU of signal pixels, JEDI vs transformed mCherry)")
    # raw-unit std mostly tracks brightness, so compare mCherry as dF/F
    # (F / F0 - 1, F0 = each pixel's mean over the trial)
    with np.errstate(invalid="ignore", divide="ignore"):
        mch_dff = mch / np.nanmean(mch, axis=2, keepdims=True) - 1
    jm, jstd = signal_pixels(jedi)
    mm, mstd = signal_pixels(mch_dff)
    rows, cols = np.nonzero(np.isfinite(mch).all(axis=2))
    print(f"  mCherry non-NaN area: rows {rows.min()}-{rows.max()}, cols {cols.min()}-{cols.max()} "
          f"({len(rows)} px) vs JEDI {int(np.isfinite(jedi).all(axis=2).sum())} px")
    j_valid = np.isfinite(jedi).all(axis=2)
    m_valid = np.isfinite(mch).all(axis=2)
    res = []
    for oname, fn in ORIENTS:
        res.append((oname, iou(jm, fn(mm)), iou(j_valid, fn(m_valid))))
        print(f"  {oname:16s} signal-pixel IoU {res[-1][1]:.2f}   non-NaN footprint IoU {res[-1][2]:.2f}")
    best = max(res, key=lambda r: r[1])
    print(f"=> best: {best[0]} (IoU {best[1]:.2f}); as stored: {res[0][1]:.2f}")

    print("\n3) SPECTRA (whole cortex = pixels valid in both channels)")
    both = j_valid & m_valid
    jt = np.nanmean(jedi[both], axis=0)
    mt = np.nanmean(mch[both], axis=0)
    jt, mt = jt - jt.mean(), mt - mt.mean()
    f, pj = welch(jt, FS, nperseg=512)
    _, pm = welch(mt, FS, nperseg=512)
    hb = (f >= HEART_BAND[0]) & (f <= HEART_BAND[1])
    ref = (f >= 4) & (f <= 20) & ~hb
    peak_f = f[hb][np.argmax(pm[hb])]
    prominence = pm[hb].max() / np.median(pm[ref])
    is_peak = prominence > 3
    print(f"  mCherry max in {HEART_BAND[0]:.0f}-{HEART_BAND[1]:.0f} Hz at {peak_f:.1f} Hz, "
          f"{prominence:.1f}x the median 4-20 Hz power outside that band")
    print(f"=> heartbeat peak at 8-13 Hz: {'YES' if is_peak else 'NO clear peak'} "
          f"(threshold: >3x)")
    jpk = f[hb][np.argmax(pj[hb])]
    print(f"  JEDI max in that band at {jpk:.1f} Hz")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8))
    ax[0].imshow(jstd, cmap="viridis")
    ax[0].contour(jm, levels=[0.5], colors="w", linewidths=1)
    ax[0].set_title(f"JEDI per-pixel std (-dF/F)\nwhite = signal pixels", fontsize=10)
    ax[1].imshow(mstd, cmap="magma")
    ax[1].contour(jm, levels=[0.5], colors="c", linewidths=1)
    ax[1].contour(mm, levels=[0.5], colors="w", linewidths=1, linestyles="--")
    ax[1].set_title(f"mCherry per-pixel std (as dF/F = F/F0 - 1)\ncyan = JEDI signal, white dashed = mCherry signal\n"
                    f"IoU as stored {res[0][1]:.2f}; best {best[0]} {best[1]:.2f}", fontsize=9)
    for a in ax[:2]:
        a.set_xticks([]); a.set_yticks([])
    ax[2].semilogy(f, pj / pj.sum(), color="tab:green", label="JEDI")
    ax[2].semilogy(f, pm / pm.sum(), color="tab:purple", label="mCherry")
    ax[2].axvspan(*HEART_BAND, color="orange", alpha=0.2, label="8-13 Hz (heartbeat?)")
    ax[2].axvline(peak_f, color="tab:purple", ls=":", lw=1)
    ax[2].set_xlim(0.5, 60)
    ax[2].set_xlabel("frequency (Hz)")
    ax[2].set_ylabel("power (normalised)")
    ax[2].set_title(f"whole-cortex spectra; mCherry 8-13 Hz max {peak_f:.1f} Hz "
                    f"({prominence:.1f}x)", fontsize=10)
    ax[2].legend(fontsize=8)
    fig.suptitle(f"{name}: mCherry {verdict}", fontsize=11)
    fig.tight_layout()
    out = f"check_mcherry_{name}.png"
    fig.savefig(out, dpi=110)
    print("\nsaved", out)


if __name__ == "__main__":
    main()
