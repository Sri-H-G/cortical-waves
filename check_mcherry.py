"""
check_mcherry.py
Sanity check of the mCherry channel ('imAdetrended') against JEDI
('datBRLSreg') for EMXJ19 trials:

  1. VALUES: shapes, NaN fraction, min / max / mean / std of both channels
     (imAdetrended is raw camera units, so it is converted to F/F0 - 1 per
     pixel, F0 = mean over valid frames).
  2. ALIGNMENT, heartbeat test: band-pass both channels at the mCherry
     heartbeat (peak in 8-14 Hz, +/- 1.5 Hz). For each transform of mCherry
     (as stored, transpose, rot90 k=1..3, flipud, fliplr) and each integer
     shift dx, dy in -5..5: score = mean over pixels valid in both channels of
     |corr(JEDI trace, mCherry trace)| at the same pixel.
     Chance level: the same score with mCherry shifted 2.5 s in time.
     Second variant: the same after removing each channel's shared
     (cortex-mean) heartbeat, so only LOCAL structure can score.
     If the best transform / shift is not clearly above chance the test is
     UNINFORMATIVE (it cannot confirm or reject alignment).
     NOTE: the earlier version compared std maps; those differ between a
     voltage and a blood-flow signal even when the pixels are aligned, so
     its "misaligned" verdict was not valid.
  3. NaN FOOTPRINT: where imAdetrended is NaN, and whether datBRLSreg is
     NaN / zero in the same places, with the JEDI session mask outline.
  4. SPECTRA: is there a heartbeat peak in mCherry?

Saves results/mcherry/check_mcherry_<trial>.png (values + spectra),
..._alignment.png (score maps) and ..._footprint.png.

Run:
  python check_mcherry.py                 (all EMXJ19 trials + summary table)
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
from scipy.signal import butter, filtfilt, welch

FS = 200
DEFAULT_FOLDER = "data/EMXJ19_0321_2022"
OUT_DIR = "results/mcherry"
HEART_SEARCH = (8.0, 14.0)
HEART_HALF = 1.5
MAX_SHIFT = 5
NULL_LAG_S = 2.5
TRANSFORMS = [("as stored", lambda a: a),
              ("transpose", lambda a: np.swapaxes(a, 0, 1)),
              ("rot90 k=1", lambda a: np.rot90(a, 1)),
              ("rot90 k=2", lambda a: np.rot90(a, 2)),
              ("rot90 k=3", lambda a: np.rot90(a, 3)),
              ("flipud", lambda a: a[::-1]),
              ("fliplr", lambda a: a[:, ::-1])]


def load_raw(path, key):
    import h5py
    with h5py.File(path, "r") as f:
        return np.transpose(f[key][:], (1, 2, 0)).astype(float)   # (Y, X, T)


def mcherry_dff(mch):
    """F / F0 - 1 per pixel, F0 = mean over that pixel's valid frames.
    Pixels with no valid frames or F0 <= 0 -> NaN (never 0)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        f0 = np.nanmean(mch, axis=2, keepdims=True)
        dff = mch / f0 - 1
    dff[~np.isfinite(f0[:, :, 0]) | (f0[:, :, 0] <= 0)] = np.nan
    return dff


def describe(name, a):
    fin = a[np.isfinite(a)]
    nan_px = np.isnan(a).all(axis=2).sum()
    print(f"  {name:8s} shape {a.shape}  NaN {100 * np.isnan(a).mean():5.1f}% "
          f"({nan_px} all-NaN pixels)  min {fin.min():10.4g}  max {fin.max():10.4g}  "
          f"mean {fin.mean():10.4g}  std {fin.std():10.4g}")


def shifted(a, dx, dy, fill):
    """out(y, x) = a(y + dy, x + dx); outside -> fill."""
    out = np.full_like(a, fill)
    ny, nx = a.shape[:2]
    out[max(0, -dy):ny - max(0, dy), max(0, -dx):nx - max(0, dx)] = \
        a[max(0, dy):ny - max(0, -dy), max(0, dx):nx - max(0, -dx)]
    return out


def unit_traces(x):
    return x / np.sqrt((x ** 2).sum(axis=2, keepdims=True) + 1e-30)


def remove_shared(x, valid):
    g = x[valid].mean(0)
    g = g / np.sqrt((g ** 2).sum() + 1e-30)
    return x - (x * g).sum(axis=2, keepdims=True) * g


def score_maps(Jn, jv, Mn, mv, min_px=100):
    """{transform: (2S+1, 2S+1) map of mean |r|}, rows = dy, cols = dx."""
    out = {}
    for name, fn in TRANSFORMS:
        Mt, mvt = fn(Mn), fn(mv)
        S = np.full((2 * MAX_SHIFT + 1,) * 2, np.nan)
        for iy, dy in enumerate(range(-MAX_SHIFT, MAX_SHIFT + 1)):
            for ix, dx in enumerate(range(-MAX_SHIFT, MAX_SHIFT + 1)):
                v = jv & shifted(mvt, dx, dy, False)
                if v.sum() >= min_px:
                    S[iy, ix] = np.abs((Jn[v] * shifted(Mt, dx, dy, 0.0)[v]).sum(1)).mean()
        out[name] = S
    return out


def best_of(maps):
    name, S = max(maps.items(), key=lambda kv: np.nanmax(kv[1]))
    iy, ix = np.unravel_index(np.nanargmax(S), S.shape)
    allv = np.concatenate([m[np.isfinite(m)] for m in maps.values()])
    stored = maps["as stored"][MAX_SHIFT, MAX_SHIFT]
    rank = int((allv > stored).sum()) + 1
    return dict(name=name, dx=ix - MAX_SHIFT, dy=iy - MAX_SHIFT, score=float(S[iy, ix]),
                stored=float(stored), rank=rank, n=len(allv))


def check(path, verbose=True):
    import wave_core as wc
    name = os.path.splitext(os.path.basename(path))[0]
    jedi = -load_raw(path, "datBRLSreg")               # -dF/F like everywhere else
    try:
        mch = load_raw(path, "imAdetrended")
    except KeyError:
        raise SystemExit(f"{path} has no 'imAdetrended' (mCherry); use an EMXJ19 file")
    p = print if verbose else (lambda *a, **k: None)
    p(f"\n===== {name} =====\n1) VALUES")
    describe("JEDI", jedi) if verbose else None
    describe("mCherry", mch) if verbose else None
    dff = mcherry_dff(mch)
    jv = np.isfinite(jedi).all(axis=2)
    mv = np.isfinite(dff).all(axis=2)
    both = jv & mv

    # heartbeat frequency from mCherry
    mt = np.nanmean(dff[mv], axis=0)
    f, pm = welch(mt - mt.mean(), FS, nperseg=512)
    jt = np.nanmean(jedi[both], axis=0)
    _, pj = welch(jt - jt.mean(), FS, nperseg=512)
    hb = (f >= HEART_SEARCH[0]) & (f <= HEART_SEARCH[1])
    peak = float(f[hb][np.argmax(pm[hb])])
    ref = (f >= 4) & (f <= 20) & ~hb
    prominence = float(pm[hb].max() / np.median(pm[ref]))

    p(f"2) ALIGNMENT (heartbeat {peak:.1f} +/- {HEART_HALF} Hz, mean |r| per pixel, "
      f"{len(TRANSFORMS)} transforms x {(2 * MAX_SHIFT + 1) ** 2} shifts)")
    b, a = butter(3, [(peak - HEART_HALF) / (FS / 2), (peak + HEART_HALF) / (FS / 2)], "band")
    Jb = filtfilt(b, a, np.where(jv[:, :, None], jedi, 0.0), axis=2)   # invalid pixels never scored
    Mb = filtfilt(b, a, np.where(mv[:, :, None], dff, 0.0), axis=2)
    maps = score_maps(unit_traces(Jb), jv, unit_traces(Mb), mv)
    lag = int(NULL_LAG_S * FS)
    null = float(np.abs((unit_traces(Jb)[both] *
                         np.roll(unit_traces(Mb), lag, axis=2)[both]).sum(1)).mean())
    B = best_of(maps)
    maps_loc = score_maps(unit_traces(remove_shared(Jb, jv)), jv,
                          unit_traces(remove_shared(Mb, mv)), mv)
    null_loc = float(np.abs((unit_traces(remove_shared(Jb, jv))[both] *
                             np.roll(unit_traces(remove_shared(Mb, mv)), lag, axis=2)[both])
                            .sum(1)).mean())
    BL = best_of(maps_loc)
    informative = B["name"] == "as stored" and (B["dx"], B["dy"]) == (0, 0) and B["score"] > 1.5 * null
    verdict = ("CONFIRMS alignment (as stored, shift 0,0)" if informative else
               "UNINFORMATIVE: no transform/shift stands out; cannot confirm or reject alignment")
    for lab, BB, nl in (("raw", B, null), ("shared heartbeat removed", BL, null_loc)):
        p(f"  {lab:25s} best {BB['name']} dx={BB['dx']:+d} dy={BB['dy']:+d} score {BB['score']:.3f} | "
          f"as stored (0,0) {BB['stored']:.3f}, rank {BB['rank']}/{BB['n']} | chance (time-shifted) {nl:.3f}")
    p(f"  => {verdict}")

    # 3) NaN footprint
    j_nan = np.isnan(jedi).all(axis=2)
    j_zero = (np.nan_to_num(jedi) == 0).all(axis=2) & ~j_nan
    m_nan = np.isnan(mch).all(axis=2)
    m_part = np.isnan(mch).any(axis=2) & ~m_nan
    m_zero = (np.nan_to_num(mch) == 0).all(axis=2) & ~m_nan
    rows, cols = np.nonzero(~m_nan)
    mask = wc.session_mask(wc.list_files(os.path.dirname(path)), wc.mask_png_for(os.path.dirname(path)),
                           verbose=False)
    fp = dict(j_nan=int(j_nan.sum()), j_zero=int(j_zero.sum()), m_nan=int(m_nan.sum()),
              m_partial=int(m_part.sum()), m_zero=int(m_zero.sum()),
              both_nan=int((j_nan & m_nan).sum()), m_rect=(rows.min(), rows.max(), cols.min(), cols.max()),
              mask_px=int(mask.sum()), mask_no_mch=int((mask & ~mv).sum()),
              mask_both=int((mask & both).sum()))
    p("3) NaN FOOTPRINT")
    p(f"  mCherry NaN: {fp['m_nan']} px (partly-NaN pixels: {fp['m_partial']}), all-zero: {fp['m_zero']} px; "
      f"data only in rows {fp['m_rect'][0]}-{fp['m_rect'][1]}, cols {fp['m_rect'][2]}-{fp['m_rect'][3]}")
    p(f"  JEDI NaN: {fp['j_nan']} px, all-zero: {fp['j_zero']} px; NaN in both: {fp['both_nan']} px")
    p(f"  JEDI session mask: {fp['mask_px']} px, {fp['mask_both']} valid in both channels, "
      f"{fp['mask_no_mch']} without mCherry data")
    p(f"4) SPECTRA: mCherry max in {HEART_SEARCH[0]:.0f}-{HEART_SEARCH[1]:.0f} Hz at {peak:.1f} Hz, "
      f"{prominence:.1f}x the median 4-20 Hz power outside it -> heartbeat peak: "
      f"{'YES' if prominence > 3 else 'NO'}")

    os.makedirs(OUT_DIR, exist_ok=True)
    # figure 1: values + spectra
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8))
    ax[0].imshow(np.where(jv, np.nanstd(jedi, axis=2), np.nan), cmap="viridis")
    ax[0].set_title("JEDI per-pixel std (-dF/F)", fontsize=10)
    ax[1].imshow(np.where(mv, np.nanstd(dff, axis=2), np.nan), cmap="magma")
    ax[1].set_title("mCherry per-pixel std (F/F0 - 1)\n(different signals: std maps are NOT "
                    "an alignment test)", fontsize=9)
    for a_ in ax[:2]:
        a_.contour(mask, levels=[0.5], colors="c", linewidths=1)
        a_.set_xticks([]); a_.set_yticks([])
    ax[2].semilogy(f, pj / pj.sum(), color="tab:green", label="JEDI")
    ax[2].semilogy(f, pm / pm.sum(), color="tab:purple", label="mCherry")
    ax[2].axvspan(peak - HEART_HALF, peak + HEART_HALF, color="orange", alpha=0.25,
                  label=f"heartbeat band {peak - HEART_HALF:.1f}-{peak + HEART_HALF:.1f} Hz")
    ax[2].set_xlim(0.5, 60); ax[2].set_xlabel("frequency (Hz)"); ax[2].set_ylabel("power (normalised)")
    ax[2].set_title(f"whole-cortex spectra; mCherry peak {peak:.1f} Hz ({prominence:.0f}x)", fontsize=10)
    ax[2].legend(fontsize=8)
    fig.suptitle(f"{name}: imAdetrended is raw camera units (converted to F/F0 - 1)", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, f"check_mcherry_{name}.png"), dpi=110)
    plt.close(fig)

    # figure 2: alignment score maps
    allv = np.concatenate([m[np.isfinite(m)] for m in maps.values()] + [[null]])
    vmin, vmax = min(allv), max(allv)
    fig, axs = plt.subplots(2, len(TRANSFORMS), figsize=(18, 5.6))
    for row, (mp, BB, nl, lab) in enumerate(((maps, B, null, "raw"),
                                             (maps_loc, BL, null_loc, "shared heartbeat removed"))):
        lo = min(np.nanmin(m) for m in mp.values()); hi = max(np.nanmax(m) for m in mp.values())
        for k, (tn, _) in enumerate(TRANSFORMS):
            a_ = axs[row, k]
            im = a_.imshow(mp[tn], cmap="viridis", vmin=min(lo, nl), vmax=hi,
                           extent=(-MAX_SHIFT - .5, MAX_SHIFT + .5, MAX_SHIFT + .5, -MAX_SHIFT - .5))
            a_.plot(0, 0, "w+", ms=8)
            if tn == BB["name"]:
                a_.plot(BB["dx"], BB["dy"], "o", mfc="none", mec="r", ms=10, mew=2)
            a_.set_title(f"{tn}\n(0,0) {mp[tn][MAX_SHIFT, MAX_SHIFT]:.3f}, max {np.nanmax(mp[tn]):.3f}",
                         fontsize=8)
            a_.tick_params(labelsize=6)
            if k == 0:
                a_.set_ylabel(f"{lab}\ndy", fontsize=8)
            if row == 1:
                a_.set_xlabel("dx", fontsize=8)
        fig.colorbar(im, ax=axs[row].tolist(), fraction=0.01, pad=0.01,
                     label=f"mean |r| (chance {nl:.3f})")
    fig.suptitle(f"{name}: heartbeat-band ({peak:.1f} Hz) correlation, JEDI vs transformed + shifted "
                 f"mCherry (red circle = best, + = no shift). {verdict}", fontsize=10)
    fig.savefig(os.path.join(OUT_DIR, f"check_mcherry_{name}_alignment.png"), dpi=100)
    plt.close(fig)

    # figure 3: NaN footprint
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.6))
    for a_, img, ttl in ((axs[0], j_nan, f"JEDI (datBRLSreg) all-NaN: {fp['j_nan']} px"),
                         (axs[1], m_nan, f"mCherry (imAdetrended) all-NaN: {fp['m_nan']} px"),
                         (axs[2], 2 * m_nan + j_nan,
                          "overlay: 1 = JEDI NaN only, 2 = mCherry NaN only, 3 = both")):
        a_.imshow(img, cmap="Greys" if a_ is not axs[2] else "viridis", vmin=0)
        a_.contour(mask, levels=[0.5], colors="r", linewidths=1.2)
        a_.set_title(ttl, fontsize=9); a_.set_xticks([]); a_.set_yticks([])
    fig.suptitle(f"{name}: NaN footprints (red = JEDI session mask; {fp['mask_no_mch']} of "
                 f"{fp['mask_px']} mask px have no mCherry)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, f"check_mcherry_{name}_footprint.png"), dpi=110)
    plt.close(fig)
    return dict(name=name, peak=peak, prominence=prominence, B=B, null=null, BL=BL,
                null_loc=null_loc, informative=informative, fp=fp)


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    files = args or sorted(glob.glob(os.path.join(DEFAULT_FOLDER, "*.mat")))
    res = [check(f) for f in files]
    if len(res) > 1:
        print("\n===== SUMMARY =====")
        print("trial            HB Hz | raw: best (dx,dy) score / as-stored / chance | "
              "local: best / as-stored rank / chance | mCh NaN px, JEDI NaN px, both")
        for r in res:
            B, BL, fp = r["B"], r["BL"], r["fp"]
            print(f"{r['name']:16s} {r['peak']:5.1f} | {B['name']:9s} ({B['dx']:+d},{B['dy']:+d}) "
                  f"{B['score']:.3f} / {B['stored']:.3f} (rank {B['rank']}) / {r['null']:.3f} | "
                  f"{BL['name']:9s} ({BL['dx']:+d},{BL['dy']:+d}) {BL['score']:.3f} / rank {BL['rank']} / "
                  f"{r['null_loc']:.3f} | {fp['m_nan']}, {fp['j_nan']}, {fp['both_nan']}")
        print(f"alignment confirmed by the heartbeat test in {sum(r['informative'] for r in res)} "
              f"of {len(res)} trials")
    print(f"\nsaved PNGs to {OUT_DIR}/")


if __name__ == "__main__":
    main()
