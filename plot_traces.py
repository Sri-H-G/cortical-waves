"""
plot_traces.py
Time traces of JEDI (voltage) and mCherry (blood flow) from the SAME spot,
plus their power spectra, to check whether a rhythm (e.g. 8 Hz) is neural
or hemodynamic (heartbeat ~8-13 Hz in mice, breathing ~2-4 Hz).

Click anywhere on the brain picture to pick a spot (a 3x3-pixel ROI).
Press "a" for the whole-cortex average instead. Press "s" to save a PNG.

Panels (right side, same time axis):
  1. JEDI  -dF/F (full band, 0.5 Hz high-pass only)
  2. mCherry dF/F (full band, 0.5 Hz high-pass only)
  3. both band-passed (default 6-10 Hz), each scaled to its own max so the
     timing can be compared
  4. power spectra of both channels (log scale), band of interest shaded.
     A sharp mCherry peak = heartbeat; its frequency is printed.

Run:
  python plot_traces.py                          (first .mat in data/EMXJ19_0321_2022)
  python plot_traces.py data/EMXJ19_0321_2022/EMXJ19_0321-010.mat
  python plot_traces.py data/EMXJ19_0321_2022 --trial 10
  python plot_traces.py <file.mat or folder> 6 10   (choose the band)
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, welch

FS = 200
ROI_HALF = 1                      # 1 -> 3x3 pixels
JEDI_KEY, MCH_KEY = "datBRLSreg", "imAdetrended"
DEFAULT_FOLDER = "data/EMXJ19_0321_2022"     # has both JEDI and mCherry


def load(path, key):
    import h5py
    with h5py.File(path, "r") as f:
        if key not in f:
            return None, list(f.keys())
        raw = f[key][:]
    return np.nan_to_num(np.transpose(raw, (1, 2, 0)).astype(float)), None


def highpass(x, hz=0.5):
    b, a = butter(3, hz / (FS / 2), btype="high")
    return filtfilt(b, a, x, axis=-1)


def bandpass(x, lo, hi):
    b, a = butter(3, [lo / (FS / 2), hi / (FS / 2)], btype="band")
    return filtfilt(b, a, x, axis=-1)


def resolve_path(target, trial=None):
    """A .mat file is used as is. A folder -> the file whose trial number
    (the digits before .mat) is `trial`, or the first .mat if no trial."""
    if os.path.isfile(target):
        return target
    if not os.path.isdir(target):
        raise SystemExit(f"not a file or folder: {target}")
    files = sorted(glob.glob(os.path.join(target, "*.mat")))
    if not files:
        raise SystemExit(f"no .mat files in {target}")
    if trial is None:
        return files[0]
    for f in files:
        m = re.search(r"(\d+)\.mat$", f)
        if m and int(m.group(1)) == trial:
            return f
    nums = [re.search(r"(\d+)\.mat$", f).group(1) for f in files if re.search(r"(\d+)\.mat$", f)]
    raise SystemExit(f"trial {trial} not in {target} (trials: {', '.join(nums)})")


def main():
    ap = argparse.ArgumentParser(description="JEDI vs mCherry traces and spectra")
    ap.add_argument("target", nargs="?", default=DEFAULT_FOLDER,
                    help=".mat file or folder (default: first file in %(default)s)")
    ap.add_argument("band", nargs="*", type=float, help="lo_hz hi_hz (default 6 10)")
    ap.add_argument("--trial", type=int, help="trial number when target is a folder")
    ap.add_argument("--save", action="store_true", help="save traces_test.png and exit")
    a = ap.parse_intermixed_args()
    path = resolve_path(a.target, a.trial)
    lo, hi = (a.band[0], a.band[1]) if len(a.band) >= 2 else (6.0, 10.0)
    print("file:", path)

    jedi, _ = load(path, JEDI_KEY)
    if jedi is None:
        raise SystemExit(f"{JEDI_KEY} not found in {path}")
    jedi = -jedi                                   # plot -dF/F like the other scripts
    mch, keys = load(path, MCH_KEY)
    if mch is None:
        print(f"NOTE: no '{MCH_KEY}' (mCherry) in this file (has: {keys}). "
              f"EMXJ21 files probably have JEDI only; use an EMXJ19 file.")
    if mch is not None and mch.shape != jedi.shape:
        print(f"NOTE: mCherry shape {mch.shape} differs from JEDI {jedi.shape}")

    ny, nx, nt = jedi.shape
    t = np.arange(nt) / FS
    valid = jedi.std(axis=2) > 0                   # pixels that carry signal
    S = {"roi": None}

    fig = plt.figure(figsize=(15, 8.5))
    fig.suptitle(os.path.basename(path), fontsize=12)
    ax_img = fig.add_axes([0.03, 0.30, 0.25, 0.50])
    ax_j = fig.add_axes([0.35, 0.76, 0.62, 0.17])
    ax_m = fig.add_axes([0.35, 0.55, 0.62, 0.17], sharex=ax_j)
    ax_b = fig.add_axes([0.35, 0.34, 0.62, 0.17], sharex=ax_j)
    ax_p = fig.add_axes([0.35, 0.06, 0.40, 0.21])
    ax_txt = fig.add_axes([0.78, 0.06, 0.20, 0.21]); ax_txt.axis("off")

    std_map = np.where(valid, jedi.std(axis=2), np.nan)
    ax_img.imshow(std_map, cmap="viridis")
    ax_img.set_title("JEDI variability (click a spot;\n'a' = whole cortex, 's' = save)", fontsize=9)
    ax_img.set_xticks([]); ax_img.set_yticks([])
    marker, = ax_img.plot([], [], "rs", ms=9, mfc="none", mew=2)
    txt = ax_txt.text(0, 1, "", va="top", fontsize=9, family="monospace")

    def roi_trace(data, roi):
        if roi is None:
            return data[valid].mean(axis=0)
        y, x = roi
        sl = data[max(0, y - ROI_HALF):y + ROI_HALF + 1, max(0, x - ROI_HALF):x + ROI_HALF + 1]
        return sl.reshape(-1, nt).mean(axis=0)

    def update():
        roi = S["roi"]
        label = "whole cortex" if roi is None else f"ROI at row {roi[0]}, col {roi[1]} (3x3 px)"
        if roi is None:
            marker.set_data([], [])
        else:
            marker.set_data([roi[1]], [roi[0]])
        for a in (ax_j, ax_m, ax_b, ax_p):
            a.clear()
        j = highpass(roi_trace(jedi, roi))
        ax_j.plot(t, j, color="tab:green", lw=0.7)
        ax_j.set_ylabel("JEDI\n-dF/F", fontsize=8)
        ax_j.set_title(label, fontsize=10)
        jb = bandpass(j, lo, hi)
        ax_b.plot(t, jb / (np.abs(jb).max() + 1e-12), color="tab:green", lw=0.8, label="JEDI")
        f, pj = welch(j, FS, nperseg=512)
        ax_p.semilogy(f, pj, color="tab:green", label="JEDI")
        lines = [label, ""]
        band = (f >= lo) & (f <= hi)
        lines.append(f"JEDI {lo:.0f}-{hi:.0f} Hz power: {100 * pj[band].sum() / pj[f >= 0.5].sum():.1f}%")
        if mch is not None:
            m = highpass(roi_trace(mch, roi))
            ax_m.plot(t, m, color="tab:purple", lw=0.7)
            mb = bandpass(m, lo, hi)
            ax_b.plot(t, mb / (np.abs(mb).max() + 1e-12), color="tab:purple", lw=0.8,
                      alpha=0.8, label="mCherry")
            fm, pm = welch(m, FS, nperseg=512)
            ax_p.semilogy(fm, pm, color="tab:purple", label="mCherry")
            hb = (fm >= 5) & (fm <= 15)
            peak = fm[hb][np.argmax(pm[hb])]
            lines.append(f"mCh  {lo:.0f}-{hi:.0f} Hz power: {100 * pm[band].sum() / pm[fm >= 0.5].sum():.1f}%")
            lines.append(f"mCherry peak 5-15 Hz: {peak:.1f} Hz")
            lines.append("  (sharp peak = heartbeat?)")
            r = np.corrcoef(jb, mb)[0, 1]
            lines.append(f"corr of {lo:.0f}-{hi:.0f} Hz traces: {r:+.2f}")
            lines.append("  (near 0 = JEDI rhythm is")
            lines.append("   not blood flow)")
        else:
            ax_m.text(0.5, 0.5, "no mCherry in this file", ha="center", va="center",
                      transform=ax_m.transAxes, color="0.4")
        ax_m.set_ylabel("mCherry\ndF/F", fontsize=8)
        ax_b.set_ylabel(f"{lo:.0f}-{hi:.0f} Hz\n(scaled)", fontsize=8)
        ax_b.set_xlabel("time from start of trial file (s)", fontsize=8)
        ax_b.legend(loc="upper right", fontsize=7)
        ax_p.axvspan(lo, hi, color="orange", alpha=0.2)
        ax_p.set_xlim(0.5, 60)
        ax_p.set_xlabel("frequency (Hz)", fontsize=8)
        ax_p.set_ylabel("power", fontsize=8)
        ax_p.legend(fontsize=7)
        for a in (ax_j, ax_m, ax_b, ax_p):
            a.tick_params(labelsize=7)
        txt.set_text("\n".join(lines))
        fig.canvas.draw_idle()

    def on_click(ev):
        if ev.inaxes is ax_img and ev.xdata is not None:
            y, x = int(round(ev.ydata)), int(round(ev.xdata))
            if 0 <= y < ny and 0 <= x < nx and valid[y, x]:
                S["roi"] = (y, x)
                update()

    def on_key(ev):
        if ev.key == "a":
            S["roi"] = None
            update()
        elif ev.key == "s":
            name = os.path.splitext(os.path.basename(path))[0]
            roi = "all" if S["roi"] is None else f"r{S['roi'][0]}c{S['roi'][1]}"
            out = f"traces_{name}_{roi}.png"
            fig.savefig(out, dpi=120)
            print("saved", out)

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    update()
    if "--save" in sys.argv:
        fig.savefig("traces_test.png", dpi=80)
    else:
        plt.show()


if __name__ == "__main__":
    main()