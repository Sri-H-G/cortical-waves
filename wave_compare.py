"""
wave_compare.py
Side-by-side viewer with the fixes asked for at the 30 Oct lab meeting and
the 20 Nov meeting with Dieter.

TOP ROW (all three show the SAME frame):
  1. Raw signal (full bandwidth, only a 0.5 Hz high-pass to remove drift)
  2. Band A (e.g. 8 Hz)  -- band-passed signal + arrows
  3. Band B (e.g. 40 Hz) -- band-passed signal + arrows
  Every panel has a colour bar. Same colour map everywhere (RdBu_r):
    RED  = signal ABOVE that pixel's average
    BLUE = signal BELOW that pixel's average
  For JEDI (datBRLSreg) we plot -dF/F, so red = depolarised
  (ASSUMES the stored signal goes DOWN when cells depolarise; confirm with Dieter).
  White line = peak of the cycle (Hilbert phase = 0), i.e. the wavefront.
  The colours are the SIGNAL, not the phase.

CONTROLS added 3 Dec:
  Width A / Width B   = full band width in Hz (defaults 4 and 10), then Recompute
  Colour scale        = SHARED (default): all three panels use the raw signal's
                        colour limits, so a band shows its TRUE size relative to
                        the total activity (a weak 40 Hz band looks weak).
                        OWN: each panel stretched to its own 99th percentile.
  Speed               = frames advanced per Play tick (1 = slow motion, 2, 4)
  Mask                = ONE mask per dataset, built once from the JEDI channel
                        and reused for every trial and for mCherry. PNG masks
                        use the fixed orientation MASK_ORIENT (wave_core.py).

ARROWS on the band panels:
  big arrow per hemisphere  = PGD direction for that half of the cortex
                              (lime = above the shuffled control's 95th pct,
                               orange = weaker, none = no agreement)
  small black arrows        = LOCAL arrows on a grid (size set by "Grid" button).
                              Length = how well the pixels in that square agree.

BOTTOM:
  "% of activity in band"  = band power / full-band power, 0.5 s sliding window.
                             This answers "how much of the activity is in this band".
  PGD timelines            = whole cortex, each hemisphere, and the shuffled
                             control's 95th percentile (dashed). Above dashed = beats chance.
  Orange shading           = Dieter's window for this trial (if listed below).

Run:
  python wave_compare.py                         (uses DATASETS below; switch with
                                                  the "Dataset" button)
  python wave_compare.py data/EMXJ21_0321 data/masks/EMXJ21_20220406_true_mask.png
  python wave_compare.py data/EMXJ19_0321 auto   (no mask for this animal yet:
                                                  build a rough one from the data)
  python wave_compare.py --demo                  (synthetic test, no data needed)
"""
import os
import re
import sys

import numpy as np
import matplotlib
if "--save" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from scipy import ndimage
from scipy.ndimage import uniform_filter1d
from scipy.signal import hilbert

from detection import erode_mask, shuffle_pixels
from wave_core import (FS, EDGE_S, EMXJ21_MASK, CHANNELS, MASK_ORIENT,
                       load_channel, load_mcherry_dff, trial_window, session_mask, preprocess,
                       band_edges, bandpass, highpass, gradients, region_pgd,
                       split_hemispheres, list_files)

# ----------------------------------------------------------------- settings
# The "Dataset" button cycles through these. (name, folder, mask)
# mask = path to a mask PNG, or "auto" = rough mask built from the data.
# Folders that don't exist or have no .mat files are skipped.
# Shared settings (FS, PIXEL_MM, smoothing, MASK_ORIENT, Dieter's windows)
# live in wave_core.py.
DATASETS = [
    ("EMXJ21 0321 (Dieter's 8 Hz trials)", "data/EMXJ21_0321", EMXJ21_MASK),
    ("EMXJ21 0406", "data/EMXJ21_0406", EMXJ21_MASK),
    ("EMXJ19 0321", "data/EMXJ19_0321_2022", "auto"),
]
BAND_A_HZ, WIDTH_A_HZ = 8, 4     # centre and FULL width (Hz)
BAND_B_HZ, WIDTH_B_HZ = 40, 10
FRAC_WINDOW_S = 0.5         # window for "% of activity in band"
HEMI_MIN_PGD = 0.25         # draw a hemisphere arrow above this PGD
LOCAL_MIN_PGD = 0.5         # draw a local arrow above this local agreement
GRID_CHOICES = [0, 4, 6, 8]  # local-arrow grid size in pixels (0 = off)
PLAY_STEPS = [1, 2, 4]      # frames per Play tick (1 = slow motion)
PLAY_MS = 60

DEMO = "--demo" in sys.argv
args = [a for a in sys.argv[1:] if not a.startswith("--")]
if len(args) >= 1:              # a folder given on the command line goes first
    DATASETS.insert(0, (os.path.basename(os.path.normpath(args[0])), args[0],
                        args[1] if len(args) >= 2 else "auto"))


# ----------------------------------------------------------------- demo
def make_demo():
    """Synthetic test: an 8 Hz wave that runs in OPPOSITE directions in the two
    halves (mirror image), plus a 40 Hz wave in one direction. A single global
    arrow cancels out; the hemisphere arrows should not."""
    from wave_sim import make_block, make_mask
    mask = make_mask()
    left, _ = make_block("planar", freq_hz=8, speed_mm_s=20, direction_deg=180,
                         snr=2, seed=1, mask=mask, burst_start_s=2, burst_dur_s=4)
    right, _ = make_block("planar", freq_hz=8, speed_mm_s=20, direction_deg=0,
                          snr=2, seed=2, mask=mask, burst_start_s=2, burst_dur_s=4)
    gam, _ = make_block("planar", freq_hz=40, speed_mm_s=80, direction_deg=90,
                        snr=0.7, seed=3, mask=mask, burst_start_s=6, burst_dur_s=2)
    d = np.where((np.arange(50) < 25)[None, :, None], left, right) + gam
    return d, mask


# ----------------------------------------------------------------- analysis
def analyse_band(data, data_sh, emask49, halves49, hz, width):
    lo, hi = band_edges(hz, width)
    bp = bandpass(data, lo, hi)
    phase = np.angle(hilbert(bp, axis=2)).astype(np.float32)
    gx, gy = gradients(phase)
    bp_sh = bandpass(data_sh, lo, hi)
    gx_s, gy_s = gradients(np.angle(hilbert(bp_sh, axis=2)))
    n = data.shape[2]
    keep = np.zeros(n, bool)
    keep[int(EDGE_S * FS):n - int(EDGE_S * FS)] = True
    out = dict(hz=hz, width=width, lo=lo, hi=hi, bp=bp, phase=phase, gx=gx, gy=gy, pgd={}, dir={}, thr={})
    for name, reg in [("whole", emask49)] + list(zip(("h1", "h2"), halves49)):
        out["pgd"][name], out["dir"][name] = region_pgd(gx, gy, reg)
        p_s, _ = region_pgd(gx_s, gy_s, reg)
        out["thr"][name] = float(np.percentile(p_s[keep], 95))
    return out


def band_fraction(bp, full, emask):
    w = int(FRAC_WINDOW_S * FS)
    p_band = uniform_filter1d((bp[emask] ** 2).mean(0), w)
    p_full = uniform_filter1d((full[emask] ** 2).mean(0), w)
    return 100 * p_band / np.maximum(p_full, 1e-12), 100 * p_band.sum() / p_full.sum()


# ----------------------------------------------------------------- state
if DEMO:
    datasets = [("DEMO", None, None, ["DEMO (synthetic): 8 Hz mirror waves + 40 Hz burst"])]
else:
    datasets = []
    for name, folder, mask_png in DATASETS:
        fl = list_files(folder)
        if not fl:
            print(f"skipping dataset '{name}': no .mat files in {folder}")
            continue
        if mask_png != "auto" and not os.path.isfile(mask_png):
            print(f"dataset '{name}': mask {mask_png} not found, using auto mask")
            mask_png = "auto"
        datasets.append((name, folder, mask_png, fl))
    if not datasets:
        raise SystemExit("No data found in any DATASETS folder (or run: python wave_compare.py --demo)")


def first_trial(fl):
    """Start on Dieter's trial 59 if this dataset has it."""
    return next((i for i, f in enumerate(fl) if re.search(r"EMXJ21_0321-0*59\.mat$", f)), 0)


S = dict(ds=0, file_idx=first_trial(datasets[0][3]), channel="JEDI", nog=True, shuffled=False, grid_i=2,
         res=None, playing=False, busy=False, drawing=False, overlays=[],
         masks={},            # dataset index -> its ONE mask (built from JEDI, reused)
         cscale="SHARED", speed_i=1)

# ----------------------------------------------------------------- layout
fig = plt.figure(figsize=(16, 9.5))
fig.suptitle("", fontsize=12)
panel_x = [0.19, 0.45, 0.71]
axes_img, ims, cbars = [], [], []
for x in panel_x:
    a = fig.add_axes([x, 0.50, 0.20, 0.40])
    a.set_xticks([]); a.set_yticks([])
    im = a.imshow(np.zeros((50, 50)), cmap="RdBu_r", vmin=-1, vmax=1)
    cb = fig.colorbar(im, ax=a, fraction=0.046, pad=0.02)
    axes_img.append(a); ims.append(im); cbars.append(cb)

ax_frac = fig.add_axes([0.20, 0.33, 0.74, 0.11])
ax_pA = fig.add_axes([0.20, 0.20, 0.74, 0.11], sharex=ax_frac)
ax_pB = fig.add_axes([0.20, 0.07, 0.74, 0.11], sharex=ax_frac)
cursor = [a.axvline(0, color="k", lw=1) for a in (ax_frac, ax_pA, ax_pB)]

bx = 0.015
b_prev = Button(fig.add_axes([bx, 0.92, 0.065, 0.04]), "< Trial")
b_next = Button(fig.add_axes([bx + 0.075, 0.92, 0.065, 0.04]), "Trial >")
sl_A = Slider(fig.add_axes([bx + 0.035, 0.885, 0.10, 0.02]), "Band A", 2, 70,
              valinit=BAND_A_HZ, valstep=1)
sl_wA = Slider(fig.add_axes([bx + 0.035, 0.860, 0.10, 0.02]), "Width A", 1, 20,
               valinit=WIDTH_A_HZ, valstep=1)
sl_B = Slider(fig.add_axes([bx + 0.035, 0.830, 0.10, 0.02]), "Band B", 2, 70,
              valinit=BAND_B_HZ, valstep=1)
sl_wB = Slider(fig.add_axes([bx + 0.035, 0.805, 0.10, 0.02]), "Width B", 1, 20,
               valinit=WIDTH_B_HZ, valstep=1)
b_comp = Button(fig.add_axes([bx, 0.755, 0.14, 0.04]), "Recompute")
b_play = Button(fig.add_axes([bx, 0.71, 0.065, 0.04]), "Play")
b_speed = Button(fig.add_axes([bx + 0.075, 0.71, 0.065, 0.04]), "")
b_win = Button(fig.add_axes([bx, 0.665, 0.14, 0.04]), "8hz Burst")
b_grid = Button(fig.add_axes([bx, 0.62, 0.14, 0.04]), "")
b_cscale = Button(fig.add_axes([bx, 0.575, 0.14, 0.04]), "")
b_shared = Button(fig.add_axes([bx, 0.53, 0.14, 0.04]), "")
b_shuf = Button(fig.add_axes([bx, 0.485, 0.14, 0.04]), "")
b_chan = Button(fig.add_axes([bx, 0.44, 0.14, 0.04]), "")
b_save = Button(fig.add_axes([bx, 0.395, 0.14, 0.04]), "Save PNG")
b_ds = Button(fig.add_axes([bx, 0.35, 0.14, 0.04]), "")
ax_stat = fig.add_axes([bx, 0.01, 0.16, 0.33]); ax_stat.axis("off")
stat = ax_stat.text(0, 1, "", va="top", fontsize=7.3, family="monospace")
fr_sl = Slider(fig.add_axes([0.20, 0.015, 0.74, 0.02]), "Frame", 0, 2047, valinit=0, valstep=1)


def label_buttons():
    b_ds.label.set_text(f"Dataset: {datasets[S['ds']][0][:22]}")
    b_ds.label.set_fontsize(8)
    g = GRID_CHOICES[S["grid_i"]]
    b_grid.label.set_text(f"Local arrows: {'off' if g == 0 else f'{g} px grid'}")
    b_shared.label.set_text(f"Shared signal: {'REMOVED' if S['nog'] else 'KEPT'}")
    b_shuf.label.set_text(f"Data: {'SHUFFLED (control)' if S['shuffled'] else 'REAL'}")
    b_chan.label.set_text(f"Channel: {S['channel']}")
    b_cscale.label.set_text(f"Colour scale: {S['cscale']}")
    b_speed.label.set_text(f"Speed: {PLAY_STEPS[S['speed_i']]} fr")


# ----------------------------------------------------------------- compute
def compute(_=None):
    if S["busy"]:
        return
    S["busy"] = True
    S["playing"] = False
    b_play.label.set_text("Play")
    stat.set_text("Computing...\n(10-20 s)"); stat.set_color("black")
    fig.canvas.draw_idle(); plt.pause(0.001)
    try:
        ds_name, _, mask_png, files = datasets[S["ds"]]
        path = files[S["file_idx"]]
        if DEMO:
            raw, mask = make_demo()
            jmask = mask
        else:
            # ONE mask per dataset, from JEDI, reused for all trials and mCherry
            if S["ds"] not in S["masks"]:
                S["masks"][S["ds"]] = session_mask(files, mask_png, verbose=True)
            mask = jmask = S["masks"][S["ds"]]
            if S["channel"] == "mCherry":
                # F/F0 - 1 with NaN kept; analyse only pixels valid in BOTH channels
                dff, mvalid = load_mcherry_dff(path)
                if dff is None:
                    raise KeyError("no 'imAdetrended' (mCherry) in this file")
                jv = load_channel(path, "JEDI").std(axis=2) > 0
                mask = mask & mvalid & jv
                raw = np.where(mask[:, :, None], dff, 0.0)   # outside mask: weight 0
            else:
                raw = load_channel(path, S["channel"])
        emask = erode_mask(mask, 2)
        emask49 = emask[:-1, :-1]
        # hemispheres always from the JEDI session mask (same midline for both channels)
        h1, h2, axis, mid, names, sym = split_hemispheres(erode_mask(jmask, 2))
        h1, h2 = h1 & emask, h2 & emask
        halves49 = (h1[:-1, :-1], h2[:-1, :-1])

        real = preprocess(raw, mask, S["nog"])
        shuf = preprocess(shuffle_pixels(raw, mask, seed=0), mask, S["nog"])
        main = shuf if S["shuffled"] else real
        control = shuf          # threshold always comes from the shuffled data

        full = highpass(main)
        A = analyse_band(main, control, emask49, halves49, int(sl_A.val), float(sl_wA.val))
        B = analyse_band(main, control, emask49, halves49, int(sl_B.val), float(sl_wB.val))
        for band in (A, B):
            band["frac_t"], band["frac_all"] = band_fraction(band["bp"], full, emask)
        n = main.shape[2]
        win = None if DEMO else trial_window(path, n)
        S["res"] = dict(path=path, full=full, A=A, B=B, emask=emask, emask49=emask49,
                        halves=(h1, h2), axis=axis, mid=mid, names=names, sym=sym,
                        n=n, win=win)
        if win:
            a, b = win
            for band in (A, B):
                band["frac_win"] = band["frac_t"][a:b + 1].mean()
        setup_static()
        f0 = win[0] if win else int(np.nanargmax(A["pgd"]["h1"] + A["pgd"]["h2"]))
        fr_sl.valmax = n - 1
        fr_sl.ax.set_xlim(0, n - 1)
        fr_sl.eventson = False; fr_sl.set_val(f0); fr_sl.eventson = True
        draw(f0)
    except Exception as e:
        stat.set_text(f"ERROR:\n{e}"); stat.set_color("red")
        fig.canvas.draw_idle()
    finally:
        S["busy"] = False


def setup_static():
    R = S["res"]
    A, B, emask = R["A"], R["B"], R["emask"]
    unit = "-dF/F" if S["channel"] == "JEDI" else "dF/F (mCherry)"
    sources = [(R["full"], f"{unit}, full band"),
               (A["bp"], f"{unit}, {A['lo']:.0f}-{A['hi']:.0f} Hz"),
               (B["bp"], f"{unit}, {B['lo']:.0f}-{B['hi']:.0f} Hz")]
    # SHARED: every panel uses the raw (full-band) limits, so a band's amplitude
    # shows its true size relative to the total signal. OWN: each panel its own.
    shared_lim = float(np.percentile(np.abs(R["full"][emask]), 99)) or 1.0
    for a, im, cb, (arr, lab) in zip(axes_img, ims, cbars, sources):
        own_lim = float(np.percentile(np.abs(arr[emask]), 99)) or 1.0
        lim = shared_lim if S["cscale"] == "SHARED" else own_lim
        im.set_clim(-lim, lim)
        cb.set_label(f"{lab} ({S['cscale'].lower()} scale)", fontsize=8)
    axes_img[0].set_title("Raw signal (0.5 Hz high-pass only)", fontsize=10)
    axes_img[1].set_title(f"Band A: {A['hz']} Hz ({A['lo']:g}-{A['hi']:g} Hz)", fontsize=10)
    axes_img[2].set_title(f"Band B: {B['hz']} Hz ({B['lo']:g}-{B['hi']:g} Hz)", fontsize=10)

    t = np.arange(R["n"]) / FS
    for a in (ax_frac, ax_pA, ax_pB):
        for art in list(a.lines[1:]) + list(a.patches) + list(a.collections):
            art.remove()
        if a.get_legend():
            a.get_legend().remove()
    n1, n2 = R["names"]
    ax_frac.plot(t, A["frac_t"], color="tab:purple", lw=1,
                 label=f"Band A {A['hz']} Hz ({A['frac_all']:.0f}% of whole trial)")
    ax_frac.plot(t, B["frac_t"], color="tab:green", lw=1,
                 label=f"Band B {B['hz']} Hz ({B['frac_all']:.0f}% of whole trial)")
    ax_frac.set_ylabel("% of activity\nin band", fontsize=8)
    ax_frac.set_ylim(0, max(5, 1.1 * max(A["frac_t"].max(), B["frac_t"].max())))
    for a, band in ((ax_pA, A), (ax_pB, B)):
        a.plot(t, band["pgd"]["whole"], color="0.6", lw=0.8, label="whole cortex")
        a.plot(t, band["pgd"]["h1"], color="tab:blue", lw=1, label=n1)
        a.plot(t, band["pgd"]["h2"], color="tab:red", lw=1, label=n2)
        a.axhline(band["thr"]["h1"], color="tab:blue", ls="--", lw=0.8)
        a.axhline(band["thr"]["h2"], color="tab:red", ls="--", lw=0.8,
                  label="shuffled 95th pct (dashed)")
        a.set_ylim(0, 1)
        a.set_ylabel(f"PGD\n{band['hz']} Hz", fontsize=8)
    ax_pB.set_xlabel("time from start of trial file (s)", fontsize=8)
    for a in (ax_frac, ax_pA, ax_pB):
        if R["win"]:
            a.axvspan(R["win"][0] / FS, R["win"][1] / FS, color="orange", alpha=0.2, lw=0)
        a.legend(loc="upper right", fontsize=7, ncol=4, framealpha=0.8)
        a.tick_params(labelsize=7)
    ax_frac.set_xlim(0, R["n"] / FS)
    name = os.path.basename(R["path"])
    fig.suptitle(f"{datasets[S['ds']][0]} | {name} | "
                 f"trial {S['file_idx'] + 1} of {len(datasets[S['ds']][3])} | channel {S['channel']} | "
                 f"{'SHUFFLED CONTROL' if S['shuffled'] else 'real data'} | "
                 f"shared signal {'removed' if S['nog'] else 'kept'}", fontsize=12)


def clear_overlays():
    for art in S["overlays"]:
        try:
            art.remove()
        except Exception:
            for c in getattr(art, "collections", []):
                c.remove()
    S["overlays"] = []


def draw_arrows(a, band, frame):
    R = S["res"]
    ph = np.where(R["emask"], band["phase"][:, :, frame], np.nan)
    if np.isfinite(ph).sum() > 10:
        S["overlays"].append(a.contour(ph, levels=[0], colors="white", linewidths=0.8))
    # local arrows
    g = GRID_CHOICES[S["grid_i"]]
    gx, gy, em = band["gx"][:, :, frame], band["gy"][:, :, frame], R["emask49"]
    if g:
        X, Y, U, V = [], [], [], []
        for y0 in range(0, em.shape[0] - g + 1, g):
            for x0 in range(0, em.shape[1] - g + 1, g):
                sel = em[y0:y0 + g, x0:x0 + g]
                if sel.sum() < g * g / 2:
                    continue
                vx, vy = gx[y0:y0 + g, x0:x0 + g][sel], gy[y0:y0 + g, x0:x0 + g][sel]
                mx, my = vx.mean(), vy.mean()
                agree = np.hypot(mx, my) / max(np.hypot(vx, vy).mean(), 1e-9)
                if agree < LOCAL_MIN_PGD:
                    continue
                L = 0.45 * g * agree / max(np.hypot(mx, my), 1e-9)
                X.append(x0 + g / 2); Y.append(y0 + g / 2)
                U.append(-mx * L); V.append(-my * L)
        if X:
            S["overlays"].append(a.quiver(X, Y, U, V, angles="xy", scale_units="xy",
                                          scale=1, color="k", width=0.006))
    # hemisphere arrows
    for key, half in zip(("h1", "h2"), R["halves"]):
        p, d = band["pgd"][key][frame], band["dir"][key][frame]
        if p < HEMI_MIN_PGD or not np.isfinite(d):
            continue
        cy, cx = ndimage.center_of_mass(half)
        col = "lime" if p >= band["thr"][key] else "orange"
        L = 9 * p
        S["overlays"].append(a.annotate(
            "", xy=(cx + L * np.cos(np.deg2rad(d)), cy + L * np.sin(np.deg2rad(d))),
            xytext=(cx, cy), arrowprops=dict(arrowstyle="-|>", color=col, lw=3.5)))
    # midline
    m = R["mid"]
    if R["axis"] == "vertical":
        S["overlays"].append(a.axvline(m, color="k", ls=":", lw=0.8))
    else:
        S["overlays"].append(a.axhline(m, color="k", ls=":", lw=0.8))


def draw(frame):
    if S["res"] is None or S["drawing"]:
        return
    S["drawing"] = True
    try:
        R = S["res"]
        frame = int(min(frame, R["n"] - 1))
        A, B = R["A"], R["B"]
        clear_overlays()
        for im, arr in zip(ims, (R["full"], A["bp"], B["bp"])):
            im.set_data(np.where(R["emask"], arr[:, :, frame], np.nan))
        draw_arrows(axes_img[1], A, frame)
        draw_arrows(axes_img[2], B, frame)
        for c in cursor:
            c.set_xdata([frame / FS, frame / FS])

        n1, n2 = R["names"]
        lines = [os.path.basename(R["path"])[:30],
                 f"frame {frame} ({frame / FS:.2f} s)"]
        if R["win"]:
            inside = R["win"][0] <= frame <= R["win"][1]
            lines.append(f"Dieter window {R['win'][0]}-{R['win'][1]}"
                         f" {'(INSIDE)' if inside else ''}")
        lines.append(f"midline: {R['axis']} (symmetry {R['sym']:.2f})")
        for tag, band in (("A", A), ("B", B)):
            lines += ["", f"Band {tag}: {band['lo']:.0f}-{band['hi']:.0f} Hz",
                      f" % activity now: {band['frac_t'][frame]:5.1f}",
                      f" % whole trial : {band['frac_all']:5.1f}"]
            if "frac_win" in band:
                lines.append(f" % in window  : {band['frac_win']:5.1f}")
            for key, nm in (("h1", n1), ("h2", n2)):
                p, d = band["pgd"][key][frame], band["dir"][key][frame]
                flag = "*" if p >= band["thr"][key] else " "
                lines.append(f" {nm[6:]:>6} PGD {p:.2f}{flag} {int(round(d)) % 360:4d} deg")
        lines += ["", "colours: red = above, blue = below",
                  "  each pixel's average (scale fixed",
                  f"  for the whole trial, {S['cscale']})",
                  "* = above shuffled 95th pct",
                  "deg: 0 = right, 90 = down",
                  "(image directions)"]
        stat.set_text("\n".join(lines)); stat.set_color("black")
        fig.canvas.draw_idle()
    finally:
        S["drawing"] = False


# ----------------------------------------------------------------- controls
def change_dataset(_=None):
    if S["busy"] or len(datasets) < 2:
        return
    S["ds"] = (S["ds"] + 1) % len(datasets)
    S["file_idx"] = first_trial(datasets[S["ds"]][3])
    label_buttons()
    compute()


def change_trial(step):
    S["file_idx"] = (S["file_idx"] + step) % len(datasets[S["ds"]][3])
    compute()


def toggle(key, values=None):
    def f(_):
        if values:
            i = (values.index(S[key]) + 1) % len(values)
            S[key] = values[i]
        else:
            S[key] = not S[key]
        label_buttons()
        compute()
    return f


def cycle_grid(_):
    S["grid_i"] = (S["grid_i"] + 1) % len(GRID_CHOICES)
    label_buttons()
    draw(int(fr_sl.val))


def go_window(_):
    if S["res"] and S["res"]["win"]:
        f = S["res"]["win"][0]
        fr_sl.eventson = False; fr_sl.set_val(f); fr_sl.eventson = True
        draw(f)


def cycle_speed(_):
    S["speed_i"] = (S["speed_i"] + 1) % len(PLAY_STEPS)
    label_buttons()
    fig.canvas.draw_idle()


def toggle_cscale(_):
    S["cscale"] = "OWN" if S["cscale"] == "SHARED" else "SHARED"
    label_buttons()
    if S["res"] is not None:
        setup_static()
        draw(int(fr_sl.val))


def on_play(_):
    S["playing"] = not S["playing"]
    b_play.label.set_text("Pause" if S["playing"] else "Play")


def tick():
    if not S["playing"] or S["res"] is None or S["busy"] or S["drawing"]:
        return
    nxt = int(fr_sl.val) + PLAY_STEPS[S["speed_i"]]
    win = S["res"]["win"]
    if win and win[0] <= fr_sl.val <= win[1] and nxt > win[1]:
        nxt = win[0]                      # loop inside Dieter's window
    elif nxt >= S["res"]["n"]:
        nxt = 0
    fr_sl.eventson = False; fr_sl.set_val(nxt); fr_sl.eventson = True
    draw(nxt)


def save_png(_=None, path=None):
    R = S["res"]
    if R is None:
        return
    path = path or (f"compare_{os.path.splitext(os.path.basename(R['path']))[0][:25]}"
                    f"_f{int(fr_sl.val)}_{R['A']['hz']}Hz_{R['B']['hz']}Hz_{S['cscale']}.png")
    path = re.sub(r"[^\w.\-]", "_", path)
    fig.savefig(path, dpi=120)
    print("saved", path)


label_buttons()
fr_sl.on_changed(lambda v: draw(v))
b_comp.on_clicked(compute)
b_prev.on_clicked(lambda _e: change_trial(-1))
b_next.on_clicked(lambda _e: change_trial(+1))
b_ds.on_clicked(change_dataset)
b_play.on_clicked(on_play)
b_win.on_clicked(go_window)
b_grid.on_clicked(cycle_grid)
b_shared.on_clicked(toggle("nog"))
b_shuf.on_clicked(toggle("shuffled"))
b_chan.on_clicked(toggle("channel", list(CHANNELS)))
b_save.on_clicked(save_png)
b_speed.on_clicked(cycle_speed)
b_cscale.on_clicked(toggle_cscale)

timer = fig.canvas.new_timer(interval=PLAY_MS)
timer.add_callback(tick)
timer.start()
fig._timer = timer

compute()
if "--save" in sys.argv:
    save_png(path="wave_compare_demo.png")
else:
    plt.show()