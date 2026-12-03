"""
wave_view.py -- waves-only viewer.

Dieter: "compare your current viewer that shows the whole activity with one
that only shows recognized waves, and see what's left."

LEFT : full band-passed -dF/F (every pixel)
RIGHT: the same signal, but ONLY pixels inside squares that belong to a
       detected wave (everything else blank). Each wave is outlined in its
       own colour and labelled with its id and an arrow in its direction of
       travel at this frame (mean of its squares' local directions).
Both panels: same frame, same colour scale (SHARED).
BOTTOM: one bar per wave (x = time, height = area %, colour = direction),
       cursor = current frame, orange = Dieter's window. The text box gives
       the share of band power that lies inside waves ("what's left" = 100 - it).

Reads results/waves/waves_<trial>.mat (labels + waves, written by
wave_extract.py) and recomputes the band-pass from the original data file
with the same mask and preprocessing (stored in 'info').

Run:
  python wave_view.py                              (results/waves, first trial, 8 Hz)
  python wave_view.py --trial 59 --band 8
  python wave_view.py --trial 66 --band 40 --frame 300 --save   (PNG, no window)
"""
import argparse
import glob
import os
import re
import sys
import warnings

import numpy as np
import matplotlib
if "--save" in sys.argv or "--selftest" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.widgets import Button, Slider
from scipy.io import loadmat

import wave_core as wc

PLAY_STEPS = [1, 2, 4]
PLAY_MS = 60
LARGE_SQUARES = 4
warnings.filterwarnings("ignore", category=RuntimeWarning)


# ----------------------------------------------------------------- loading
def list_results(folder):
    files = sorted(glob.glob(os.path.join(folder, "waves_*.mat")))
    return [f for f in files if "SYNTH" not in f]


def load_result(path):
    S = loadmat(path, squeeze_me=True, struct_as_record=False)
    info = S["info"]
    waves = np.atleast_1d(S["waves"]) if np.size(S["waves"]) else np.array([])
    bands = [int(b) for b in np.atleast_2d(info.bands_centre_width)[:, 0]]
    lohi = {b: tuple(x) for b, x in zip(bands, np.atleast_2d(info.bands_lo_hi))}
    return dict(path=path, info=info, waves=waves, bands=bands, lohi=lohi,
                labels={b: S[f"labels_{b}Hz"] for b in bands},
                dirs={b: S[f"dir_{b}Hz"] for b in bands})


# ----------------------------------------------------------------- state
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default="results/waves")
    ap.add_argument("--trial", type=int)
    ap.add_argument("--band", type=int, default=8)
    ap.add_argument("--frame", type=int)
    ap.add_argument("--large", action="store_true", help=f"only waves with >= {LARGE_SQUARES} squares")
    ap.add_argument("--save", action="store_true", help="save a PNG and exit")
    ap.add_argument("--selftest", action="store_true", help="drive every control once (no window)")
    ap.add_argument("--out", help="PNG path for --save")
    a = ap.parse_args()

    files = list_results(a.folder)
    if not files:
        raise SystemExit(f"no waves_*.mat in {a.folder}; run wave_extract.py first")
    idx = 0
    if a.trial is not None:
        hits = [i for i, f in enumerate(files) if re.search(rf"-0*{a.trial}\.mat$", f)]
        if not hits:
            raise SystemExit(f"trial {a.trial} not in {a.folder}")
        idx = hits[0]

    from detection import erode_mask
    S = dict(idx=idx, band=a.band, speed_i=1, playing=False, large=a.large,
             R=None, pp=None, mask=None, emask=None, bp=None, overlays=[], drawing=False)

    fig = plt.figure(figsize=(15, 8.8))
    ax_full = fig.add_axes([0.20, 0.38, 0.33, 0.54])
    ax_wave = fig.add_axes([0.58, 0.38, 0.33, 0.54])
    ims = []
    for ax in (ax_full, ax_wave):
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_facecolor("0.88")
        ims.append(ax.imshow(np.zeros((50, 50)), cmap="RdBu_r", vmin=-1, vmax=1))
    cb = fig.colorbar(ims[1], ax=[ax_full, ax_wave], fraction=0.02, pad=0.02)
    ax_tl = fig.add_axes([0.20, 0.10, 0.74, 0.20])
    fr_sl = Slider(fig.add_axes([0.20, 0.03, 0.74, 0.025]), "Frame", 0, 2047, valinit=0, valstep=1)

    bx = 0.015
    b_prev = Button(fig.add_axes([bx, 0.90, 0.065, 0.045]), "< Trial")
    b_next = Button(fig.add_axes([bx + 0.075, 0.90, 0.065, 0.045]), "Trial >")
    b_band = Button(fig.add_axes([bx, 0.84, 0.14, 0.045]), "")
    b_play = Button(fig.add_axes([bx, 0.78, 0.065, 0.045]), "Play")
    b_speed = Button(fig.add_axes([bx + 0.075, 0.78, 0.065, 0.045]), "")
    b_jump = Button(fig.add_axes([bx, 0.72, 0.14, 0.045]), "Next wave >")
    b_jumpb = Button(fig.add_axes([bx, 0.66, 0.14, 0.045]), "< Previous wave")
    b_large = Button(fig.add_axes([bx, 0.60, 0.14, 0.045]), "")
    b_save = Button(fig.add_axes([bx, 0.54, 0.14, 0.045]), "Save PNG")
    ax_txt = fig.add_axes([bx, 0.05, 0.16, 0.46]); ax_txt.axis("off")
    txt = ax_txt.text(0, 1, "", va="top", fontsize=8, family="monospace")
    dir_cmap, dir_norm = plt.get_cmap("hsv"), Normalize(0, 360)
    id_cmap = plt.get_cmap("tab20")

    def label_buttons():
        b_band.label.set_text(f"Band: {S['band']} Hz (click to change)")
        b_band.label.set_fontsize(8)
        b_speed.label.set_text(f"Speed: {PLAY_STEPS[S['speed_i']]} fr")
        b_large.label.set_text(f"Waves: {'LARGE (>= %d sq)' % LARGE_SQUARES if S['large'] else 'ALL'}")

    def band_waves():
        R = S["R"]
        ws = [w for w in R["waves"] if int(w.band_hz) == S["band"]]
        if S["large"]:
            ws = [w for w in ws if w.max_squares >= LARGE_SQUARES]
        return ws

    def wave_pixels(frame):
        """50x50 map of wave ids at this frame (0 = none)."""
        R = S["R"]
        info, lab = R["info"], R["labels"][S["band"]]
        G = int(info.G)
        keep = {int(w.wave_id) for w in band_waves()}
        out = np.zeros((50, 50), int)
        for r, c in zip(*np.nonzero(lab[:, :, frame])):
            k = int(lab[r, c, frame])
            if k in keep:
                y0, x0 = int(info.grid_y0[r]), int(info.grid_x0[c])
                out[y0:y0 + G, x0:x0 + G] = k
        return out

    def load_trial():
        S["playing"] = False
        b_play.label.set_text("Play")
        txt.set_text("Loading..."); fig.canvas.draw_idle(); plt.pause(0.001)
        S["R"] = load_result(files[S["idx"]])
        if S["band"] not in S["R"]["bands"]:
            S["band"] = S["R"]["bands"][0]
        info = S["R"]["info"]
        mask = info.mask.astype(bool)
        raw = wc.load_channel(str(info.file), "JEDI")
        S["pp"] = wc.preprocess(raw, mask, bool(info.remove_shared))
        S["mask"], S["emask"] = mask, erode_mask(mask, 2)
        S["n"] = raw.shape[2]
        S["win"] = wc.trial_window(str(info.file), S["n"])
        fr_sl.valmax = S["n"] - 1
        fr_sl.ax.set_xlim(0, S["n"] - 1)
        load_band(keep_frame=False)

    def load_band(keep_frame=True):
        lo, hi = S["R"]["lohi"][S["band"]]
        S["bp"] = wc.bandpass(S["pp"], lo, hi)
        em = S["emask"]
        lim = float(np.percentile(np.abs(S["bp"][em]), 99)) or 1.0
        for im in ims:
            im.set_clim(-lim, lim)                 # SHARED between the two panels
        cb.set_label(f"-dF/F, {lo:g}-{hi:g} Hz (same scale both panels)", fontsize=8)
        # share of band power inside waves, whole trial
        p = S["bp"] ** 2
        inside = np.zeros(p.shape, bool)
        for t in np.nonzero(S["R"]["labels"][S["band"]].any(axis=(0, 1)))[0]:
            inside[:, :, t] = wave_pixels(t) > 0
        em3 = em[:, :, None]
        S["p_frame"] = (p * inside * em3).sum((0, 1)) / np.maximum((p * em3).sum((0, 1)), 1e-12)
        S["p_trial"] = (p * inside * em3).sum() / max((p * em3).sum(), 1e-12)
        S["cover_trial"] = (inside & em3).sum() / (em.sum() * S["n"])
        setup_timeline()
        label_buttons()
        if keep_frame:
            f0 = int(fr_sl.val)
        elif a.frame is not None and S.get("first", True):
            f0 = a.frame
        else:
            f0 = S["win"][0] if S["win"] else 0
        S["first"] = False
        set_frame(f0)

    def setup_timeline():
        ax_tl.clear()
        S["cursor"] = ax_tl.axvline(0, color="k", lw=1)
        ws = band_waves()
        if S["win"]:
            ax_tl.axvspan(S["win"][0] / wc.FS, S["win"][1] / wc.FS, color="orange", alpha=0.2, lw=0)
        for w in ws:
            ax_tl.bar(w.t_start_s, w.area_pct, width=w.duration_s, align="edge",
                      color=dir_cmap(dir_norm(w.direction_deg)), alpha=0.8,
                      edgecolor="k" if w.bilateral else "none", lw=0.6)
        ax_tl.set_xlim(0, S["n"] / wc.FS)
        ax_tl.set_ylim(0, max([5] + [1.15 * w.area_pct for w in ws]))
        ax_tl.set_ylabel("wave area %", fontsize=8)
        ax_tl.set_xlabel("time from start of trial file (s)   (bar colour = direction, "
                         "black edge = bilateral, orange = Dieter's window)", fontsize=8)
        ax_tl.tick_params(labelsize=7)
        name = wc.trial_name(str(S["R"]["info"].file))
        lo, hi = S["R"]["lohi"][S["band"]]
        fig.suptitle(f"{name} | {S['band']} Hz ({lo:g}-{hi:g} Hz) | {len(ws)} waves"
                     f"{' (large only)' if S['large'] else ''} | trial {S['idx'] + 1} of {len(files)}",
                     fontsize=12)
        ax_full.set_title("Full band-passed activity", fontsize=10)
        ax_wave.set_title("Only detected waves (grey = not part of a wave)", fontsize=10)

    def clear_overlays():
        for art in S["overlays"]:
            try:
                art.remove()
            except Exception:
                pass
        S["overlays"] = []

    def draw(frame):
        if S["R"] is None or S["drawing"]:
            return
        S["drawing"] = True
        try:
            frame = int(min(max(frame, 0), S["n"] - 1))
            clear_overlays()
            em = S["emask"]
            sig = S["bp"][:, :, frame]
            ims[0].set_data(np.where(em, sig, np.nan))
            wp = wave_pixels(frame)
            ims[1].set_data(np.where(em & (wp > 0), sig, np.nan))
            S["overlays"].append(ax_full.contour(em, levels=[0.5], colors="k", linewidths=0.6))
            S["overlays"].append(ax_wave.contour(em, levels=[0.5], colors="k", linewidths=0.6))
            info, D = S["R"]["info"], S["R"]["dirs"][S["band"]][:, :, frame]
            lab = S["R"]["labels"][S["band"]][:, :, frame]
            G = int(info.G)
            wmap = {int(w.wave_id): w for w in band_waves()}
            lines = []
            for k in sorted(set(np.unique(wp)) - {0}):
                col = id_cmap((k - 1) % 20)
                m = (wp == k).astype(float)
                for ax in (ax_full, ax_wave):
                    S["overlays"].append(ax.contour(m, levels=[0.5], colors=[col], linewidths=2))
                cy, cx = np.argwhere(wp == k).mean(0)
                d = D[lab == k]
                ang = np.degrees(np.arctan2(np.sin(np.deg2rad(d)).mean(),
                                            np.cos(np.deg2rad(d)).mean())) % 360
                L = 5
                for ax in (ax_full, ax_wave):
                    S["overlays"].append(ax.annotate(
                        "", xy=(cx + L * np.cos(np.deg2rad(ang)), cy + L * np.sin(np.deg2rad(ang))),
                        xytext=(cx, cy), arrowprops=dict(arrowstyle="-|>", color="k", lw=2.2)))
                S["overlays"].append(ax_wave.text(cx, cy - 1.5, f"#{k}", color="k", fontsize=9,
                                                  ha="center", weight="bold",
                                                  bbox=dict(fc=col, alpha=0.7, lw=0, pad=1)))
                w = wmap.get(k)
                if w is not None:
                    lines.append(f"#{k:<3d} now {ang:3.0f} deg | wave {w.direction_deg:3.0f} deg"
                                 f" {w.ap_label}")
                    lines.append(f"     {w.t_start_s:.2f}-{w.t_end_s:.2f} s, area {w.area_pct:.0f}%"
                                 f"{', bilat' if w.bilateral else ''}")
            S["cursor"].set_xdata([frame / wc.FS] * 2)
            head = [f"frame {frame} ({frame / wc.FS:.2f} s)"]
            if S["win"]:
                inside = S["win"][0] <= frame <= S["win"][1]
                head.append(f"Dieter window {S['win'][0]}-{S['win'][1]}{' (INSIDE)' if inside else ''}")
            head += ["",
                     f"band power inside waves:",
                     f"  this frame : {100 * S['p_frame'][frame]:5.1f}%",
                     f"  whole trial: {100 * S['p_trial']:5.1f}%",
                     f"  (cortex x time covered by",
                     f"   waves: {100 * S['cover_trial']:.1f}%)",
                     "", f"waves now: {len(set(np.unique(wp)) - {0})}"]
            txt.set_text("\n".join(head + lines[:16] + ["", "deg: 0 = right, 90 = down",
                                                        f"anterior = image-{info.anterior_side}"
                                                        " (unconfirmed)"]))
            fig.canvas.draw_idle()
        finally:
            S["drawing"] = False

    def set_frame(f):
        fr_sl.eventson = False; fr_sl.set_val(int(f)); fr_sl.eventson = True
        draw(int(f))

    def jump(step):
        def f(_=None):
            starts = sorted({int(round(w.t_start_s * wc.FS)) for w in band_waves()})
            cur = int(fr_sl.val)
            nxt = [s for s in starts if s > cur] if step > 0 else [s for s in starts if s < cur]
            if nxt:
                set_frame(nxt[0] if step > 0 else nxt[-1])
        return f

    def change_trial(step):
        S["idx"] = (S["idx"] + step) % len(files)
        load_trial()

    def change_band(_=None):
        bands = S["R"]["bands"]
        S["band"] = bands[(bands.index(S["band"]) + 1) % len(bands)]
        load_band()

    def toggle_large(_=None):
        S["large"] = not S["large"]
        load_band()

    def cycle_speed(_=None):
        S["speed_i"] = (S["speed_i"] + 1) % len(PLAY_STEPS)
        label_buttons(); fig.canvas.draw_idle()

    def on_play(_=None):
        S["playing"] = not S["playing"]
        b_play.label.set_text("Pause" if S["playing"] else "Play")

    def tick():
        if not S["playing"] or S["R"] is None or S["drawing"]:
            return
        nxt = int(fr_sl.val) + PLAY_STEPS[S["speed_i"]]
        set_frame(0 if nxt >= S["n"] else nxt)

    def save_png(_=None, path=None):
        name = wc.trial_name(str(S["R"]["info"].file))
        path = path or f"waveview_{name}_{S['band']}Hz_f{int(fr_sl.val)}.png"
        fig.savefig(path, dpi=110)
        print("saved", path)

    fr_sl.on_changed(lambda v: draw(v))
    b_prev.on_clicked(lambda _e: change_trial(-1))
    b_next.on_clicked(lambda _e: change_trial(+1))
    b_band.on_clicked(change_band)
    b_play.on_clicked(on_play)
    b_speed.on_clicked(cycle_speed)
    b_jump.on_clicked(jump(+1))
    b_jumpb.on_clicked(jump(-1))
    b_large.on_clicked(toggle_large)
    b_save.on_clicked(save_png)
    timer = fig.canvas.new_timer(interval=PLAY_MS)
    timer.add_callback(tick)
    timer.start()
    fig._timer = timer

    load_trial()
    if a.selftest:
        steps = [("band", change_band), ("next wave", jump(+1)), ("next wave", jump(+1)),
                 ("prev wave", jump(-1)), ("large only", toggle_large), ("next wave", jump(+1)),
                 ("speed", cycle_speed), ("play", on_play), ("tick", tick), ("tick", tick),
                 ("trial >", lambda: change_trial(+1)), ("trial <", lambda: change_trial(-1)),
                 ("band", change_band), ("band", change_band)]
        for name, fn in steps:
            before = int(fr_sl.val)
            fn()
            print(f"  {name:10s} -> trial {S['idx'] + 1}, band {S['band']} Hz, frame {before} -> "
                  f"{int(fr_sl.val)}, speed {PLAY_STEPS[S['speed_i']]}, large {S['large']}")
        print("selftest OK")
        return
    if a.save:
        save_png(path=a.out)
    else:
        plt.show()


if __name__ == "__main__":
    main()
