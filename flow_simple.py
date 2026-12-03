"""
flow_simple.py  -  a simple FLOW viewer

Two pictures:
  LEFT : the brain movie, with arrows showing which way activity is moving
  RIGHT: the FLOW summary.  ORANGE = where activity STARTS,
                             PURPLE = where activity ENDS.

A sentence at the top says what happened, in plain English.

Buttons:
  Example (left side)   : pick a fake wave (we know the right answer) or a real trial
  Dataset               : which real data folder "Real trial" uses (see DATASETS)
  < Trial / Trial >     : previous / next real trial
  Filter                : none (broadband, as in the FLOW paper) or 6-10 Hz
                          (the SAME band as the PGD 8 Hz analysis = crossover test)
  Go to Dieter window   : jump to Dieter's 8 Hz window and summarize exactly that window
  Play                  : play the movie
  Summarize this moment : redo the summary picture for 0.5 s around the current frame

Added 25 Nov 2026:
  - datasets (EMXJ21 0321 with Dieter's trials 59/90, EMXJ21 0406, EMXJ19 0321)
  - filter toggle (crossover test), Dieter windows, colour bar
  - flow coherence vs the shuffled control in the summary line
  - FIX: arrows pointed the wrong way vertically (v was negated, but with
    angles="xy" on an image axis +v already points down the screen)

Run:  python flow_simple.py     (needs flow.py, and detection.py for the masks)
"""
import os
import re
import warnings

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, RadioButtons
from scipy import ndimage

import flow as F

warnings.filterwarnings("ignore", category=RuntimeWarning)

# "Real trial" uses one of these; the Dataset button switches. (name, folder, mask)
# mask "auto" = rough mask from where the data varies (no mask for EMXJ19 yet)
EMXJ21_MASK = "data/masks/EMXJ21_20220406_true_mask.png"
DATASETS = [
    ("EMXJ21 0321 (Dieter's 8 Hz trials)", "data/EMXJ21_0321", EMXJ21_MASK),
    ("EMXJ21 0406", "data/EMXJ21_0406", EMXJ21_MASK),
    ("EMXJ19 0321", "data/EMXJ19_0321", "auto"),
]
# Dieter's 4 Nov email: (session, trial) -> (first frame, last frame), MATLAB 1-based
TRIAL_WINDOWS = {("EMXJ21_0321", 59): (1143, 1454),
                 ("EMXJ21_0321", 90): (830, 1133)}
FRAMES_ARE_MATLAB = True
FILTERS = [None, (6.0, 10.0)]          # None = broadband

EXAMPLES = {
    "Fake: wave left to right": "planar",
    "Fake: ring spreading out": "ring",
    "Fake: ring shrinking in": "converging",
    "Fake: everything at once": "synchronous",
    "Real trial": None,
}
ORANGE, PURPLE = "#f28e2b", "#7b3fa0"
WINDOW = 100           # frames summarized (0.5 s)


def list_files(folder):
    import glob
    return sorted(glob.glob(os.path.join(folder, "**", "*.mat"), recursive=True))


DS = [(n, f, m, list_files(f)) for n, f, m in DATASETS]
DS = [d for d in DS if d[3]] or [("(no data found)", "", "auto", [])]

S = {"example": list(EXAMPLES)[0], "R": None, "playing": False, "busy": False,
     "ds": 0, "trial": 0, "filt": 0}


def first_trial(files):
    return next((i for i, f in enumerate(files) if re.search(r"EMXJ21_0321-0*59\.mat$", f)), 0)


S["trial"] = first_trial(DS[0][3])


def trial_window(path, n_frames):
    m = re.search(r"(\d+)\.mat$", os.path.basename(path))
    if not m:
        return None
    for (sess, tr), (a, b) in TRIAL_WINDOWS.items():
        if sess in os.path.basename(path) and tr == int(m.group(1)):
            off = 1 if FRAMES_ARE_MATLAB else 0
            return max(0, a - off), min(n_frames - 2, b - off)
    return None


def filter_label():
    f = FILTERS[S["filt"]]
    return "Filter: none (broadband)" if f is None else f"Filter: {f[0]:.0f}-{f[1]:.0f} Hz (as PGD)"


# ------------------------------------------------------------------
# analysis (all from flow.py)
# ------------------------------------------------------------------
def load():
    kind = EXAMPLES[S["example"]]
    band = FILTERS[S["filt"]]
    win = None
    if kind is not None:
        data, mask, _ = F.make_synthetic(kind, n_frames=300, event=(100, 200), snr=5)
        name = S["example"]
        band = None                    # fake events are single bumps, not 8 Hz
    else:
        dsname, _, mask_png, files = DS[S["ds"]]
        if not files:
            raise FileNotFoundError("No trial files in any DATASETS folder")
        path = files[S["trial"] % len(files)]
        data = F.load_trial(path)
        mask = F.get_mask(data, None if mask_png == "auto" else mask_png)
        name = f"{dsname}: {os.path.basename(path)}"
        win = trial_window(path, data.shape[2])
    d, u, v, w = F.run_flow(data, mask, band=band)
    _, us, vs, ws = F.run_flow(F.shuffle_pixels(data, mask), mask, band=band)   # scrambled control
    tl = F.flow_timeline(u, v, mask, w)
    tl_s = F.flow_timeline(us, vs, mask, ws)
    return {"name": name, "d": d, "mask": mask, "u": u, "v": v, "w": w,
            "us": us, "vs": vs, "fake": kind is not None, "band": band, "win": win,
            "coh": tl["coherence"], "coh_thr": float(np.percentile(tl_s["coherence"], 95))}


def spread(field, mask, floor):
    """How spread out the high-FTLE region is (pixels). Small = one spot."""
    m = ndimage.binary_erosion(mask, iterations=2)
    f = np.nan_to_num(field)
    sel = m & (f >= max(np.percentile(f[m], 90), floor))
    if sel.sum() < 3:
        return np.inf
    yy, xx = np.nonzero(sel)
    return float(np.hypot(yy - yy.mean(), xx - xx.mean()).mean())


def direction_words(deg):
    # flow.py convention: 0 = right, 90 = UP on screen
    names = ["left to right", "bottom to top", "right to left", "top to bottom"]
    return names[int(((deg + 45) % 360) // 90)]


def plain_sentence(p, s, mask, band=None, coherent=False):
    """Turn the numbers into one sentence a person can read."""
    v = s["verdict"]
    if v.startswith("no organised"):
        if coherent:
            return ("The arrows agree (organised movement), but there is no clear start/end: "
                    "a steady rhythmic wave has none. Read the arrows, not the summary.",
                    "darkorange")
        return ("No wave here: the activity does not move from place to place "
                "(it looks the same as scrambled data).", "firebrick")
    if v.startswith("planar"):
        return (f"A wave: activity starts at the ORANGE line and moves "
                f"{direction_words(s['direction_deg'])} to the PURPLE line.", "darkgreen")
    sf = spread(p["ftle_fwd"], mask, p["min_ftle"])
    sb = spread(p["ftle_bwd"], mask, p["min_ftle"])
    if sf < 0.6 * sb:
        return ("A wave: activity starts at ONE SPOT (orange) and spreads "
                "outward (purple).", "darkgreen")
    if sb < 0.6 * sf:
        return ("A wave: activity comes in from all around (orange) and "
                "ends at ONE SPOT (purple).", "darkgreen")
    return ("Activity is moving, but in a complicated pattern: look at where "
            "the orange and purple lines are.", "darkorange")


# ------------------------------------------------------------------
# figure
# ------------------------------------------------------------------
fig = plt.figure(figsize=(13, 7.5))
try:
    fig.canvas.manager.set_window_title("FLOW - simple viewer")
except Exception:
    pass
headline = fig.text(0.5, 0.95, "", ha="center", fontsize=12, weight="bold", wrap=True)
subline = fig.text(0.5, 0.905, "", ha="center", fontsize=10, color="0.35")

ax_mov = fig.add_axes([0.24, 0.22, 0.36, 0.62])
ax_sum = fig.add_axes([0.63, 0.22, 0.35, 0.62])
ax_mov.set_title("1. The movie (arrows = which way activity moves)", fontsize=11)
ax_sum.set_title("2. Summary: ORANGE = start,  PURPLE = end", fontsize=11)

ax_ex = fig.add_axes([0.01, 0.58, 0.21, 0.30])
ax_ex.set_title("Pick an example", fontsize=11, loc="left")
r_ex = RadioButtons(ax_ex, list(EXAMPLES), active=0)

b_ds = Button(fig.add_axes([0.01, 0.52, 0.21, 0.045]), "")
b_prev = Button(fig.add_axes([0.01, 0.465, 0.10, 0.045]), "< Trial")
b_nextt = Button(fig.add_axes([0.12, 0.465, 0.10, 0.045]), "Trial >")
b_filt = Button(fig.add_axes([0.01, 0.41, 0.21, 0.045]), "")
b_win = Button(fig.add_axes([0.01, 0.355, 0.21, 0.045]), "Go to Dieter window")

b_play = Button(fig.add_axes([0.24, 0.07, 0.09, 0.06]), "Play")
b_sum = Button(fig.add_axes([0.35, 0.07, 0.16, 0.06]), "Summarize this moment")
s_fr = Slider(fig.add_axes([0.30, 0.155, 0.62, 0.025]), "Time", 0, 298, valinit=150, valstep=1)

fig.text(0.01, 0.33,
         "How to read it\n\n"
         "LEFT: red = above average\n(-dF/F), blue = below.\n"
         "Arrows show where the\nactivity is moving.\n\n"
         "RIGHT: one picture for\n0.5 s (or Dieter's window).\n"
         "Activity flows from\nORANGE to PURPLE.\n\n"
         "Fake examples have known\nanswers: they show the\nmethod works.",
         fontsize=9, va="top", color="0.25")

A = {}


def label_buttons():
    b_ds.label.set_text(f"Dataset: {DS[S['ds']][0][:26]}")
    b_ds.label.set_fontsize(8)
    b_filt.label.set_text(filter_label())
    b_filt.label.set_fontsize(8.5)


def show_movie():
    R = S["R"]
    d, mask = R["d"], R["mask"]
    ax_mov.clear()
    ax_mov.set_title("1. The movie (arrows = which way activity moves)", fontsize=11)
    ax_mov.set_xticks([]); ax_mov.set_yticks([])
    lim = np.percentile(np.abs(d[mask]), 99)
    A["img"] = ax_mov.imshow(np.where(mask, d[:, :, 0], np.nan), cmap="RdBu_r", vmin=-lim, vmax=lim)
    if "cbar" not in A:
        A["cbar"] = fig.colorbar(A["img"], ax=ax_mov, fraction=0.046, pad=0.02)
    else:
        A["cbar"].update_normal(A["img"])
    A["cbar"].set_label("-dF/F (z)", fontsize=8)
    ax_mov.contour(mask, [0.5], colors="k", linewidths=1)
    yy, xx = np.mgrid[0:mask.shape[0]:3, 0:mask.shape[1]:3]
    A["yx"] = (yy, xx)
    scale = max(np.percentile(np.hypot(R["u"], R["v"])[mask], 99.5), 1e-6) * 12
    A["q"] = ax_mov.quiver(xx, yy, np.zeros(xx.shape), np.zeros(xx.shape), color="k",
                           scale=scale, scale_units="width", angles="xy", width=0.005)
    n = R["u"].shape[2] - 1
    s_fr.valmax = n
    s_fr.ax.set_xlim(0, n)


def show_frame(fr):
    R = S["R"]
    if R is None:
        return
    fr = int(np.clip(fr, 0, R["u"].shape[2] - 1))
    A["img"].set_data(np.where(R["mask"], R["d"][:, :, fr], np.nan))
    yy, xx = A["yx"]
    # angles="xy" on an image axis: +v (down the rows) already points DOWN the screen
    A["q"].set_UVC(R["u"][yy, xx, fr], R["v"][yy, xx, fr])
    inside = R["win"] and R["win"][0] <= fr <= R["win"][1]
    s_fr.valtext.set_text(f"{fr / F.FS:.2f} s" + ("  (Dieter window)" if inside else ""))
    fig.canvas.draw_idle()


def summarize(_=None, window=None):
    R = S["R"]
    if R is None or S["busy"]:
        return
    S["busy"] = True
    subline.set_text("working ..."); fig.canvas.draw(); fig.canvas.flush_events()
    if window is None:
        fr = int(s_fr.val)
        t0, t1 = fr - WINDOW // 2, fr + WINDOW // 2
    else:
        t0, t1 = window
    p, s, _ = F.portrait_with_control(R["u"], R["v"], R["w"], R["us"], R["vs"],
                                      R["mask"], t0, t1)
    t0, t1 = p["window"]
    coh = float(np.mean(R["coh"][t0:t1 + 1]))
    ax_sum.clear(); ax_sum.set_xticks([]); ax_sum.set_yticks([])
    ax_sum.set_title("2. Summary: ORANGE = start,  PURPLE = end", fontsize=11)
    bg = np.where(R["mask"], np.abs(R["d"][:, :, t0:t1 + 1]).mean(axis=2), np.nan)
    ax_sum.imshow(bg, cmap="Greys_r")
    ax_sum.contour(R["mask"], [0.5], colors="k", linewidths=1)
    ry, rx = np.nonzero(p["ridge_fwd"])
    ax_sum.scatter(rx, ry, s=28, marker="s", color=ORANGE)
    ry, rx = np.nonzero(p["ridge_bwd"])
    ax_sum.scatter(rx, ry, s=28, marker="s", color=PURPLE)
    if s["verdict"].startswith("planar"):
        ax_sum.annotate("", xy=(s["end_yx"][1], s["end_yx"][0]),
                        xytext=(s["start_yx"][1], s["start_yx"][0]),
                        arrowprops=dict(arrowstyle="-|>", color="lime", lw=3))
    text, col = plain_sentence(p, s, R["mask"], R["band"], coh >= R["coh_thr"])
    headline.set_text(text); headline.set_color(col)
    ratio = "n/a" if s["ratio"] is None else f"{s['ratio']:.1f}x"
    subline.set_text(f"{R['name']}  |  {filter_label()}  |  {t0 / F.FS:.2f}-{t1 / F.FS:.2f} s"
                     f"  |  start/end strength {ratio} scrambled"
                     f"  |  arrow agreement {coh:.2f} (scrambled 95th: {R['coh_thr']:.2f})")
    S["busy"] = False
    fig.canvas.draw_idle()


def reload():
    S["busy"] = True
    S["playing"] = False; b_play.label.set_text("Play")
    headline.set_text("Loading ... (real trials take ~30 s)"); headline.set_color("black")
    subline.set_text("")
    fig.canvas.draw(); fig.canvas.flush_events()
    try:
        S["R"] = load()
    except Exception as e:
        S["R"] = None; S["busy"] = False
        headline.set_text("Could not load the data"); headline.set_color("firebrick")
        subline.set_text(str(e)); fig.canvas.draw_idle()
        return
    S["busy"] = False
    show_movie()
    R = S["R"]
    if R["fake"]:
        fr = 150                     # middle of the fake wave
    elif R["win"]:                   # Dieter's window: start there
        fr = (R["win"][0] + R["win"][1]) // 2
    else:                            # real data: jump to the most organised moment
        c = np.convolve(R["coh"], np.ones(WINDOW) / WINDOW, mode="same")
        fr = int(np.argmax(c))
    s_fr.eventson = False; s_fr.set_val(fr); s_fr.eventson = True
    show_frame(fr)
    summarize(window=R["win"] if (R["win"] and not R["fake"]) else None)


def on_example(label):
    S["example"] = label
    reload()


def need_real():
    if EXAMPLES[S["example"]] is not None:
        subline.set_text("This button is for real trials. Pick 'Real trial' first.")
        fig.canvas.draw_idle()
        return True
    return False


def on_trial(step):
    if need_real() or S["busy"]:
        return
    S["trial"] = (S["trial"] + step) % max(1, len(DS[S["ds"]][3]))
    reload()


def on_dataset(_):
    if S["busy"]:
        return
    S["ds"] = (S["ds"] + 1) % len(DS)
    S["trial"] = first_trial(DS[S["ds"]][3])
    label_buttons()
    if EXAMPLES[S["example"]] is None:
        reload()
    else:
        fig.canvas.draw_idle()


def on_filter(_):
    if S["busy"]:
        return
    S["filt"] = (S["filt"] + 1) % len(FILTERS)
    label_buttons()
    if EXAMPLES[S["example"]] is None:
        reload()
    else:
        subline.set_text("The filter applies to real trials (fake examples are single bumps).")
        fig.canvas.draw_idle()


def on_window(_):
    R = S["R"]
    if need_real() or R is None:
        return
    if not R["win"]:
        subline.set_text("No Dieter window for this trial (only EMXJ21_0321 trials 59 and 90).")
        fig.canvas.draw_idle(); return
    fr = (R["win"][0] + R["win"][1]) // 2
    s_fr.eventson = False; s_fr.set_val(fr); s_fr.eventson = True
    show_frame(fr)
    summarize(window=R["win"])


def on_play(_):
    S["playing"] = not S["playing"]
    b_play.label.set_text("Pause" if S["playing"] else "Play")
    fig.canvas.draw_idle()


def tick():
    if S["playing"] and not S["busy"] and S["R"] is not None:
        nxt = int(s_fr.val) + 2
        win = S["R"]["win"]
        if win and win[0] <= s_fr.val <= win[1] and nxt > win[1]:
            nxt = win[0]             # loop inside Dieter's window
        s_fr.set_val(0 if nxt > s_fr.valmax else nxt)


label_buttons()
r_ex.on_clicked(on_example)
b_sum.on_clicked(summarize)
b_prev.on_clicked(lambda _e: on_trial(-1))
b_nextt.on_clicked(lambda _e: on_trial(+1))
b_ds.on_clicked(on_dataset)
b_filt.on_clicked(on_filter)
b_win.on_clicked(on_window)
b_play.on_clicked(on_play)
s_fr.on_changed(show_frame)
timer = fig.canvas.new_timer(interval=60)
timer.add_callback(tick)
timer.start()
fig._timer = timer

if __name__ == "__main__":
    reload()
    plt.show()