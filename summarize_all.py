"""
summarize_all.py
Cross-trial summary of everything in results/waves/ (written by wave_extract.py).
Counts only LARGE waves (>= LARGE_SQUARES squares at some frame) unless --all.

Writes
  results/summary_all_trials.csv     per animal x band: trials, % trials with >= 1
                                     large wave, large waves per trial (mean/min/max)
  results/gamma_episodes_40Hz.csv    every large 40 Hz wave (times, area, hemisphere,
                                     bilateral, mask-edge flag, embedded in 8 Hz?)
  results/biggest_8Hz_per_trial.csv  biggest 8 Hz wave per trial
  results/summary_all_trials.png     large waves per trial per band + direction roses
and prints the headline numbers.

"Touches the mask edge": the wave contains a square on the outer ring of the
VALID grid squares (a square with a 4-neighbour that is outside the grid or
not inside the mask).
Most valid squares are on that ring, so the script also prints the baseline.
"Embedded gamma": a large 40 Hz wave that shares at least one square, at the
same frame, with a large 8 Hz wave (a count only, not phase coupling).
Chance level: the same count after circularly shifting each trial's 40 Hz
labels in time by a random offset (N_SHIFTS repeats).

Run: python summarize_all.py            (python summarize_all.py --all : every wave)
"""
import csv
import glob
import os
import sys

import numpy as np
from scipy.io import loadmat

LARGE_SQUARES = 4
RES = "results/waves"
OUT = "results"
N_SHIFTS = 200
COLORS = {"EMXJ21": "#257de0", "EMXJ19": "#f47230"}   # categorical slots 1, 2


def load_all():
    trials = []
    for f in sorted(glob.glob(os.path.join(RES, "waves_*.mat"))):
        if "SYNTH" in f:
            continue
        S = loadmat(f, squeeze_me=True, struct_as_record=False)
        name = os.path.basename(f)[6:-4]
        waves = list(np.atleast_1d(S["waves"])) if np.size(S["waves"]) else []
        valid = S["info"].grid_valid.astype(bool)
        pad = np.pad(valid, 1, constant_values=False)
        inner = pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
        trials.append(dict(name=name, animal=name.split("_")[0], waves=waves,
                           labels={b: S[f"labels_{b}Hz"] for b in (8, 15, 40)},
                           edge=valid & ~inner, valid=valid))
    return trials


def main():
    min_sq = 1 if "--all" in sys.argv else LARGE_SQUARES
    kind = "all" if min_sq == 1 else f"large (>= {LARGE_SQUARES} squares)"
    T = load_all()
    for t in T:
        t["big"] = {b: [w for w in t["waves"] if int(w.band_hz) == b and w.max_squares >= min_sq]
                    for b in (8, 15, 40)}
    animals = sorted({t["animal"] for t in T}, reverse=True)
    lines = []

    # 1. per band, per animal
    rows1 = []
    for b in (8, 15, 40):
        for an in animals + ["ALL"]:
            tt = [t for t in T if an in ("ALL", t["animal"])]
            n = np.array([len(t["big"][b]) for t in tt])
            rows1.append(dict(band_hz=b, animal=an, n_trials=len(tt),
                              pct_trials_with_wave=round(100 * np.mean(n > 0), 1),
                              waves_per_trial_mean=round(n.mean(), 2),
                              waves_per_trial_min=int(n.min()), waves_per_trial_max=int(n.max()),
                              total_waves=int(n.sum()), wave_kind=kind))
    for r in rows1:
        for k, v in r.items():
            r[k] = v.item() if hasattr(v, "item") else v
    write(os.path.join(OUT, "summary_all_trials.csv"), rows1)

    # 2. gamma episodes + 4. embedded gamma
    rows2 = []
    for t in T:
        L8, L40 = t["labels"][8], t["labels"][40]
        ids8 = np.array([int(w.wave_id) for w in t["big"][8]])
        for w in t["big"][40]:
            k = int(w.wave_id)
            r, c, f = np.nonzero(L40 == k)
            under = L8[r, c, f]
            emb = sorted({int(x) for x in under if x in ids8}) if len(ids8) else []
            rows2.append(dict(trial=t["name"], wave_id=k, t_start_s=round(w.t_start_s, 3),
                              t_end_s=round(w.t_end_s, 3), area_pct=round(w.area_pct, 1),
                              max_squares=int(w.max_squares), hemisphere=w.hemisphere,
                              bilateral=int(w.bilateral),
                              touches_mask_edge=int(t["edge"][r, c].any()),
                              direction_deg=round(w.direction_deg), ap_label=w.ap_label,
                              embedded_in_8Hz=int(bool(emb)),
                              embedded_8Hz_ids=" ".join(map(str, emb))))
    write(os.path.join(OUT, "gamma_episodes_40Hz.csv"), rows2)
    g_trials = sorted({r["trial"] for r in rows2})
    lines.append(f"40 Hz {kind} waves in {len(g_trials)} of {len(T)} trials "
                 f"({len(rows2)} waves; {sum(r['touches_mask_edge'] for r in rows2)} touch the mask edge, "
                 f"{sum(r['bilateral'] for r in rows2)} bilateral).")
    for an in animals:
        tt = [t for t in T if t["animal"] == an]
        lines.append(f"  {an}: {sum(1 for t in tt if t['big'][40])} of {len(tt)} trials")
    n_edge = sum(t["edge"].sum() for t in T)
    n_valid = sum(t["valid"].sum() for t in T)
    edge_frac = np.mean([t["edge"][np.nonzero(t["labels"][40] == int(w.wave_id))[:2]].mean()
                         for t in T for w in t["big"][40]])
    lines.append(f"  edge baseline: {100 * n_edge / n_valid:.0f}% of valid squares are on the outer "
                 f"ring; 40 Hz waves have {100 * edge_frac:.0f}% of their cells there "
                 f"(= about chance, so the edge flag does not single them out)")
    emb = [r for r in rows2 if r["embedded_in_8Hz"]]
    rng = np.random.default_rng(0)
    null = [embedded_count(T, rng) for _ in range(N_SHIFTS)]
    p = (np.sum(np.array(null) >= len(emb)) + 1) / (N_SHIFTS + 1)
    lines.append(f"Embedded gamma: {len(emb)} of {len(rows2)} large 40 Hz waves share squares with "
                 f"a large 8 Hz wave at the same time, in "
                 f"{len({r['trial'] for r in emb})} trials: "
                 + ", ".join(f"{tr[-3:]} ({sum(r['trial'] == tr for r in emb)})"
                             for tr in sorted({r['trial'] for r in emb})))
    lines.append(f"  chance (40 Hz labels shifted in time, {N_SHIFTS}x): mean {np.mean(null):.1f}, "
                 f"95th pct {np.percentile(null, 95):.0f}; p = {p:.3f}")

    # 3. 8 Hz biggest wave per trial + A-P counts
    rows3 = []
    for t in T:
        ws = t["big"][8]
        if not ws:
            rows3.append(dict(trial=t["name"], n_large_8Hz=0))
            continue
        w = max(ws, key=lambda w: w.area_pct)
        rows3.append(dict(trial=t["name"], n_large_8Hz=len(ws), wave_id=int(w.wave_id),
                          area_pct=round(w.area_pct, 1), bilateral=int(w.bilateral),
                          direction_deg=round(w.direction_deg), ap_label=w.ap_label,
                          t_start_s=round(w.t_start_s, 2), duration_s=round(w.duration_s, 2)))
    write(os.path.join(OUT, "biggest_8Hz_per_trial.csv"), rows3)
    all8 = [w for t in T for w in t["big"][8]]
    ap = {k: sum(w.ap_label == k for w in all8) for k in ("back->front", "front->back", "other")}
    lines.append(f"8 Hz {kind}: back->front {ap['back->front']}, front->back {ap['front->back']}, "
                 f"other {ap['other']} (anterior = image-left, unconfirmed).")
    big3 = [r for r in rows3 if r["n_large_8Hz"]]
    lines.append(f"8 Hz biggest wave per trial: median area "
                 f"{np.median([r['area_pct'] for r in big3]):.0f}%, bilateral in "
                 f"{sum(r['bilateral'] for r in big3)} of {len(T)} trials, back->front in "
                 f"{sum(r['ap_label'] == 'back->front' for r in big3)}.")
    for an in animals:
        aw = [w for t in T if t["animal"] == an for w in t["big"][8]]
        lines.append(f"  {an}: back->front {sum(w.ap_label == 'back->front' for w in aw)}, "
                     f"front->back {sum(w.ap_label == 'front->back' for w in aw)}, "
                     f"other {sum(w.ap_label == 'other' for w in aw)}")

    figure(T, kind)
    print("\n".join(lines))
    with open(os.path.join(OUT, "summary_all_trials.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


def embedded_count(T, rng):
    """Large 40 Hz waves sharing a square-frame with a large 8 Hz wave, after
    circularly shifting each trial's 40 Hz labels by a random time offset."""
    n = 0
    for t in T:
        L8, L40 = t["labels"][8], t["labels"][40]
        sh = int(rng.integers(L40.shape[2] // 20, L40.shape[2] - L40.shape[2] // 20))
        L40 = np.roll(L40, sh, axis=2)
        big8 = np.isin(L8, [int(w.wave_id) for w in t["big"][8]])
        n += sum(bool(big8[L40 == int(w.wave_id)].any()) for w in t["big"][40])
    return n


def write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("saved", path)


def figure(T, kind):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#333333",
                         "xtick.color": "#555555", "ytick.color": "#555555"})
    fig = plt.figure(figsize=(15, 9))
    x = np.arange(len(T))
    cols = [COLORS.get(t["animal"], "#888888") for t in T]
    for i, b in enumerate((8, 15, 40)):
        ax = fig.add_axes([0.06, 0.70 - i * 0.30, 0.58, 0.22])
        n = [len(t["big"][b]) for t in T]
        ax.bar(x, n, width=0.7, color=cols, edgecolor="white", lw=2)
        for xi, v in zip(x, n):
            ax.text(xi, v + 0.3, str(v), ha="center", va="bottom", fontsize=7, color="#555555")
        ax.set_ylabel(f"{b} Hz\nlarge waves", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels([t["name"].replace("_0321", "").replace("EMXJ", "J") for t in T]
                           if i == 2 else [], rotation=45, ha="right", fontsize=8)
        ax.set_ylim(0, max(n + [1]) * 1.2)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        if i == 0:
            ax.set_title(f"{kind} waves per trial", fontsize=11, loc="left")
            ax.legend(handles=[Patch(color=c, label=a) for a, c in COLORS.items()],
                      fontsize=8, frameon=False, loc="upper right")
    for i, b in enumerate((8, 40)):
        rax = fig.add_axes([0.72, 0.55 - i * 0.45, 0.24, 0.36], projection="polar")
        rax.set_theta_direction(-1)
        rax.set_theta_zero_location("E")
        d = np.deg2rad([w.direction_deg for t in T for w in t["big"][b]])
        h, e = np.histogram(d, bins=16, range=(0, 2 * np.pi))
        rax.bar(e[:-1], h, width=2 * np.pi / 16, align="edge", color="#257de0",
                edgecolor="white", lw=1.5)
        rax.set_xticks(np.deg2rad([0, 90, 180, 270]))
        rax.set_xticklabels(["0° right", "90° down", "180° left\n(anterior?)", "270° up"], fontsize=8)
        rax.tick_params(axis="y", labelsize=7, colors="#777777")
        rax.set_title(f"{b} Hz directions, pooled ({len(d)} waves)", fontsize=10, pad=14)
    fig.suptitle(f"All downloaded trials ({len(T)}): {kind} waves", fontsize=12)
    path = os.path.join(OUT, "summary_all_trials.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print("saved", path)


if __name__ == "__main__":
    main()
