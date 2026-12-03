"""
wave_extract.py

Dieter: "a version of the data that extracts the waves and has basically
just wave information in it" -- for any frequency (8 Hz, ~15 Hz beta,
40 Hz gamma), including LOCAL waves in sub-regions, not only global sweeps.

Per trial, per band (centre, full width):
 1. JEDI -> -dF/F, same preprocessing as wave_compare.py (shared-signal
    removal, light spatial smoothing), THEN band-pass (Butterworth 3,
    filtfilt) -> Hilbert -> phase + amplitude envelope -> wrapped phase
    gradients between neighbouring pixels.
 2. Local agreement on a grid of G x G pixel squares (kept if >= 50% inside
    the eroded mask): agreement = |mean gradient| / mean |gradient|
    (= local PGD); local direction = angle of -mean gradient (0 = image
    right, 90 = image down); local speed = 2*pi*f / |mean gradient|.
 3. Null threshold: the same on pixel-shuffled data (same preprocessing),
    99th percentile of agreement over all squares and frames (0.25 s
    filter edges skipped). A square is ACTIVE at frame t if agreement >=
    threshold AND its band envelope >= its own median envelope.
 4. Waves = 3-D connected components (rows x cols x time, 26-connectivity)
    of the active volume, kept if they last >= half a cycle and cover >= 2
    squares at some frame. Neighbouring cells are only joined if their local
    directions differ by < MAX_DIR_JUMP_DEG (otherwise opposite waves that
    touch at the midline merge into one).
 5. One row of parameters per wave (see WAVE_FIELDS).
 6. Saves results/waves/waves_<trial>.mat (MATLAB struct array 'waves',
    uint16 label volumes 'labels_<f>Hz', plus 'dir_<f>Hz' / 'amp_<f>Hz'
    inside waves only, and 'info'), appends to all_waves.csv and prints a
    summary per band.
 7. Summary PNG per trial: wave timeline per band + rose plot.

Run:
  python wave_extract.py                                   (EMXJ21_0321 trials 59 65 66 90)
  python wave_extract.py data/EMXJ21_0321 --trials 59 65 66 90
  python wave_extract.py data/EMXJ19_0321_2022 --trials 2   (has mCherry)

In MATLAB:
  S = load('results/waves/waves_EMXJ21_0321-059.mat');
  S.waves(1)                     % parameters of wave 1
  L = S.labels_8Hz;              % grid_rows x grid_cols x T, 0 = no wave
  % square (r, c) (1-based) covers pixel rows S.info.grid_y0(r)+(1:G) and
  % columns S.info.grid_x0(c)+(1:G) of the 50x50 image (grid_y0 is 0-based)
"""
import argparse
import csv
import os
import warnings

import numpy as np
from scipy import ndimage
from scipy.io import savemat
from scipy.signal import hilbert

from detection import erode_mask, shuffle_pixels
import wave_core as wc
from wave_core import (FS, EDGE_S, preprocess, band_edges, bandpass, highpass,
                       gradients, split_hemispheres)

# ----------------------------------------------------------------- settings
BANDS = [(8, 4), (15, 6), (40, 10)]     # (centre Hz, full width Hz)
G = 6                     # grid square size in pixels (-> 8 x 8 squares)
MIN_IN_MASK = 0.5         # keep squares at least this fraction inside the eroded mask
NULL_PERCENTILE = 99      # of the shuffled control's agreement
REMOVE_SHARED = True      # same default as wave_compare.py
MIN_CYCLES = 0.5          # a wave must last at least this many cycles
MIN_SQUARES = 2           # ... and cover at least this many squares at some frame
MAX_DIR_JUMP_DEG = 60     # neighbouring active cells are only joined if their local
                          # directions differ by less than this. Without it, two waves
                          # running in OPPOSITE directions that touch (e.g. at the
                          # midline) merge into one. None = plain 26-connectivity
                          # (scipy.ndimage.label).
ANTERIOR_SIDE = "left"    # image side that is anterior (TO CONFIRM with Dieter)
AP_CONE_DEG = 45          # within this angle of the A-P axis -> front->back / back->front
LARGE_SQUARES = 4         # reporting only: "large" waves cover >= this many squares
MCH_FLAG_OVERLAP = 0.3    # mch_overlap above this -> possible hemodynamic bleed-through
MCH_MIN_VALID = 0.5       # mCherry squares need >= this fraction of their (JEDI) pixels
                          # valid in BOTH channels, otherwise they are dropped
SHUFFLE_SEED = 0
DEFAULT_FOLDER = "data/EMXJ21_0321"
DEFAULT_TRIALS = [59, 65, 66, 90]
OUT_DIR = "results/waves"

WAVE_FIELDS = [  # (name, description) -- order of the CSV columns / struct fields
    ("trial", "trial file name"),
    ("band_hz", "band centre (Hz)"),
    ("lo_hz", "band low edge (Hz)"),
    ("hi_hz", "band high edge (Hz)"),
    ("wave_id", "id in labels_<band>Hz (1..N, per band)"),
    ("t_start_s", "first frame (s from start of trial file)"),
    ("t_end_s", "last frame (s)"),
    ("duration_s", "duration (s)"),
    ("t_peak_s", "frame with the most active squares (s)"),
    ("max_squares", "most squares active at one frame"),
    ("area_pct", "max % of cortex pixels involved at one frame"),
    ("mean_area_pct", "mean % of cortex pixels involved over the wave"),
    ("centroid_row", "mean row of the wave's squares (0-based pixels, 50x50 image)"),
    ("centroid_col", "mean column (0-based pixels)"),
    ("hemisphere", "image half holding most of the wave (from the mask's midline)"),
    ("bilateral", "1 if active squares in both hemispheres at the same frame"),
    ("direction_deg", "agreement-weighted circular mean direction (0 = image right, 90 = image down)"),
    ("direction_spread_deg", "circular std of the local directions"),
    ("ap_label", "front->back / back->front / other (uses ANTERIOR_SIDE)"),
    ("speed_mm_s", "median local speed (mm/s, PIXEL_MM unconfirmed)"),
    ("mean_agreement", "mean local agreement (local PGD) over the wave"),
    ("amp_dff", "mean band envelope (dF/F units as stored, not normalised)"),
    ("band_power_share_pct", "band power / full-band power in the wave's squares during the wave"),
    ("mch_overlap", "fraction of the wave's (square, frame) cells also active in mCherry (NaN: no mCherry)"),
    ("mch_coverage", "fraction of the wave's cells in mCherry squares (>= 50% pixels valid in both channels)"),
    ("mch_flag", "1 if mch_overlap > MCH_FLAG_OVERLAP (possible bleed-through), 0 if not, NaN if no mCherry"),
]
FIELD_NAMES = [f for f, _ in WAVE_FIELDS]


# ----------------------------------------------------------------- grid
def gradient_valid(pix_valid):
    """(Y-1, X-1) map: a gradient position is valid if all three pixels it
    uses (y, x), (y, x+1), (y+1, x) are valid."""
    return pix_valid[:-1, :-1] & pix_valid[:-1, 1:] & pix_valid[1:, :-1]


def make_grid(emask, g=G):
    """Squares of g x g gradient positions on the (Y-1, X-1) gradient grid.
    Returns dict with y0, x0 (0-based pixel origins), valid (rows, cols),
    sel[r][c] (bool g x g, pixels inside the eroded mask), side, n_px."""
    em49 = emask[:-1, :-1]
    y0s = np.arange(0, em49.shape[0] - g + 1, g)
    x0s = np.arange(0, em49.shape[1] - g + 1, g)
    valid = np.zeros((len(y0s), len(x0s)), bool)
    sel = [[None] * len(x0s) for _ in y0s]
    for r, y0 in enumerate(y0s):
        for c, x0 in enumerate(x0s):
            s = em49[y0:y0 + g, x0:x0 + g]
            sel[r][c] = s
            valid[r, c] = s.sum() >= MIN_IN_MASK * g * g
    return dict(g=g, y0=y0s, x0=x0s, valid=valid, sel=sel,
                cy=y0s + g / 2, cx=x0s + g / 2)


def restrict_grid(grid, pix_valid, min_frac=MCH_MIN_VALID):
    """Same squares as `grid`, but each square only uses gradient positions
    whose pixels are all in pix_valid; squares keeping < min_frac of their
    positions are dropped."""
    gv = gradient_valid(pix_valid)
    g = grid["g"]
    out = dict(grid, valid=grid["valid"].copy(), sel=[row[:] for row in grid["sel"]])
    for r, y0 in enumerate(grid["y0"]):
        for c, x0 in enumerate(grid["x0"]):
            s = grid["sel"][r][c] & gv[y0:y0 + g, x0:x0 + g]
            out["sel"][r][c] = s
            out["valid"][r, c] = grid["valid"][r, c] and s.sum() >= min_frac * grid["sel"][r][c].sum()
    return out


def square_mean(arr, grid):
    """Mean of arr (Y, X, T) over each square's in-mask pixels -> (rows, cols, T)."""
    g = grid["g"]
    out = np.full(grid["valid"].shape + (arr.shape[2],), np.nan)
    for r, y0 in enumerate(grid["y0"]):
        for c, x0 in enumerate(grid["x0"]):
            if grid["valid"][r, c]:
                out[r, c] = arr[y0:y0 + g, x0:x0 + g][grid["sel"][r][c]].mean(0)
    return out


def local_agreement(gx, gy, grid):
    """Per square and frame: agreement (local PGD), mean gradient (mx, my)."""
    mx = square_mean(gx, grid)
    my = square_mean(gy, grid)
    mag = square_mean(np.hypot(gx, gy), grid)
    agree = np.hypot(mx, my) / np.maximum(mag, 1e-9)
    return agree, mx, my


def keep_frames(n):
    keep = np.zeros(n, bool)
    e = int(EDGE_S * FS)
    keep[e:n - e] = True
    return keep


# ----------------------------------------------------------------- detection
def band_fields(pp, grid, lo, hi):
    """Band-pass -> Hilbert -> envelope, local agreement and direction per square."""
    bp = bandpass(pp, lo, hi)
    an = hilbert(bp, axis=2)
    gx, gy = gradients(np.angle(an))
    agree, mx, my = local_agreement(gx, gy, grid)
    env = square_mean(np.abs(an), grid)
    return dict(bp=bp, agree=agree, mx=mx, my=my, env=env)


def detect_band(pp, pp_shuf, grid, centre, width, keep):
    """Steps 1-4 for one band. Returns fields, threshold, active volume and
    the (relabelled 1..N) wave label volume."""
    lo, hi = band_edges(centre, width)
    F = band_fields(pp, grid, lo, hi)
    null = band_fields(pp_shuf, grid, lo, hi)["agree"]
    v = grid["valid"]
    thr = float(np.percentile(null[v][:, keep], NULL_PERCENTILE))
    env_med = np.nanmedian(F["env"][:, :, keep], axis=2)
    with np.errstate(invalid="ignore"):
        active = ((F["agree"] >= thr) & (F["env"] >= env_med[:, :, None])
                  & v[:, :, None] & keep[None, None, :])
    direction = np.degrees(np.arctan2(-F["my"], -F["mx"])) % 360
    labels = label_waves(active, centre, direction)
    F.update(lo=lo, hi=hi, centre=centre, width=width, thr=thr, active=active,
             labels=labels, env_med=env_med)
    return F


def connected_components(active, direction=None, max_jump=MAX_DIR_JUMP_DEG):
    """26-connected components of a 3-D bool volume. With `direction`
    (degrees, same shape) and max_jump, two neighbouring cells are only
    joined if their directions differ by less than max_jump degrees."""
    if direction is None or max_jump is None:
        return ndimage.label(active, structure=np.ones((3, 3, 3), int))
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components as cc
    idx = -np.ones(active.shape, np.int64)
    n = int(active.sum())
    idx[active] = np.arange(n)
    src, dst = [], []
    R, C, T = active.shape
    for dr in (-1, 0, 1):          # 13 "forward" offsets cover all 26 neighbours
        for dc in (-1, 0, 1):
            for dt in (0, 1):
                if (dt, dr, dc) <= (0, 0, 0):
                    continue
                a = (slice(max(0, -dr), R - max(0, dr)), slice(max(0, -dc), C - max(0, dc)),
                     slice(0, T - dt))
                b = (slice(max(0, dr), R - max(0, -dr) if dr < 0 else R),
                     slice(max(0, dc), C - max(0, -dc) if dc < 0 else C), slice(dt, T))
                both = active[a] & active[b]
                diff = np.abs((direction[a] - direction[b] + 180) % 360 - 180)
                ok = both & (diff < max_jump)
                src.append(idx[a][ok]); dst.append(idx[b][ok])
    src, dst = np.concatenate(src), np.concatenate(dst)
    g = coo_matrix((np.ones(len(src)), (src, dst)), shape=(n, n))
    n_comp, comp = cc(g, directed=False)
    lab = np.zeros(active.shape, np.int32)
    lab[active] = comp + 1
    return lab, n_comp


def label_waves(active, centre, direction=None):
    lab, n = connected_components(active, direction)
    min_frames = MIN_CYCLES * FS / centre
    out = np.zeros(active.shape, np.uint16)
    new_id = 0
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        sub = lab[sl] == k
        n_frames = sl[2].stop - sl[2].start
        if n_frames < min_frames or sub.sum(axis=(0, 1)).max() < MIN_SQUARES:
            continue
        new_id += 1
        out[sl][sub] = new_id
    return out


# ----------------------------------------------------------------- parameters
def circ_stats(angles_deg, weights):
    a = np.deg2rad(angles_deg)
    w = weights / max(weights.sum(), 1e-12)
    C, S = (w * np.cos(a)).sum(), (w * np.sin(a)).sum()
    R = np.clip(np.hypot(C, S), 1e-12, 1)
    return float(np.degrees(np.arctan2(S, C)) % 360), float(np.degrees(np.sqrt(-2 * np.log(R))))


def ap_label(direction_deg):
    ant = {"left": (-1, 0), "right": (1, 0), "top": (0, -1), "bottom": (0, 1)}[ANTERIOR_SIDE]
    d = np.deg2rad(direction_deg)
    dot = np.cos(d) * ant[0] + np.sin(d) * ant[1]
    c = np.cos(np.deg2rad(AP_CONE_DEG))
    return "back->front" if dot >= c else "front->back" if dot <= -c else "other"


def square_sides(grid, axis, mid):
    """0 / 1 = which hemisphere a square lies in, -1 = it straddles the midline."""
    g = grid["g"]
    rr, cc = np.meshgrid(grid["y0"], grid["x0"], indexing="ij")
    start = cc if axis == "vertical" else rr
    side = np.where(start + g <= mid, 0, np.where(start >= mid, 1, -1))
    return side


def wave_params(F, k, ctx, mch=None):
    """Parameter row for wave k of band F."""
    r, c, t = np.nonzero(F["labels"] == k)
    t0, t1 = int(t.min()), int(t.max())
    counts = np.bincount(t - t0)
    px = ctx["sq_px"][r, c]
    area_t = np.bincount(t - t0, weights=px) / ctx["n_cortex"] * 100
    side = ctx["side"][r, c]
    n_side = [(side == 0).sum(), (side == 1).sum()]
    both_t = (np.bincount(t[side == 0] - t0, minlength=t1 - t0 + 1) > 0) & \
             (np.bincount(t[side == 1] - t0, minlength=t1 - t0 + 1) > 0)
    hemi = ctx["names"][int(np.argmax(n_side))] if max(n_side) > 0 else "midline"
    mx, my = F["mx"][r, c, t], F["my"][r, c, t]
    agree = F["agree"][r, c, t]
    dirs = np.degrees(np.arctan2(-my, -mx)) % 360
    direction, spread = circ_stats(dirs, agree)
    speed = 2 * np.pi * F["centre"] / np.maximum(np.hypot(mx, my), 1e-9)
    bpow = ctx["band_pow"][F["centre"]][r, c, t].sum()
    fpow = ctx["full_pow"][r, c, t].sum()
    row = dict(trial=ctx["trial"], band_hz=F["centre"], lo_hz=F["lo"], hi_hz=F["hi"],
               wave_id=k, t_start_s=t0 / FS, t_end_s=t1 / FS,
               duration_s=(t1 - t0 + 1) / FS, t_peak_s=(t0 + int(np.argmax(counts))) / FS,
               max_squares=int(counts.max()), area_pct=float(area_t.max()),
               mean_area_pct=float(area_t.mean()),
               centroid_row=float(ctx["cy"][r].mean()), centroid_col=float(ctx["cx"][c].mean()),
               hemisphere=hemi, bilateral=int(both_t.any()),
               direction_deg=direction, direction_spread_deg=spread,
               ap_label=ap_label(direction), speed_mm_s=float(np.median(speed)),
               mean_agreement=float(agree.mean()), amp_dff=float(F["env"][r, c, t].mean()),
               band_power_share_pct=float(100 * bpow / max(fpow, 1e-12)),
               mch_overlap=np.nan, mch_coverage=np.nan, mch_flag=np.nan)
    if mch is not None:
        cov = mch["covered"][r, c]
        row["mch_coverage"] = float(cov.mean())
        if cov.any():
            ov = float(mch["active"][r[cov], c[cov], t[cov]].mean())
            row["mch_overlap"] = ov
            row["mch_flag"] = float(ov > MCH_FLAG_OVERLAP)
    return row


# ----------------------------------------------------------------- mCherry
load_mcherry_dff = wc.load_mcherry_dff     # NaN where invalid, F0 = mean over valid frames


# ----------------------------------------------------------------- main pipeline
def extract(jedi, mask, trial="trial", mch=None, mch_has=None, bands=BANDS,
            remove_shared=REMOVE_SHARED, verbose=True):
    """Run steps 1-5 on arrays. jedi: -dF/F (Y, X, T); mask: the session mask
    (bool Y x X); mch: optional mCherry dF/F (same shape, NaN where invalid),
    mch_has: bool map of pixels where mCherry has data. The mCherry analysis
    only uses pixels valid in BOTH channels (and inside the mask); mCherry
    squares with < MCH_MIN_VALID valid positions are dropped. Returns dict with 'rows' (list of dicts),
    'bands' (per-band fields incl. labels), grid, ctx."""
    n = jedi.shape[2]
    keep = keep_frames(n)
    emask = erode_mask(mask, 2)
    grid = make_grid(emask)
    h1, h2, axis, mid, names, sym = split_hemispheres(emask)

    pp = preprocess(jedi, mask, remove_shared)
    pp_shuf = preprocess(shuffle_pixels(jedi, mask, seed=SHUFFLE_SEED), mask, remove_shared)
    full_pow = square_mean(highpass(pp) ** 2, grid)

    g = grid["g"]
    sq_px = np.zeros(grid["valid"].shape)
    for r, y0 in enumerate(grid["y0"]):
        for c, x0 in enumerate(grid["x0"]):
            sq_px[r, c] = mask[y0:y0 + g, x0:x0 + g].sum() if grid["valid"][r, c] else 0
    ctx = dict(trial=trial, sq_px=sq_px, n_cortex=int(mask.sum()), names=names,
               side=square_sides(grid, axis, mid), cy=grid["cy"], cx=grid["cx"],
               full_pow=full_pow, band_pow={}, axis=axis, mid=mid, sym=sym)

    mch_pp = mch_pp_shuf = covered = mgrid = mch_mask = None
    if mch is not None:
        jedi_valid = np.isfinite(jedi).all(axis=2) & (np.nan_to_num(jedi).std(axis=2) > 0)
        has = mch_has if mch_has is not None else np.isfinite(mch).all(axis=2)
        mch_mask = mask & has & jedi_valid            # valid in BOTH channels
        # pixels outside mch_mask get weight 0 in preprocess (mask-normalised
        # smoothing, shared signal over mch_mask only) and are never sampled
        # by the mCherry grid, so filling them is only to keep filtfilt happy
        mch_in = np.where(mch_mask[:, :, None], mch, 0.0)
        mch_pp = preprocess(mch_in, mch_mask, remove_shared)
        mch_pp_shuf = preprocess(shuffle_pixels(mch_in, mch_mask, seed=SHUFFLE_SEED),
                                 mch_mask, remove_shared)
        mgrid = restrict_grid(grid, mch_mask)
        covered = mgrid["valid"]

    rows, out_bands = [], {}
    for centre, width in bands:
        F = detect_band(pp, pp_shuf, grid, centre, width, keep)
        ctx["band_pow"][centre] = square_mean(F["bp"] ** 2, grid)
        mres = None
        if mch is not None:
            M = detect_band(mch_pp, mch_pp_shuf, mgrid, centre, width, keep)
            mres = dict(active=M["active"] & covered[:, :, None], covered=covered, thr=M["thr"])
            F["mch_thr"] = M["thr"]
            F["mch_active_frac"] = float(M["active"][covered].mean()) if covered.any() else np.nan
        n_w = int(F["labels"].max())
        band_rows = [wave_params(F, k, ctx, mres) for k in range(1, n_w + 1)]
        rows += band_rows
        del F["bp"]                     # big; recomputed for display by wave_view.py
        out_bands[centre] = F
        if verbose:
            print(f"  {centre:>3} Hz ({F['lo']:g}-{F['hi']:g} Hz): null threshold "
                  f"{F['thr']:.2f}, {n_w} waves, {100 * F['active'][grid['valid']].mean():.2f}% "
                  f"of square-frames active"
                  + (f"; mCherry: threshold {F['mch_thr']:.2f}, {100 * F['mch_active_frac']:.1f}% "
                     f"of covered square-frames active (= chance level of mch_overlap)"
                     if mch is not None else ""))
    return dict(rows=rows, bands=out_bands, grid=grid, ctx=ctx, emask=emask, keep=keep,
                mch_mask=mch_mask, mch_grid_valid=covered)


# ----------------------------------------------------------------- saving
def waves_struct(rows):
    """List of dicts -> numpy structured array (savemat writes a MATLAB struct array)."""
    dt = [(f, object) for f in FIELD_NAMES]
    arr = np.zeros((len(rows),), dtype=dt)
    for i, row in enumerate(rows):
        for f in FIELD_NAMES:
            v = row[f]
            arr[i][f] = v if isinstance(v, str) else float(v)
    return arr


def save_mat(res, path, src_path, mask, window=None):
    grid, ctx = res["grid"], res["ctx"]
    d = {"waves": waves_struct(res["rows"])}
    for centre, F in res["bands"].items():
        lab = F["labels"]
        inside = lab > 0
        d[f"labels_{centre}Hz"] = lab
        d[f"dir_{centre}Hz"] = np.where(
            inside, np.degrees(np.arctan2(-F["my"], -F["mx"])) % 360, np.nan).astype(np.float32)
        d[f"amp_{centre}Hz"] = np.where(inside, F["env"], np.nan).astype(np.float32)
    bands = list(res["bands"].values())
    d["info"] = dict(
        file=os.path.relpath(src_path) if src_path else "synthetic",
        bands_centre_width=np.array([[F["centre"], F["width"]] for F in bands], float),
        bands_lo_hi=np.array([[F["lo"], F["hi"]] for F in bands], float),
        null_threshold=np.array([F["thr"] for F in bands]),
        mch_null_threshold=np.array([F.get("mch_thr", np.nan) for F in bands]),
        null_percentile=NULL_PERCENTILE, G=grid["g"],
        grid_y0=grid["y0"].astype(float), grid_x0=grid["x0"].astype(float),
        grid_valid=grid["valid"].astype(np.uint8),
        grid_note="labels(r,c,t): square r,c covers pixel rows grid_y0(r)+(1:G), "
                  "cols grid_x0(c)+(1:G) (MATLAB 1-based) of the 50x50 image; t = frame",
        FS=float(FS), PIXEL_MM=wc.PIXEL_MM, mask=mask.astype(np.uint8),
        eroded_mask=res["emask"].astype(np.uint8),
        mch_mask=(res["mch_mask"].astype(np.uint8) if res.get("mch_mask") is not None
                  else np.zeros((0, 0))),
        mch_grid_valid=(res["mch_grid_valid"].astype(np.uint8)
                        if res.get("mch_grid_valid") is not None else np.zeros((0, 0))),
        mch_min_valid=MCH_MIN_VALID,
        mask_orient=wc.MASK_ORIENT, remove_shared=int(REMOVE_SHARED),
        smooth_sigma=wc.SMOOTH_SIGMA, edge_s=EDGE_S, min_cycles=MIN_CYCLES,
        min_squares=MIN_SQUARES, anterior_side=ANTERIOR_SIDE,
        midline_axis=ctx["axis"], midline_pos=float(ctx["mid"]),
        hemisphere_names=np.array(ctx["names"], dtype=object),
        dieter_window_frames_0based=np.array(window if window else [], float),
        direction_convention="0 = image right, 90 = image down (direction of travel)",
        field_descriptions={f: dsc for f, dsc in WAVE_FIELDS},
    )
    savemat(path, d, do_compression=True, long_field_names=True)


def append_csv(rows, csv_path, trials):
    """Replace this run's trials in all_waves.csv (so re-running is safe)."""
    old = []
    if os.path.isfile(csv_path):
        with open(csv_path, newline="") as f:
            old = [r for r in csv.DictReader(f) if r["trial"] not in trials]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELD_NAMES)
        w.writeheader()
        w.writerows(old)
        for r in rows:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})


def summarize(rows, bands=BANDS, header=""):
    if header:
        print(header)
    for centre, _ in bands:
        rs = [r for r in rows if r["band_hz"] == centre]
        if not rs:
            print(f"  {centre:>3} Hz: 0 waves")
            continue
        dirs = np.array([r["direction_deg"] for r in rs])
        hist = np.histogram((dirs + 22.5) % 360, bins=8, range=(0, 360))[0]
        mch = np.array([r["mch_flag"] for r in rs], float)
        mch_txt = (f"{100 * np.nanmean(mch):.0f}%" if np.isfinite(mch).any() else "n/a")
        n_large = sum(r["max_squares"] >= LARGE_SQUARES for r in rs)
        print(f"  {centre:>3} Hz: {len(rs)} waves ({n_large} with >= {LARGE_SQUARES} squares) | median duration "
              f"{np.median([r['duration_s'] for r in rs]):.3f} s | median area "
              f"{np.median([r['area_pct'] for r in rs]):.1f}% | bilateral "
              f"{100 * np.mean([r['bilateral'] for r in rs]):.0f}% | mch_flag {mch_txt}")
        print("        directions  " + "  ".join(f"{d:>3}:{h}" for d, h in
                                                   zip(range(0, 360, 45), hist)))


# ----------------------------------------------------------------- figure
def summary_png(res, path, title, window=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    rows, bands = res["rows"], list(res["bands"].values())
    n = res["keep"].size
    cmap, norm = plt.get_cmap("hsv"), Normalize(0, 360)
    fig = plt.figure(figsize=(15, 2.6 * len(bands) + 1))
    for i, F in enumerate(bands):
        ax = fig.add_axes([0.06, 0.08 + (len(bands) - 1 - i) * 0.88 / len(bands),
                           0.70, 0.88 / len(bands) - 0.07])
        rs = [r for r in rows if r["band_hz"] == F["centre"]]
        if window:
            ax.axvspan(window[0] / FS, window[1] / FS, color="orange", alpha=0.2, lw=0,
                       label="Dieter's window")
        for r in rs:
            ax.bar(r["t_start_s"], r["area_pct"], width=r["duration_s"], align="edge",
                   color=cmap(norm(r["direction_deg"])), alpha=0.8,
                   edgecolor="k" if r["bilateral"] else "none", lw=0.6)
        ax.set_xlim(0, n / FS)
        ax.set_ylim(0, max([5] + [1.15 * r["area_pct"] for r in rs]))
        ax.set_ylabel("area %\n(max)", fontsize=8)
        ax.set_title(f"{F['centre']} Hz ({F['lo']:g}-{F['hi']:g} Hz): {len(rs)} waves "
                     f"(null threshold {F['thr']:.2f}); bar colour = direction, "
                     f"black edge = bilateral", fontsize=9, loc="left")
        if window:
            ax.legend(loc="upper right", fontsize=7)
        ax.tick_params(labelsize=7)
        if i == len(bands) - 1:
            ax.set_xlabel("time from start of trial file (s)", fontsize=8)
        rax = fig.add_axes([0.80, 0.08 + (len(bands) - 1 - i) * 0.88 / len(bands),
                            0.16, 0.88 / len(bands) - 0.07], projection="polar")
        rax.set_theta_direction(-1)        # image convention: 90 deg = down
        rax.set_theta_zero_location("E")
        if rs:
            d = np.deg2rad([r["direction_deg"] for r in rs])
            h, e = np.histogram(d, bins=16, range=(0, 2 * np.pi))
            rax.bar(e[:-1], h, width=2 * np.pi / 16, align="edge",
                    color=cmap(norm(np.degrees(e[:-1]) + 11.25)), edgecolor="k", lw=0.4)
        rax.set_xticks(np.deg2rad([0, 90, 180, 270]))
        rax.set_xticklabels(["0 right", "90 down", "180 left", "270 up"], fontsize=7)
        rax.tick_params(labelsize=6)
    fig.suptitle(title, fontsize=11)
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------- CLI
def files_for(folder, trials):
    files = wc.list_files(folder)
    if not trials:
        return files
    by_num = {wc.trial_number(f): f for f in files}
    missing = [t for t in trials if t not in by_num]
    if missing:
        print(f"WARNING: trials {missing} not found in {folder}")
    return [by_num[t] for t in trials if t in by_num]


def run_folder(folder, trials=None, out_dir=OUT_DIR, use_mch=True):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    os.makedirs(out_dir, exist_ok=True)
    files = files_for(folder, trials)
    if not files:
        raise SystemExit(f"no trials to process in {folder}")
    mask_png = wc.mask_png_for(folder)
    # ONE mask per session, from JEDI, built from every trial of the session
    mask = wc.session_mask(wc.list_files(folder), mask_png)
    all_rows = []
    for path in files:
        name = wc.trial_name(path)
        print(f"\n=== {name} ===")
        jedi = wc.load_channel(path, "JEDI")
        mch, has = load_mcherry_dff(path) if use_mch else (None, None)
        if mch is None:
            print("  no mCherry in this file -> mch_overlap = NaN")
        res = extract(jedi, mask, trial=name, mch=mch, mch_has=has)
        win = wc.trial_window(path, jedi.shape[2])
        save_mat(res, os.path.join(out_dir, f"waves_{name}.mat"), path, mask, win)
        summary_png(res, os.path.join(out_dir, f"waves_{name}.png"),
                    f"{name}: extracted waves (G = {G} px, null {NULL_PERCENTILE}th pct, "
                    f"shared signal {'removed' if REMOVE_SHARED else 'kept'})", win)
        summarize(res["rows"], header=f"  summary {name}:")
        if win:
            for centre, _ in BANDS:
                inwin = [r for r in res["rows"] if r["band_hz"] == centre
                         and r["t_end_s"] >= win[0] / FS and r["t_start_s"] <= win[1] / FS]
                big = [r for r in inwin if r["max_squares"] >= LARGE_SQUARES]
                print(f"  in Dieter's window ({win[0] / FS:.2f}-{win[1] / FS:.2f} s), {centre} Hz: "
                      f"{len(inwin)} waves, {len(big)} large: " + ", ".join(
                          f"#{r['wave_id']} {r['direction_deg']:.0f} deg {r['area_pct']:.0f}%"
                          for r in big))
        all_rows += res["rows"]
    append_csv(all_rows, os.path.join(out_dir, "all_waves.csv"),
               {wc.trial_name(p) for p in files})
    summarize(all_rows, header=f"\n=== ALL {len(files)} trials ===")
    print(f"\nsaved to {out_dir}/: waves_<trial>.mat, waves_<trial>.png, all_waves.csv")
    return all_rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("folder", nargs="?", default=None)
    ap.add_argument("--trials", type=int, nargs="*", help="trial numbers (default: all in folder)")
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--no-mch", action="store_true", help="skip the mCherry comparison")
    a = ap.parse_args()
    folder = a.folder or DEFAULT_FOLDER
    trials = a.trials if a.trials else (DEFAULT_TRIALS if a.folder is None else None)
    run_folder(folder, trials, a.out, use_mch=not a.no_mch)


if __name__ == "__main__":
    main()
