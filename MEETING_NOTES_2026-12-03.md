# Meeting with Dieter: 3 Dec 2026

JEDI-1P voltage imaging, 50x50 px, 200 Hz, ~10 s trials. JEDI = `datBRLSreg` (dF/F, hemodynamics
regressed out; plotted as -dF/F). Directions are in **image** coordinates: 0° = moving right,
90° = moving down. All times are seconds from the start of the trial file.

## 1. What was built

| file | what it does |
|---|---|
| `wave_extract.py` | **Main deliverable.** Extracts waves (global *and* local) in any band, one row of parameters per wave. Saves `results/waves/waves_<trial>.mat` (MATLAB struct array + label volumes), `all_waves.csv`, and a summary PNG per trial |
| `wave_view.py` | Waves-only viewer: full band-passed activity (left) next to **only** the detected waves (right), on the same colour scale. Shows how much band power lies inside the waves vs what is left |
| `show_waves.m` | MATLAB replay of a `waves_<trial>.mat` (untested: no MATLAB on this machine) |
| `wave_core.py` | Shared loading / mask / preprocessing / phase-gradient code, used by all the viewers and the extractor |
| `wave_compare.py` | (renamed from `wave-compare.py`) Fixed mask orientation; one mask per session from JEDI, also used for mCherry; band-width sliders; **SHARED colour scale** (default; every panel uses the raw signal's limits, so 40 Hz no longer looks inflated); Play speed 1/2/4 frames |
| `check_mcherry.py` | mCherry sanity check: value range, heartbeat-band alignment test, NaN footprints, heartbeat peak |
| `test_wave_extract.py` | Synthetic validation of the extractor |
| `plot_traces.py`, `flow_gui.py` | No-argument default + `--trial N`; quiver arrows no longer flipped vertically |

Run: `python wave_extract.py` (EMXJ21_0321 trials 59 65 66 90) → `python wave_view.py --trial 59 --band 8`.
In MATLAB: `S = load('results/waves/waves_EMXJ21_0321-059.mat'); S.waves(1)`.

## 2. Method and parameters

Per trial and per band:

1. -dF/F → remove the shared (mean) signal → Gaussian smoothing σ = 1 px → band-pass (Butterworth, order 3, filtfilt) → Hilbert → phase and amplitude envelope → wrapped phase differences between neighbouring pixels.
2. **Local agreement** on 6×6 px squares (an 8×8 grid; a square is kept if ≥ 50 % of it lies inside the mask eroded by 2 px). Agreement = |mean gradient| / mean |gradient| (local PGD). Direction = angle of −(mean gradient). Speed = 2πf / |mean gradient|.
3. **Null threshold** = 99th percentile of agreement on pixel-shuffled data (same preprocessing; 0.25 s skipped at each edge). Observed thresholds: 0.74 to 0.79. A square is **active** when agreement ≥ threshold **and** its envelope is at least its own median over the trial.
4. **Waves** = 3-D connected groups of active squares (rows × cols × time, 26-connectivity). A wave must last at least half a cycle and cover at least 2 squares at some frame. ⚠ *One change from the plan:* neighbouring squares are joined only if their local directions differ by less than 60° (`MAX_DIR_JUMP_DEG`). Without this, two waves running in opposite directions merge where they meet at the midline, and the synthetic test failed. Set it to `None` for plain connectivity.
5. Bands: **8 Hz (6–10), 15 Hz (12–18), 40 Hz (35–45)**.

| setting | value | where |
|---|---|---|
| `PIXEL_MM` | 0.2 (**unconfirmed**) | `wave_core.py` |
| `MASK_ORIENT` | "rotated 90 deg" (fixed; the automatic guess tied at IoU 0.77 with its mirror image) | `wave_core.py` |
| EMXJ21 mask | `EMXJ21_20220406_true_mask.png`, also used for the 0321 session | `wave_core.py` |
| EMXJ19 mask | "auto": variance map averaged over the session's JEDI trials | `wave_core.py` |
| `G`, `MIN_IN_MASK` | 6 px, 0.5 | `wave_extract.py` |
| `NULL_PERCENTILE` | 99 | |
| `MIN_CYCLES`, `MIN_SQUARES` | 0.5, 2 | |
| `MAX_DIR_JUMP_DEG` | 60 | |
| `ANTERIOR_SIDE`, `AP_CONE_DEG` | "left" (**to confirm**), ±45° | |
| `MCH_FLAG_OVERLAP` | 0.3 | |
| `LARGE_SQUARES` | 4 (used for reporting only) | |

**Wave parameters (one row per wave):**
- trial, band_hz, lo_hz, hi_hz, wave_id
- t_start_s, t_end_s, duration_s, t_peak_s
- max_squares, area_pct (maximum % of cortex pixels), mean_area_pct
- centroid_row, centroid_col, hemisphere, bilateral
- direction_deg (agreement-weighted circular mean), direction_spread_deg (circular std), ap_label
- speed_mm_s (median), mean_agreement
- amp_dff (mean envelope in stored dF/F units, **not normalised**)
- band_power_share_pct (band power / full-band power in the wave's squares, i.e. relative to **total** power)
- mch_overlap, mch_coverage, mch_flag

**The .mat file contains:**
- `waves`: struct array, one element per wave.
- `labels_8Hz`, `labels_15Hz`, `labels_40Hz`: uint16 arrays, 8 × 8 × T, holding wave ids (0 = no wave).
- `dir_<f>Hz`, `amp_<f>Hz`: local direction and amplitude, inside waves only.
- `info`: bands, thresholds, grid origins, mask, FS, PIXEL_MM, settings, and a description of every field.

## 3. Validation

**Synthetic data** (`test_wave_extract.py`): 8 Hz waves running in opposite directions in the two halves (2–6 s), plus a 40 Hz wave moving down (6–8 s).

| | expected | found |
|---|---|---|
| 8 Hz, image-left | 180°, 20 mm/s | **180°**, 2.4–5.7 s, 37 % area, 19.7 mm/s, spread 5° |
| 8 Hz, image-right | 0°, 20 mm/s | **0° (360°)**, 2.4–5.6 s, 47 % area, 21.3 mm/s, spread 7° |
| 40 Hz | 90°, 80 mm/s | **90°**, 6.2–7.8 s, 84 % area, 80.1 mm/s, spread 4° |
| shuffled synthetic | ~no waves | 8 Hz: 0, 15 Hz: 0, 40 Hz: 3 tiny ones (2 squares, ≤ 0.05 s) |

**Shuffled real data** (EMXJ21 trials 59, 65, 66, 90, run through the same pipeline): 7 waves in total vs 584 on the real data, and **0 with ≥ 4 squares**.

**Caveat on small waves.** The synthetic 15 Hz band contains no signal, but its spatially smooth background noise still produced 23 small events (22 of them < 4 squares). Shuffling destroys that smoothness, so the shuffled null does not catch these events. Treat 2–3 square "waves" as candidates. Waves with **≥ 4 squares are the robust set**: real trials have about 4–26 per band, while pure smooth noise gave about 1.

## 4. Results (EMXJ21_0321 trials 59, 65, 66, 90; EMXJ19_0321 trials 2, 10)

Abbreviations: "≥4 sq" = waves covering at least 4 squares (the robust set). B→F = back→front, F→B = front→back. Main direction = most common 45° bin among the large waves. ap_label assumes anterior = image-left (unconfirmed).

| trial | band | waves (≥4 sq) | median duration (s) | median area % | bilateral % | main direction (large waves) | large waves: B→F / F→B / other | median speed (mm/s) | band power share % | mch_flag % |
|---|---|---|---|---|---|---|---|---|---|---|
| 059 | 8 Hz | 40 (19) | 0.26 | 7.3 | 8 | 225° (5/19) | 9 / 4 / 6 | 47 | 19.2 | n/a |
| 059 | 15 Hz | 59 (26) | 0.20 | 6.8 | 12 | 225° (7/26) | 11 / 4 / 11 | 66 | 4.7 | n/a |
| 059 | 40 Hz | 49 (4) | 0.07 | 4.9 | 0 | 225° (3/4) | 2 / 0 / 2 | 139 | 0.7 | n/a |
| 065 | 8 Hz | 41 (15) | 0.26 | 4.9 | 10 | 270° (5/15) | 1 / 3 / 11 | 40 | 13.6 | n/a |
| 065 | 15 Hz | 63 (20) | 0.15 | 4.9 | 8 | 270° (6/20) | 1 / 5 / 14 | 59 | 4.6 | n/a |
| 065 | 40 Hz | 50 (4) | 0.08 | 4.9 | 2 | 90° (1/4) | 0 / 1 / 3 | 139 | 1.3 | n/a |
| 066 | 8 Hz | 26 (15) | 0.34 | 9.4 | 15 | 180° (5/15) | 7 / 3 / 5 | 49 | 33.8 | n/a |
| 066 | 15 Hz | 68 (20) | 0.16 | 4.9 | 7 | 225° (4/20) | 7 / 4 / 9 | 67 | 6.3 | n/a |
| 066 | 40 Hz | 53 (15) | 0.09 | 4.9 | 4 | 315° (5/15) | 4 / 1 / 10 | 160 | 1.0 | n/a |
| 090 | 8 Hz | 32 (17) | 0.23 | 9.3 | 9 | 90° (4/17) | 8 / 1 / 8 | 51 | 18.4 | n/a |
| 090 | 15 Hz | 61 (19) | 0.15 | 6.4 | 10 | 270° (8/19) | 4 / 1 / 14 | 72 | 4.7 | n/a |
| 090 | 40 Hz | 42 (6) | 0.10 | 4.9 | 2 | 45° (2/6) | 0 / 2 / 4 | 155 | 0.4 | n/a |
| J19-002 | 8 Hz | 46 (15) | 0.21 | 7.6 | 13 | 90° (5/15) | 2 / 1 / 12 | 41 | 15.8 | 11 |
| J19-002 | 15 Hz | 53 (21) | 0.17 | 7.8 | 15 | 45° (5/21) | 3 / 6 / 12 | 69 | 5.7 | 4 |
| J19-002 | 40 Hz | 59 (5) | 0.07 | 5.3 | 0 | 45° (1/5) | 1 / 1 / 3 | 136 | 0.7 | 2 |
| J19-010 | 8 Hz | 43 (18) | 0.23 | 8.0 | 21 | 270° (4/18) | 3 / 5 / 10 | 35 | 9.9 | 29 |
| J19-010 | 15 Hz | 64 (22) | 0.16 | 7.6 | 16 | 90° (4/22) | 4 / 4 / 14 | 62 | 4.0 | 11 |
| J19-010 | 40 Hz | 63 (6) | 0.09 | 5.3 | 5 | 90° (3/6) | 0 / 0 / 6 | 145 | 0.9 | 3 |

**Dieter's windows (8 Hz):**
- **Trial 59** (frames 1143–1454 = 5.71–7.26 s): wave **#4**, 5.16–8.17 s, **55 % of cortex, bilateral**, mean direction 193° (**back→front**), 46 mm/s, 37 % of total power in those squares. Two smaller one-hemisphere waves overlap the window: #3 (209°) and #8 (38°).
- **Trial 90** (frames 830–1133 = 4.14–5.66 s): wave **#3**, 2.98–6.86 s, **74 % of cortex, bilateral**, 177° (**back→front**), 61 mm/s, 35 % of power.
- Both are long episodes (3–4 s) with a large direction spread (75–80°). The direction turns during the episode; for example, #4 points at 49° at 6.25 s. The single mean direction summarises a rotating pattern, so look at `dir_8Hz` frame by frame. Should long episodes be split?

**Trial 66:**
- **8 Hz:** wave **#5**, 8.14–9.99 s, **bilateral, 186° (back→front), 64 % of cortex**, 44 % of power. The viewer shows a clean planar front sweeping image-left in both hemispheres at once (`waveview_066_8Hz_f1750.png`). Another back→front wave, #17 (0.78–1.9 s, 180°), is in one hemisphere only.
- **40 Hz:** 5 large events at **1.16–1.85 s** in both hemispheres. There is a second cluster at 5.5–6.4 s (6 events). Trial 66 has 15 large 40 Hz waves vs 4–6 in the other trials. ⚠ The 1.5 s events sit at the **image-left edge of the mask** in both hemispheres (`waveview_066_40Hz_f300.png`). That is frontal if left is anterior, but it could also be an edge or motion artefact. Their band power share is small (1–2 %).

**mCherry (EMXJ19, all 5 trials; `check_mcherry.py`, `wave_extract.py`):**
- **Alignment:** Dieter confirmed that `imAdetrended` and `datBRLSreg` are aligned and stored in the same format. The earlier "misaligned" result was wrong: it compared std maps, which differ between a voltage signal and a blood-flow signal even when the pixels match.
- **Our heartbeat test can't confirm alignment either way.** We band-passed both channels at the mCherry heartbeat (peak ± 1.5 Hz) and computed the per-pixel |r| for 7 transforms × 121 shifts. Scores are 0.12–0.18 for every candidate, against a chance level of 0.09–0.10 (mCherry shifted in time), with no sharp peak. "As stored, shift 0" ranks 103rd–678th of 847, and the best candidate is a different transform or an edge shift in all 5 trials. After removing the shared heartbeat, all scores sit at chance. The heartbeat in JEDI has no local spatial structure (the hemodynamic regression removed it), so this signal can't localise pixels. The alignment therefore rests on Dieter's confirmation.
- **NaN footprint:** in every trial, `imAdetrended` is NaN in exactly 1024 px: rows 0–13 and columns 41–49. mCherry is a NaN-padded 36×41 rectangle (rows 14–49, cols 0–40), with no partly-NaN pixels and 2–28 all-zero pixels. `datBRLSreg` is NaN in a different place: a 235–246 px strip along the image-left edge plus parts of the top and bottom rows, with no zeros. Only 65–90 px are NaN in both. Of the 1354 JEDI session-mask pixels, 1048 have data in both channels and 306 have no mCherry. Figures: `results/mcherry/check_mcherry_<trial>_footprint.png`.
- **Values:** `imAdetrended` is raw camera units (0–4583, per-pixel mean ~1170, std ~9, about 0.8 % fluctuation). It is converted to F/F0 − 1, with F0 = each pixel's mean over its valid frames.
- **Heartbeat:** every trial has a sharp mCherry peak at **8.2–12.1 Hz** (8–14 Hz search), 11–48× the surrounding 4–20 Hz power.
- **NaN-safe analysis (new):** the mCherry wave detection now only uses pixels valid in both channels, NaNs are never set to zero, and squares with < 50 % valid pixels are dropped (81 % of wave cells are covered).
- **Updated mch_flag** (overlap > 0.3), all 5 EMXJ19 trials:
  - 8 Hz: **37 of 230 waves (17 %)**; large waves 15 of 90.
  - 15 Hz: 19 of 328 (6 %).
  - 40 Hz: 4 of 301 (1 %); large waves 0 of 30.
  - Per trial at 8 Hz: 002 4/46, 010 16/43, 013 8/42, 015 8/47, 022 1/52.
  - Median overlap is 0.00 in every band, below chance (8 Hz 5–18 %, 15 Hz 3–8 %, 40 Hz 1–1.5 %).
  - So most JEDI waves are not mirrored in mCherry; the flagged 8 Hz waves (mostly trial 010) are the ones to check for heartbeat bleed-through.

## 5. Screenshots to show (`results/screens/`)

1. `compare_059_SHARED_f1142.png`: the old viewer with the **SHARED** scale. On the true scale, 40 Hz is tiny next to the raw signal (Dieter's "40 Hz looks artificially large" point).
2. `waves_EMXJ21_0321-059.png` and `waves_EMXJ21_0321-090.png`: wave timelines. The big 8 Hz bilateral episodes sit on Dieter's windows (orange).
3. `waveview_059_8Hz_f1250.png`, `waveview_090_8Hz_f1000.png`: full activity vs waves only.
4. `waveview_066_8Hz_f1750.png`: bilateral back→front 8 Hz front, trial 66.
5. `waveview_066_40Hz_f300.png` and `waves_EMXJ21_0321-066.png`: the 40 Hz cluster around 1.5 s.
6. `results/mcherry/check_mcherry_EMXJ19_0321-022.png` (raw units, heartbeat peak) and `..._footprint.png` (mCherry NaN rectangle vs JEDI mask).

Live demo: `python wave_view.py --trial 66 --band 8` (use "Next wave >", switch to 40 Hz, use "Waves: LARGE").

## 6. Open questions for Dieter

1. **Pixel size:** 0.1 or 0.2 mm? All speeds scale with it (currently 0.2).
2. **Which image side is anterior?** The mask's midline is horizontal, so A–P runs left–right. Currently anterior = image-left, which labels the big 8 Hz waves as back→front.
3. **dF/F pipeline:** which F0 is used for `datBRLSreg` (trial mean, baseline period, percentile)? Is it in %? Values reach about ±9.
4. **mCherry:** is `imAdetrended` meant to be raw counts? Why is it NaN outside rows 14–49 / cols 0–40? Is F/F0 − 1 (F0 = trial mean) the right normalisation, or is there an mCherry dF/F?
5. **Masks:** is there a 0321 mask for EMXJ21? (The 0406 mask is used.) Can `EMXJ19_20220608_true_mask.png` be used for the EMXJ19 0321 session? (An auto mask is used now.)
6. **Are these the right wave parameters?** Should long 8 Hz episodes be split when their direction rotates? Is a minimum size of 2 squares right, or should the minimum be 4 squares? Is 6×6 px the right local scale?
7. **Outcome labels and behaviour metadata** for each trial (stimulus, response, running, etc.), to relate wave counts and directions to behaviour.
8. Is the 40 Hz at the image-left mask edge (trial 66, ~1.5 s) plausible as frontal gamma?

## 7. All downloaded trials

14 trials: EMXJ21_0321 (9: 059 065 066 068 071 073 090 097 099) and EMXJ19_0321 (5: 002 010 013 015 022), same settings as above. Counts below are **large waves only (≥ 4 squares)**. Made by `python summarize_all.py`.

- **40 Hz large waves in 14 of 14 trials** (9/9 EMXJ21, 5/5 EMXJ19). That is 94 waves, 4–15 per trial, 18 of them bilateral. Trial 066 has the most (15), so the gamma around 1.5 s there is the strongest case but not unique.
- 91 of 94 gamma waves touch the mask edge, but 57 % of all valid squares are on the edge ring, and gamma waves have 61 % of their cells there, about chance. The edge flag does not single them out as an edge artefact.
- **Embedded gamma:** 65 of 94 large 40 Hz waves share squares, at the same time, with a large 8 Hz wave, in all 14 trials (066: 13). Chance, from 40 Hz labels shifted in time 200×, is 48.6 (95th pct 58), so **p = 0.005, above chance**. This is a count only, not phase coupling.
- **8 Hz:** every trial has a large wave. The biggest wave per trial is **bilateral in 14 of 14** trials, median 63 % of cortex, and moves back→front (≈180°) in 10 of 14. Across all 231 large 8 Hz waves: back→front 72, front→back 47, other 112 (anterior = image-left, unconfirmed).
- The pooled 40 Hz directions cluster on the diagonals (45/135/225/315°). This may be a bias of the pixel grid at high speed (small phase steps) rather than biology; check before interpreting.

| band | animal | trials | % trials with ≥ 1 | large waves / trial: mean (min–max) |
|---|---|---|---|---|
| 8 Hz | EMXJ21 | 9 | 100 | 15.7 (12–19) |
| 8 Hz | EMXJ19 | 5 | 100 | 18.0 (15–21) |
| 15 Hz | EMXJ21 | 9 | 100 | 20.8 (16–29) |
| 15 Hz | EMXJ19 | 5 | 100 | 18.8 (11–22) |
| 40 Hz | EMXJ21 | 9 | 100 | 7.1 (4–15) |
| 40 Hz | EMXJ19 | 5 | 100 | 6.0 (4–10) |

Figure: `results/summary_all_trials.png` (large waves per trial for each band + pooled 8 Hz and 40 Hz direction roses). Tables: `results/summary_all_trials.csv`, `results/gamma_episodes_40Hz.csv` (every large 40 Hz wave: times, area, hemisphere, bilateral, edge, embedded), `results/biggest_8Hz_per_trial.csv`.
