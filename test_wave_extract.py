"""
test_wave_extract.py
Synthetic check of wave_extract.py (same demo as wave_compare.py --demo):
  8 Hz planar waves in OPPOSITE directions in the two image halves (2-6 s):
      left half -> 180 deg (moving left), right half -> 0 deg (moving right)
  plus a 40 Hz planar wave moving down (90 deg), 6-8 s.
Expected: two 8 Hz waves (~180 deg in image-left, ~0 deg in image-right),
one 40 Hz wave (~90 deg), and ~no waves in the pixel-shuffled data.

Run: python test_wave_extract.py
"""
import os
import warnings

import numpy as np

import wave_extract as wx
from detection import shuffle_pixels
from wave_sim import make_block, make_mask


def make_demo():
    mask = make_mask()
    left, _ = make_block("planar", freq_hz=8, speed_mm_s=20, direction_deg=180,
                         snr=2, seed=1, mask=mask, burst_start_s=2, burst_dur_s=4)
    right, _ = make_block("planar", freq_hz=8, speed_mm_s=20, direction_deg=0,
                          snr=2, seed=2, mask=mask, burst_start_s=2, burst_dur_s=4)
    gam, _ = make_block("planar", freq_hz=40, speed_mm_s=80, direction_deg=90,
                        snr=0.7, seed=3, mask=mask, burst_start_s=6, burst_dur_s=2)
    d = np.where((np.arange(50) < 25)[None, :, None], left, right) + gam
    return d, mask


def show(rows, min_area=0):
    cols = ["band_hz", "wave_id", "t_start_s", "t_end_s", "area_pct", "hemisphere",
            "bilateral", "direction_deg", "direction_spread_deg", "speed_mm_s", "mean_agreement"]
    print("  " + " ".join(f"{c[:11]:>11}" for c in cols))
    for r in rows:
        if r["area_pct"] >= min_area:
            print("  " + " ".join(f"{r[c]:>11.2f}" if isinstance(r[c], float) else f"{str(r[c]):>11}"
                                  for c in cols))


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    data, mask = make_demo()
    print("REAL synthetic data")
    res = wx.extract(data, mask, trial="SYNTH")
    show(res["rows"])
    wx.summarize(res["rows"])

    print("\nSHUFFLED synthetic data (expect ~no waves)")
    res_s = wx.extract(shuffle_pixels(data, mask, seed=5), mask, trial="SYNTH_SHUF")
    show(res_s["rows"])
    wx.summarize(res_s["rows"])

    # checks
    r8 = [r for r in res["rows"] if r["band_hz"] == 8 and 2 <= r["t_start_s"] <= 6]
    r40 = [r for r in res["rows"] if r["band_hz"] == 40 and r["t_end_s"] >= 6 and r["t_start_s"] <= 8]
    big8 = sorted(r8, key=lambda r: -r["area_pct"])[:2]

    def angdiff(a, b):
        return abs((a - b + 180) % 360 - 180)
    ok_left = any(r["hemisphere"] == "image-left" and angdiff(r["direction_deg"], 180) < 30 for r in big8)
    ok_right = any(r["hemisphere"] == "image-right" and angdiff(r["direction_deg"], 0) < 30 for r in big8)
    big40 = max(r40, key=lambda r: r["area_pct"]) if r40 else None
    ok40 = big40 is not None and angdiff(big40["direction_deg"], 90) < 30
    print("\nCHECKS")
    print(f"  8 Hz, image-left ~180 deg : {'PASS' if ok_left else 'FAIL'}")
    print(f"  8 Hz, image-right ~0 deg  : {'PASS' if ok_right else 'FAIL'}")
    print(f"  40 Hz ~90 deg in 6-8 s    : {'PASS' if ok40 else 'FAIL'}"
          + (f" ({big40['direction_deg']:.0f} deg, {big40['area_pct']:.0f}% area)" if big40 else ""))
    print(f"  shuffled: {len(res_s['rows'])} waves (real: {len(res['rows'])})")

    if "--save" in os.sys.argv:
        os.makedirs(wx.OUT_DIR, exist_ok=True)
        wx.summary_png(res, os.path.join(wx.OUT_DIR, "waves_SYNTH.png"),
                       "SYNTHETIC: 8 Hz mirror waves (2-6 s) + 40 Hz down (6-8 s)")
        wx.save_mat(res, os.path.join(wx.OUT_DIR, "waves_SYNTH.mat"), None, mask)


if __name__ == "__main__":
    main()
