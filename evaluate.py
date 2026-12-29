"""One-command end-to-end demo: input native-format pile files -> output predicted Tier (I-IV)."""

from __future__ import annotations

import csv
from pathlib import Path
from collections import Counter

from phywave_pit.pipeline import assess_pile

GRADE_TO_TIER = {"Intact": "I", "Minor": "II", "Moderate": "III", "Severe": "IV"}


def main() -> None:
    root = Path(__file__).resolve().parent
    data_dir = root / "data"
    manifest_path = data_dir / "manifest.csv"
    rows = list(csv.DictReader(open(manifest_path, encoding="utf-8")))

    print(f"PhyWave-PIT Core Algorithm Verification — {len(rows)} de-identified multi-format piles\n")
    print(f"{'File Name':14s} {'Eco':4s} {'L(m)':>6s} {'Blows':>5s} {'z(m)':>6s} {'A':>6s} {'Beta':>6s} {'Predicted Tier':>26s} {'Ref':>4s} {'OK':>3s}")
    print("-" * 92)

    correct = 0
    pred_cnt = Counter()
    ref_cnt = Counter()
    for r in rows:
        res = assess_pile(data_dir / r["filename"])
        ref_t = GRADE_TO_TIER[r["system_grade"]]
        ok = res.tier_code == ref_t
        correct += int(ok)
        pred_cnt[res.tier_code] += 1
        ref_cnt[ref_t] += 1
        print(
            f"{res.filename:14s} {res.vendor_code:4s} {res.design_length_m:6.2f} "
            f"{res.total_blows:5d} {res.peak_depth_m:6.2f} {res.peak_amp_1x:6.3f} "
            f"{res.impedance_ratio_beta:6.3f} {res.tier_label:>26s} {ref_t:>4s} {'YES' if ok else 'NO':>3s}"
        )

    print("-" * 92)
    print(f"Summary: {correct}/{len(rows)} ({100.0 * correct / max(1, len(rows)):.1f}%) exact tier agreement")
    print(f"Predicted tiers: {dict(sorted(pred_cnt.items()))} | Reference tiers: {dict(sorted(ref_cnt.items()))}")


if __name__ == "__main__":
    main()
