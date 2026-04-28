"""Post-processing helpers for alarm smoothing."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def rolling_alarm(probs: np.ndarray, threshold: float, smooth_window: int, hold_slices: int):
    smoothed = pd.Series(probs).rolling(window=smooth_window, min_periods=1).mean().to_numpy()
    alarms = np.zeros_like(smoothed, dtype=int)
    count = 0
    for index, score in enumerate(smoothed):
        count = count + 1 if score >= threshold else 0
        if count >= hold_slices:
            alarms[index] = 1
    return smoothed, alarms


def lif_filter(
    probs: np.ndarray,
    th_high: float = 0.75,
    th_low: float = 0.60,
    leak: float = 0.96,
    charge_gain: float = 1.0,
    discharge_gain: float = 2.5,
    fire_level: float = 4.0,
    reset_level: float = 0.8,
):
    """LIF-style alarm state."""
    membrane = np.zeros_like(probs, dtype=float)
    alarms = np.zeros_like(probs, dtype=int)

    state = 0.0
    firing = False

    for index, prob in enumerate(probs):
        state *= leak
        if prob >= th_high:
            state += charge_gain * (prob - th_high)
        elif prob <= th_low:
            state -= discharge_gain * (th_low - prob)

        if state < 0:
            state = 0.0

        if not firing and state >= fire_level:
            firing = True
        elif firing and state < reset_level:
            firing = False

        membrane[index] = state
        alarms[index] = 1 if firing else 0

    return membrane, alarms


def first_alarm_time_before_onset(time_before_onset_s: np.ndarray, alarms: np.ndarray):
    index = np.where(alarms == 1)[0]
    if len(index) == 0:
        return None
    return float(time_before_onset_s[index[0]])


def main():
    parser = argparse.ArgumentParser(description="LIF post-processing demo")
    parser.add_argument("--csv", type=str, default="evaluate/alarm_output/chb10/detail_chb10_20.csv")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--smooth_window", type=int, default=3)
    parser.add_argument("--hold_slices", type=int, default=9)
    parser.add_argument("--lif_th_high", type=float, default=0.55)
    parser.add_argument("--lif_th_low", type=float, default=0.45)
    parser.add_argument("--lif_leak", type=float, default=0.96)
    parser.add_argument("--lif_charge_gain", type=float, default=1.0)
    parser.add_argument("--lif_discharge_gain", type=float, default=2.5)
    parser.add_argument("--lif_fire_level", type=float, default=4.0)
    parser.add_argument("--lif_reset_level", type=float, default=2.0)
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    required = ["time_before_onset_m", "time_before_onset_s", "raw_prob"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    t_min = df["time_before_onset_m"].to_numpy(dtype=float)
    t_s = df["time_before_onset_s"].to_numpy(dtype=float)
    raw = df["raw_prob"].to_numpy(dtype=float)

    smooth, alarm_roll = rolling_alarm(raw, threshold=args.threshold, smooth_window=args.smooth_window, hold_slices=args.hold_slices)
    membrane, alarm_lif = lif_filter(
        raw,
        th_high=args.lif_th_high,
        th_low=args.lif_th_low,
        leak=args.lif_leak,
        charge_gain=args.lif_charge_gain,
        discharge_gain=args.lif_discharge_gain,
        fire_level=args.lif_fire_level,
        reset_level=args.lif_reset_level,
    )

    membrane_norm = membrane / max(args.lif_fire_level, 1e-6)
    roll_time = first_alarm_time_before_onset(t_s, alarm_roll)
    lif_time = first_alarm_time_before_onset(t_s, alarm_lif)

    out_dir = csv_path.parent
    out_png = out_dir / "detail_chb10_20_lif_compare.png"
    out_csv = out_dir / "detail_chb10_20_lif_compare.csv"

    out_df = df.copy()
    out_df["rolling_smoothed"] = smooth
    out_df["rolling_alarm"] = alarm_roll
    out_df["lif_state"] = membrane
    out_df["lif_state_norm"] = membrane_norm
    out_df["lif_alarm"] = alarm_lif
    out_df.to_csv(out_csv, index=False)

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), dpi=220, sharex=True)

    ax = axes[0]
    ax.plot(t_min, raw, color="#9E9E9E", lw=1.2, alpha=0.65, label="Raw prob")
    ax.plot(t_min, smooth, color="#1E88E5", lw=2.0, label="Rolling smooth")
    ax.fill_between(t_min, 0, 1.05, where=alarm_roll == 1, color="#BBDEFB", alpha=0.35, label="Rolling alarm")
    ax.axhline(args.threshold, color="#1565C0", ls="--", lw=1.2, alpha=0.7, label="Threshold")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Rolling post-process")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")

    ax2 = axes[1]
    ax2.plot(t_min, membrane, color="#AD1457", lw=1.8, label="LIF state")
    ax2.axhline(args.lif_fire_level, color="#AD1457", ls="--", lw=1.1, alpha=0.8, label="Fire level")
    ax2.axhline(args.lif_reset_level, color="#6A1B9A", ls=":", lw=1.1, alpha=0.8, label="Reset level")
    ax2.fill_between(t_min, 0, membrane.max() * 1.05 if membrane.max() > 0 else 1, where=alarm_lif == 1, color="#F8BBD0", alpha=0.25)
    ax2.set_ylabel("Membrane state")
    ax2.set_xlabel("Minutes before seizure onset")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper left")
    ax2.set_xlim(t_min.max(), t_min.min())

    roll_text = "None" if roll_time is None else f"{roll_time:.0f}s ({roll_time / 60:.1f}min)"
    lif_text = "None" if lif_time is None else f"{lif_time:.0f}s ({lif_time / 60:.1f}min)"
    fig.suptitle(f"First alarm before onset | rolling: {roll_text} | lif: {lif_text}", fontsize=11)

    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")

    print("=== LIF post-process demo ===")
    print(f"Input: {csv_path}")
    print(f"Saved plot: {out_png}")
    print(f"Saved csv : {out_csv}")
    print(f"Rolling first alarm before onset: {roll_text}")
    print(f"LIF first alarm before onset    : {lif_text}")


if __name__ == "__main__":
    main()
