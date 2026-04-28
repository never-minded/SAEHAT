"""CUDA S-transform preprocessing for CHB-MIT."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import torch


TARGET_FS = 256
WINDOW_SEC = 5
BATCH_SIZE = 50
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TARGET_PATIENTS = [2, 4, 5, 6, 7, 9, 13, 14, 18, 19, 21, 22]

TARGET_FREQS = np.concatenate([
    np.arange(1, 13, 1),
    np.arange(14, 32, 2),
    np.arange(32, 50, 2),
])

STANDARD_22_CHANNELS = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FZ-CZ", "CZ-PZ", "P7-T7",
    "T7-FT9", "FT9-FT10", "FT10-T8",
]


class CachedSTransformCUDA:
    def __init__(self, n: int, fs: int, target_freqs: np.ndarray):
        self.n = n
        self.target_freqs = torch.tensor(target_freqs, dtype=torch.float32).to(DEVICE)
        f_axis = torch.fft.fftfreq(n).to(DEVICE) * fs
        self.g_matrix = torch.zeros((len(target_freqs), n), device=DEVICE)
        for index in range(len(self.target_freqs)):
            freq = self.target_freqs[index]
            dist = torch.min(torch.abs(f_axis - freq), torch.abs(f_axis - freq + fs))
            self.g_matrix[index] = torch.exp(-2 * np.pi**2 * (dist / freq) ** 2)

    def transform_batch(self, x_tensor: torch.Tensor) -> torch.Tensor:
        spectrum = torch.fft.fft(x_tensor, dim=-1)
        result = torch.zeros((x_tensor.shape[0], x_tensor.shape[1], len(self.target_freqs), self.n), device=DEVICE)
        for index in range(len(self.target_freqs)):
            result[:, :, index, :] = torch.abs(torch.fft.ifft(spectrum * self.g_matrix[index], dim=-1))
        return result


def cuda_transform(all_slices: np.ndarray) -> np.ndarray:
    st = CachedSTransformCUDA(all_slices.shape[-1], TARGET_FS, TARGET_FREQS)
    outputs = []
    for start in range(0, len(all_slices), BATCH_SIZE):
        batch = torch.from_numpy(all_slices[start : start + BATCH_SIZE]).float().to(DEVICE)
        with torch.no_grad():
            result = st.transform_batch(batch)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            outputs.append(result.cpu().numpy())
    return np.concatenate(outputs, axis=0)


def load_and_fix_channels(edf_path: str, t_start: float | None = None, t_end: float | None = None):
    import warnings

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        raw = mne.io.read_raw_edf(edf_path, preload=False, verbose=False)

    found = []
    for standard_name in STANDARD_22_CHANNELS:
        matches = [channel for channel in raw.ch_names if standard_name.upper() in channel.upper().replace(" ", "")]
        if matches:
            found.append(matches[0])
        else:
            return None, None

    raw.pick(found)
    raw.rename_channels({old: new for old, new in zip(found, STANDARD_22_CHANNELS)})
    if t_start is not None:
        raw.crop(tmin=max(0, t_start), tmax=min(t_end, raw.times[-1]))
    raw.load_data(verbose=False)
    raw.resample(TARGET_FS, verbose=False)
    raw.filter(0.5, 48, fir_design="firwin", verbose=False)
    return raw.get_data(), raw.ch_names


def save_npy_final(tf_data, label: str, pid: int, original_fid: int, base_dir: str):
    patient_dir = os.path.join(base_dir, f"Patient_{pid:02d}")
    target_dir = os.path.join(patient_dir, f"rec_{original_fid:02d}") if label == "A" else os.path.join(patient_dir, "B")
    os.makedirs(target_dir, exist_ok=True)
    for index, feat in enumerate(tf_data):
        fname = f"{pid:02d}{label}{original_fid:02d}{index + 1:03d}.npy"
        np.save(os.path.join(target_dir, fname), feat.astype(np.float32))


def build_chbmit_st_dataset(base_path: str, output_root: str):
    base = Path(base_path)
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)

    sz_info_xlsx = base / "chb_summary" / "seizureinfo.xlsx"
    int_info_xlsx = base / "chb_summary" / "interval.xlsx"
    sz_edf_root = base / "seizure"
    int_edf_root = base / "interval"

    print(f"\n[STEP 0] Clearing old ST directories for target patients: {TARGET_PATIENTS}")
    for target_pid in TARGET_PATIENTS:
        patient_dir = output / f"Patient_{target_pid:02d}"
        if patient_dir.exists():
            shutil.rmtree(patient_dir)
            print(f"  -> Deleted: {patient_dir}")

    if sz_info_xlsx.exists():
        df_sz = pd.read_excel(sz_info_xlsx, header=None)
        print("\n[STEP 1] Processing preictal data...")
        for _, row in df_sz.iterrows():
            pid, fid, sz_start = int(row[0]), int(row[1]), float(row[2])
            if pid not in TARGET_PATIENTS:
                continue
            edf_path = sz_edf_root / f"chb{pid:02d}" / f"chb{pid:02d}_{fid:02d}.edf"
            if not edf_path.exists():
                continue
            data, _ = load_and_fix_channels(str(edf_path), sz_start - 20 * 60, sz_start)
            if data is None:
                continue
            win_pts = WINDOW_SEC * TARGET_FS
            slices = [data[:, i : i + win_pts] for i in range(0, data.shape[1] - win_pts + 1, win_pts)]
            if slices:
                tf_res = cuda_transform(np.array(slices[:300], dtype=np.float32))
                save_npy_final(tf_res, "A", pid, fid, str(output))
                print(f"  [DONE] A_{pid:02d}_{fid:02d}")

    if int_info_xlsx.exists():
        df_int = pd.read_excel(int_info_xlsx, header=None)
        print("\n[STEP 2] Processing interictal data...")
        for _, row in df_int.iterrows():
            pid, fid = int(row[0]), int(row[1])
            if pid not in TARGET_PATIENTS:
                continue
            edf_path = int_edf_root / f"chb{pid:02d}" / f"chb{pid:02d}_{fid:02d}.edf"
            if not edf_path.exists():
                continue
            data, _ = load_and_fix_channels(str(edf_path))
            if data is None:
                continue
            win_pts = WINDOW_SEC * TARGET_FS
            max_idx = data.shape[1] // win_pts
            if max_idx < 1:
                continue
            sample_indices = np.random.choice(max_idx, min(300, max_idx), replace=False)
            slices = [data[:, i * win_pts : (i + 1) * win_pts] for i in sample_indices]
            tf_res = cuda_transform(np.array(slices, dtype=np.float32))
            save_npy_final(tf_res, "B", pid, fid, str(output))
            print(f"  [DONE] B_{pid:02d}_{fid:02d}")


def main():
    parser = argparse.ArgumentParser(description="CUDA S-transform preprocessing for CHB-MIT")
    parser.add_argument("--base-path", type=str, default=str(Path.cwd()))
    parser.add_argument("--output-root", type=str, default=str(Path.cwd() / "CHB_MIT" / "ST"))
    args = parser.parse_args()
    build_chbmit_st_dataset(args.base_path, args.output_root)


if __name__ == "__main__":
    main()
