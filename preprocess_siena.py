"""CUDA S-transform preprocessing for Siena."""

from __future__ import annotations

import os
import time
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import torch


TARGET_FS = 256
WINDOW_SEC = 5
BATCH_SIZE = 50
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TARGET_FREQS = np.concatenate([
    np.arange(1, 13, 1),
    np.arange(14, 32, 2),
    np.arange(32, 50, 2),
])


class CachedSTransformCUDA:
    def __init__(self, n, fs, target_freqs):
        self.n = n
        self.fs = fs
        self.target_freqs = torch.tensor(target_freqs, dtype=torch.float32).to(DEVICE)

        f_axis = torch.fft.fftfreq(n).to(DEVICE) * fs
        self.g_matrix = torch.zeros((len(target_freqs), n), device=DEVICE)

        for index in range(len(self.target_freqs)):
            freq = self.target_freqs[index]
            dist = f_axis - freq
            dist = torch.where(dist > fs / 2, dist - fs, dist)
            dist = torch.where(dist < -fs / 2, dist + fs, dist)
            w = dist / freq
            self.g_matrix[index] = torch.exp(-2 * np.pi**2 * w**2)

    def transform_batch(self, x_tensor):
        batch_size, num_channels, num_points = x_tensor.shape
        spectrum = torch.fft.fft(x_tensor, dim=-1)
        result = torch.zeros((batch_size, num_channels, len(self.target_freqs), num_points), device=DEVICE)
        for index in range(len(self.target_freqs)):
            result[:, :, index, :] = torch.abs(torch.fft.ifft(spectrum * self.g_matrix[index], dim=-1))
        return result


def time_to_sec(time_value):
    if pd.isna(time_value):
        return None
    try:
        parts = list(map(int, str(time_value).strip().replace(".", ":").split(":")))
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    except Exception:
        return None


def calc_offset(reg_start_str, event_time_str):
    start = time_to_sec(reg_start_str)
    event = time_to_sec(event_time_str)
    if start is None or event is None:
        return None
    return (event - start) % 86400


def cuda_transform(all_slices):
    n_points = all_slices.shape[-1]
    st = CachedSTransformCUDA(n_points, TARGET_FS, TARGET_FREQS)
    total = len(all_slices)
    features = []
    t0 = time.perf_counter()

    for start in range(0, total, BATCH_SIZE):
        batch = torch.from_numpy(all_slices[start : start + BATCH_SIZE]).float().to(DEVICE)
        with torch.no_grad():
            result = st.transform_batch(batch)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            features.append(result.cpu().numpy())
        print(f"   [CUDA] {min(start + BATCH_SIZE, total)}/{total}")

    print(f"   [TIME] {time.perf_counter() - t0:.2f}s")
    return np.concatenate(features, axis=0)


_edf_cache: dict = {}


def open_edf(edf_path):
    if edf_path not in _edf_cache:
        print(f"  [IO] Opening {os.path.basename(edf_path)} ...")
        import warnings

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=RuntimeWarning,
                message=".*highpass.*|.*lowpass.*|.*Channels contain.*",
            )
            raw = mne.io.read_raw_edf(edf_path, preload=False, verbose=False)
        _edf_cache[edf_path] = raw
    return _edf_cache[edf_path]


def load_window(edf_path, t_start_sec, t_end_sec):
    raw = open_edf(edf_path)
    t_end_sec = min(t_end_sec, raw.times[-1])
    raw_crop = raw.copy().crop(tmin=t_start_sec, tmax=t_end_sec)
    raw_crop.load_data(verbose=False)
    raw_crop.resample(TARGET_FS, verbose=False)
    raw_crop.filter(0.5, 48, fir_design="firwin", verbose=False)
    return raw_crop.get_data()


def extract_slices(data, local_end_sec, dist_base):
    n_points = int(WINDOW_SEC * TARGET_FS)
    slices, dists = [], []
    current_local = 0.0
    while current_local + WINDOW_SEC <= local_end_sec:
        start = int(current_local * TARGET_FS)
        end = start + n_points
        if end > data.shape[1]:
            break
        slices.append(data[:, start:end])
        dists.append(int(round(dist_base - current_local)))
        current_local += WINDOW_SEC
    return slices, dists


def save_segments(tf_array, dists, label_char, patient_num, seizure_num, save_dir):
    saved = 0
    for index in range(len(dists)):
        dist_sec = max(0, dists[index])
        fname = f"{patient_num:02d}{seizure_num:02d}{label_char}{dist_sec:05d}.npy"
        np.save(os.path.join(save_dir, fname), tf_array[index].astype(np.float32))
        saved += 1
    return saved


def run_pipeline(pid, preictal_row, inter_rows, seizure_num):
    dataset_path = "."
    patient_num = int(pid.replace("PN", ""))
    save_dir = os.path.join(dataset_path, "ST_change", pid)
    os.makedirs(save_dir, exist_ok=True)

    sentinel = os.path.join(save_dir, f".done_{patient_num:02d}{seizure_num:02d}")
    if os.path.exists(sentinel):
        print(f"[SKIP] {pid} Sz#{seizure_num:02d} already processed.")
        return

    print(f"\n[START] {pid}  Seizure #{seizure_num:02d}  ({len(inter_rows)} interictal segment(s))")

    pre_edf_path = os.path.join(dataset_path, pid, preictal_row["file_name"])
    offset_to_sz = calc_offset(preictal_row["reg_start_time"], preictal_row["seizure_start_time"])
    if offset_to_sz is None:
        print(f"[WARN] Bad preictal timestamp in {preictal_row['file_name']}, skip.")
        return

    pre_start = offset_to_sz - 20 * 60
    pre_end = offset_to_sz
    if pre_start < 0:
        print(f"[WARN] {preictal_row['file_name']}: preictal window starts before recording, skip.")
        return

    data_pre = load_window(pre_edf_path, pre_start, pre_end)
    window_dur = data_pre.shape[1] / TARGET_FS
    dist_base_pre = offset_to_sz - pre_start
    pre_slices, pre_dists = extract_slices(data_pre, window_dur, dist_base_pre)
    del data_pre

    if len(pre_slices) == 0:
        print(f"[WARN] {pid} Sz#{seizure_num}: 0 preictal slices, skip.")
        return

    inter_slices_all, inter_dists_all = [], []
    for _, irow in inter_rows.iterrows():
        inter_reg = irow["reg_start_time"]
        i_start = calc_offset(inter_reg, irow["inter_start_time"])
        i_end = calc_offset(inter_reg, irow["inter_end_time"])
        i_offset_sz = calc_offset(inter_reg, irow["seizure_start_time"])

        if any(value is None for value in [i_start, i_end, i_offset_sz]):
            print(f"[WARN] Bad interictal timestamp in row: {irow.to_dict()}, skip row.")
            continue
        if i_end <= i_start:
            print(f"[WARN] inter_end <= inter_start for {pid} Sz#{seizure_num} row, skip row.")
            continue

        inter_edf_path = os.path.join(dataset_path, pid, irow["file_name"])
        raw_inter = open_edf(inter_edf_path)
        edf_total_secs = raw_inter.times[-1]

        if i_start >= edf_total_secs:
            print(f"[WARN] inter_start ({i_start:.0f}s) > EDF length ({edf_total_secs:.0f}s), skip row.")
            continue
        i_end = min(i_end, edf_total_secs)

        data_inter = load_window(inter_edf_path, i_start, i_end)
        window_dur_i = data_inter.shape[1] / TARGET_FS
        dist_base_i = i_offset_sz - i_start
        slices, dists = extract_slices(data_inter, window_dur_i, dist_base_i)
        del data_inter
        inter_slices_all.extend(slices)
        inter_dists_all.extend(dists)
        print(f"  [INTER] {irow['file_name']} {irow['inter_start_time']}-{irow['inter_end_time']} -> {len(slices)} slices")

    if len(inter_slices_all) == 0:
        print(f"[WARN] {pid} Sz#{seizure_num}: 0 interictal slices, skip.")
        return

    num_samples = min(len(pre_slices), len(inter_slices_all), 300)
    pre_slices = pre_slices[:num_samples]
    pre_dists = pre_dists[:num_samples]
    inter_slices_all = inter_slices_all[:num_samples]
    inter_dists_all = inter_dists_all[:num_samples]

    print(f"  [INFO] Final slices: Preictal={num_samples}, Interictal={num_samples}")
    pre_arr = np.array(pre_slices, dtype=np.float32)
    inter_arr = np.array(inter_slices_all, dtype=np.float32)
    print(f"  [AMP]  Pre max={np.abs(pre_arr).max():.2e}, Inter max={np.abs(inter_arr).max():.2e}")

    all_arr = np.concatenate([pre_arr, inter_arr], axis=0)
    print(f"  [CUDA] Transforming {len(all_arr)} segments ...")
    tf_all = cuda_transform(all_arr)

    tf_pre = tf_all[:num_samples]
    tf_inter = tf_all[num_samples:]

    n_a = save_segments(tf_pre, pre_dists, "A", patient_num, seizure_num, save_dir)
    n_b = save_segments(tf_inter, inter_dists_all, "B", patient_num, seizure_num, save_dir)

    open(sentinel, "w").close()
    print(f"[DONE] {pid} Sz#{seizure_num:02d}: {n_a} Preictal(A) + {n_b} Interictal(B) -> ST/{pid}/")


def build_siena_st_dataset(dataset_path: str = "."):
    dataset_root = Path(dataset_path)

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("[WARN] No CUDA detected, using CPU (much slower).")

    pre_df = pd.read_csv(dataset_root / "seizures_metadata_summary.csv")
    inter_df = pd.read_csv(dataset_root / "interictal_info.csv")

    pre_df = pre_df[pre_df["file_exists"] == True].copy().reset_index(drop=True)
    pre_df["seizure_num"] = pre_df.groupby("patient_id").cumcount() + 1

    inter_grouped = inter_df.groupby(["patient_id", "paired_seizure_num"])
    target_pids = ["PN06", "PN09", "PN13", "PN16", "PN17"]

    for (pid, seizure_num), group_rows in inter_grouped:
        if pid not in target_pids:
            continue

        seizure_num = int(seizure_num)
        matched = pre_df[(pre_df["patient_id"] == pid) & (pre_df["seizure_num"] == seizure_num)]
        if matched.empty:
            print(f"[WARN] No preictal entry for {pid} Sz#{seizure_num} in seizures_metadata_summary.csv, skip.")
            continue

        run_pipeline(pid, matched.iloc[0], group_rows, seizure_num)

    _edf_cache.clear()
    print("\n[END] All patients processed.")


if __name__ == "__main__":
    build_siena_st_dataset()
