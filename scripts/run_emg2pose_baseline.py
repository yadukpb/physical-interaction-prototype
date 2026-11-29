#!/usr/bin/env python3
"""Run a lightweight real-data EMG -> hand-pose baseline on emg2pose HDF5."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np


def read_windows(paths, window=2000, stride=1000):
    xs, ys, groups = [], [], []
    for path in sorted(paths):
        with h5py.File(path, "r") as f:
            data = f["emg2pose/timeseries"]
            emg = np.asarray(data["emg"], dtype=np.float32)
            pose = np.asarray(data["joint_angles"], dtype=np.float32)
        for start in range(0, len(emg) - window + 1, stride):
            segment = emg[start : start + window]
            # Lightweight temporal features; no deep-learning dependency.
            x = np.concatenate([np.mean(np.abs(segment), 0), np.std(segment, 0)])
            y = np.mean(pose[start : start + window], 0)
            xs.append(x)
            ys.append(y)
            groups.append(path.name)
    return np.asarray(xs), np.asarray(ys), np.asarray(groups)


def ridge_predict(x_train, y_train, x_test, alpha=1e-2):
    x_train = np.concatenate([x_train, np.ones((len(x_train), 1))], 1)
    x_test = np.concatenate([x_test, np.ones((len(x_test), 1))], 1)
    reg = alpha * np.eye(x_train.shape[1])
    reg[-1, -1] = 0
    weights = np.linalg.solve(x_train.T @ x_train + reg, x_train.T @ y_train)
    return x_test @ weights


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/raw/emg2pose_dataset_mini")
    parser.add_argument("--window", type=int, default=2000)
    parser.add_argument("--stride", type=int, default=1000)
    args = parser.parse_args()

    paths = sorted(Path(args.root).glob("*.hdf5"))
    if len(paths) < 2:
        raise SystemExit(f"Expected at least two HDF5 recordings under {args.root}")
    cut = max(1, int(len(paths) * 0.8))
    train_paths, test_paths = paths[:cut], paths[cut:]
    x_train, y_train, _ = read_windows(train_paths, args.window, args.stride)
    x_test, y_test, _ = read_windows(test_paths, args.window, args.stride)
    pred = ridge_predict(x_train, y_train, x_test)
    abs_error_deg = np.abs(pred - y_test) * 180 / np.pi
    sq_error_deg = ((pred - y_test) * 180 / np.pi) ** 2
    mae_deg = np.mean(abs_error_deg)
    rmse_deg = np.sqrt(np.mean(sq_error_deg))
    per_joint_mae = np.mean(abs_error_deg, axis=0)
    print(f"train recordings={len(train_paths)} test recordings={len(test_paths)}")
    print(f"train windows={len(x_train)} test windows={len(x_test)}")
    print(f"EMG -> pose: MAE={mae_deg:.3f} deg RMSE={rmse_deg:.3f} deg")
    print("per-joint MAE (degrees): " + ", ".join(f"{v:.2f}" for v in per_joint_mae))
    print("Note: the mini archive contains one user; this is a recording-held-out smoke test, not cross-user validation.")
    report_dir = Path("reports/generated")
    report_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "dataset": "emg2pose_dataset_mini",
        "split": "recording-held-out",
        "train_recordings": len(train_paths),
        "test_recordings": len(test_paths),
        "train_windows": len(x_train),
        "test_windows": len(x_test),
        "mae_degrees": float(mae_deg),
        "rmse_degrees": float(rmse_deg),
        "per_joint_mae_degrees": [float(v) for v in per_joint_mae],
        "window_samples": args.window,
        "stride_samples": args.stride,
        "warning": "Mini release contains one participant; not cross-person validation.",
    }
    (report_dir / "emg2pose_mini_baseline.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved report: {report_dir / 'emg2pose_mini_baseline.json'}")


if __name__ == "__main__":
    main()
