from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Dataset:
    emg: np.ndarray       # [N, channels, time]
    pose: np.ndarray      # [N, pose_dims]
    force: np.ndarray     # [N, fingers]
    subject: np.ndarray   # [N]


def synthetic_dataset(seed: int = 7, subjects: int = 8, windows_per_subject: int = 100) -> Dataset:
    rng = np.random.default_rng(seed)
    n = subjects * windows_per_subject
    channels, time, pose_dims, fingers = 8, 100, 10, 5
    subject = np.repeat(np.arange(subjects), windows_per_subject)
    latent = rng.normal(size=(n, 6))
    emg = latent @ rng.normal(size=(6, channels * time))
    emg = emg.reshape(n, channels, time) + 0.15 * rng.normal(size=(n, channels, time))
    pose = latent @ rng.normal(size=(6, pose_dims)) + 0.05 * rng.normal(size=(n, pose_dims))
    force = np.maximum(0, latent @ rng.normal(size=(6, fingers)) + 0.1 * rng.normal(size=(n, fingers)))
    return Dataset(emg.astype(np.float32), pose.astype(np.float32), force.astype(np.float32), subject)


def load_npz(path: str | Path) -> Dataset:
    data = np.load(path, allow_pickle=False)
    required = {"emg", "pose", "force", "subject"}
    missing = required.difference(data.files)
    if missing:
        raise ValueError(f"Missing arrays in {path}: {sorted(missing)}")
    ds = Dataset(data["emg"], data["pose"], data["force"], data["subject"])
    if ds.emg.ndim != 3 or ds.pose.ndim != 2 or ds.force.ndim != 2:
        raise ValueError("Expected emg [N,C,T], pose [N,D], force [N,F]")
    if not (len(ds.emg) == len(ds.pose) == len(ds.force) == len(ds.subject)):
        raise ValueError("All arrays must have the same first dimension")
    return ds


def features(ds: Dataset, include_pose: bool) -> np.ndarray:
    # Mean absolute value and RMS preserve simple muscle-activation structure.
    x = np.concatenate([
        np.mean(np.abs(ds.emg), axis=2),
        np.sqrt(np.mean(ds.emg ** 2, axis=2)),
    ], axis=1)
    if include_pose:
        x = np.concatenate([x, ds.pose], axis=1)
    return np.concatenate([x, np.ones((len(x), 1))], axis=1)


def ridge_fit_predict(x_train, y_train, x_test, alpha=1e-2):
    reg = alpha * np.eye(x_train.shape[1], dtype=np.float64)
    reg[-1, -1] = 0  # do not regularize intercept
    weights = np.linalg.solve(x_train.T @ x_train + reg, x_train.T @ y_train)
    return x_test @ weights


def loso(ds: Dataset, include_pose: bool) -> dict[str, float]:
    x = features(ds, include_pose).astype(np.float64)
    y = ds.force.astype(np.float64)
    fold_errors = []
    for held_out in np.unique(ds.subject):
        train = ds.subject != held_out
        test = ~train
        pred = ridge_fit_predict(x[train], y[train], x[test])
        fold_errors.append(np.abs(pred - y[test]))
    errors = np.concatenate(fold_errors)
    return {
        "mae": float(errors.mean()),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "max_error": float(errors.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--synthetic", action="store_true")
    group.add_argument("--npz")
    args = parser.parse_args()
    ds = synthetic_dataset() if args.synthetic else load_npz(args.npz)
    print(f"Loaded {len(ds.emg)} windows, {len(np.unique(ds.subject))} subjects")
    for include_pose in (False, True):
        result = loso(ds, include_pose)
        name = "EMG + pose" if include_pose else "EMG only"
        print(f"{name}: MAE={result['mae']:.4f} RMSE={result['rmse']:.4f} max={result['max_error']:.4f}")


if __name__ == "__main__":
    main()
