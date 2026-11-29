# Physical Interaction Reconstruction Prototype

This project tests whether non-invasive wearable signals can reconstruct useful
hand interaction state for robotics and physical-AI data collection.

## Initial experiment

Start with public datasets containing synchronized forearm EMG, hand kinematics,
and finger-force measurements:

- PhysioNet hand kinematics / high-density sEMG dataset
- NinaPro DB2
- emg2pose

Primary tasks:

1. EMG -> hand pose
2. EMG -> individual finger press force
3. EMG + pose -> force
4. Subject-independent evaluation

Later adapters will add EgoEMG, EgoPressure, ultrasound, and fingernail sensing.

## Project layout

```text
configs/       experiment configuration files
data/          downloaded datasets and normalized metadata (gitignored later)
notebooks/     exploratory analysis
src/           loaders, preprocessing, models, evaluation
scripts/       dataset preparation and training entry points
reports/       experiment results
```

## Important scope

This is a feasibility study, not evidence that wrist sensing can uniquely
recover a complete fingertip pressure map. Evaluation must report ambiguity,
cross-person error, and calibration dependence.

## First success criteria

- Reproducible dataset loading and synchronization checks.
- Leave-one-subject-out hand-pose baseline.
- Leave-one-subject-out force baseline.
- Error breakdown by finger, force level, and subject.
- Clear comparison of EMG-only versus EMG + kinematics.

## Running the smoke test

The baseline has no deep-learning dependency. It uses NumPy ridge regression
and synthetic synchronized windows to verify the data contract and evaluation
logic:

```bash
python3 scripts/run_baseline.py --synthetic
```

For real data, convert a dataset into one `.npz` file with arrays named
`emg`, `pose`, `force`, and `subject`, then run:

```bash
python3 scripts/run_baseline.py --npz data/normalized_dataset.npz
```

The official emg2pose mini archive is downloaded into `data/raw/`. Its upstream
reader should be used to preserve the benchmark's official splits; after
conversion, validate the internal contract with:

```bash
python3 scripts/convert_emg2pose.py data/normalized_dataset.npz
```

The downloaded mini archive can already run a real EMG-to-pose smoke test:

```bash
python3 scripts/run_emg2pose_baseline.py
```

The command also writes a JSON report with per-joint errors to
`reports/generated/emg2pose_mini_baseline.json`.

## Combining public datasets

The multimodal registry is in `configs/dataset_registry.yaml`. Generate its
current local status with:

```bash
python3 scripts/build_registry_report.py
```

Datasets are combined through the schema in `docs/unified_schema.md`; unrelated
recordings are not falsely joined frame-by-frame.
