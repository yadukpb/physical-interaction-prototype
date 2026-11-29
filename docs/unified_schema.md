# Unified multimodal schema

The public datasets are complementary, not frame-aligned. We therefore combine
them through a common sample schema and shared target definitions. A sample may
contain only a subset of modalities.

```text
Sample
  sample_id: string
  dataset: string
  subject_id: string
  session_id: string
  timestamp_s: float | null
  modalities:
    emg: [channels, time] | null
    imu: [channels, time] | null
    ultrasound: [frames, height, width] | null
    rgb: [frames, height, width, 3] | null
    depth: [frames, height, width] | null
    hand_pose: [joints, 3] or [angles] | null
    pressure_map: [height, width] | null
  targets:
    joint_angles_rad: [...] | null
    contact_probability: [...] | null
    normal_force_n: [...] | null
    shear_force_n: [...] | null
  masks:
    one boolean per modality and target
```

## Combination strategy

We will use three evaluations:

1. **Within-dataset:** the strongest available paired baseline.
2. **Cross-dataset transfer:** train on one dataset and test on another where
   the target and sensor modality overlap.
3. **Late fusion:** combine modality-specific encoders with missing-modality
   masks. This is the correct way to use non-synchronized datasets without
   inventing correspondences.

Raw samples from unrelated participants or sessions must not be joined by row
number or timestamp.
