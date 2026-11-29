#!/usr/bin/env python3
import json
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def main():
    registry = yaml.safe_load((ROOT / "configs/dataset_registry.yaml").read_text())
    report = []
    for name, spec in registry["datasets"].items():
        path = ROOT / spec["local_root"]
        files = list(path.rglob("*")) if path.exists() else []
        report.append({
            "dataset": name,
            "status": spec["status"],
            "path": str(path),
            "exists": path.exists(),
            "file_count": sum(f.is_file() for f in files),
            "modalities": spec["modalities"],
            "labels": spec["labels"],
            "paired": spec["paired"],
        })
    out = ROOT / "reports/generated/dataset_registry_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(out)
    for row in report:
        print(f"{row['dataset']}: exists={row['exists']} files={row['file_count']} modalities={','.join(row['modalities'])}")


if __name__ == "__main__":
    main()
