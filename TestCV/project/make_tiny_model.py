from pathlib import Path
import gc

import yaml
import ultralytics
from ultralytics import YOLO


# Find the built-in YOLO11 architecture installed with Ultralytics.
source_yaml = (
    Path(ultralytics.__file__).parent
    / "cfg"
    / "models"
    / "11"
    / "yolo11.yaml"
)

if not source_yaml.exists():
    raise SystemExit(f"Could not find model config: {source_yaml}")

output_dir = Path("models")
output_dir.mkdir(parents=True, exist_ok=True)
output_yaml = output_dir / "yolo11_vehicle_tiny.yaml"

# Try progressively narrower models until the parameter limit is met.
width_candidates = [0.10, 0.08, 0.06]
parameter_limit = 500_000

for width in width_candidates:
    config = yaml.safe_load(source_yaml.read_text(encoding="utf-8"))

    # The task has one class: vehicle.
    config["nc"] = 1

    # Use a shallow, narrow version of the YOLO11 architecture.
    config["scale"] = "tiny"
    config["scales"] = {
        "tiny": [0.25, width, 512]
    }

    output_yaml.write_text(
        yaml.safe_dump(config, sort_keys=False),
        encoding="utf-8",
    )

    model = YOLO(str(output_yaml), task="detect")
    parameter_count = sum(
        parameter.numel()
        for parameter in model.model.parameters()
    )

    print(f"Width {width:.2f}: {parameter_count:,} parameters")

    if parameter_count < parameter_limit:
        print(f"\nSelected model config: {output_yaml}")
        print(f"Parameter count: {parameter_count:,}")
        break

    del model
    gc.collect()
else:
    raise SystemExit(
        "None of the tried widths met the parameter limit. "
        "Try adding a smaller width candidate."
    )