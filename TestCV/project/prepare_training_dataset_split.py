from collections import defaultdict
from pathlib import Path
import json
import shutil


# Split each training clip into train and validation sets.
images_root = Path("data/frames/train")
labels_root = Path("data/pseudo_labels_all_images")
dataset_root = Path("dataset_balanced")

validation_fraction = 0.20
image_extensions = {".jpg", ".jpeg", ".png"}

if not images_root.exists():
    raise SystemExit(f"Training images folder not found: {images_root}")

if not labels_root.exists():
    raise SystemExit(f"Labels folder not found: {labels_root}")

# Group images by source clip using the filename prefix before the last underscore.
clips = defaultdict(list)

for image_path in images_root.rglob("*"):
    if (
        not image_path.is_file()
        or image_path.suffix.lower() not in image_extensions
        or image_path.stem.endswith("_rot90")
    ):
        continue

    relative_path = image_path.relative_to(images_root)
    name_parts = image_path.stem.rsplit("_", 1)

    if len(name_parts) == 2 and name_parts[1].isdigit():
        clip_name = f"{relative_path.parent}/{name_parts[0]}"
        frame_number = int(name_parts[1])
    else:
        clip_name = f"{relative_path.parent}/{image_path.stem}"
        frame_number = 0

    label_path = (labels_root / relative_path).with_suffix(".txt")

    if not label_path.exists():
        raise SystemExit(f"Missing label file: {label_path}")

    clips[clip_name].append((frame_number, image_path, label_path, relative_path))

if not clips:
    raise SystemExit(f"No training images found in: {images_root}")

counts = {"train": 0, "val": 0}

for clip_name, records in sorted(clips.items()):
    records.sort(key=lambda record: record[0])

    if len(records) < 2:
        raise SystemExit(
            f"Clip {clip_name} has fewer than two images; "
            "cannot create train and validation splits."
        )

    val_count = max(1, round(len(records) * validation_fraction))
    val_start = len(records) - val_count

    print(f"{clip_name}: {val_start} train, {val_count} val")

    for index, (_, image_path, label_path, relative_path) in enumerate(records):
        split = "val" if index >= val_start else "train"

        destination_image = dataset_root / "images" / split / relative_path
        destination_label = (
            dataset_root / "labels" / split / relative_path.with_suffix(".txt")
        )

        destination_image.parent.mkdir(parents=True, exist_ok=True)
        destination_label.parent.mkdir(parents=True, exist_ok=True)

        shutil.copy2(image_path, destination_image)
        shutil.copy2(label_path, destination_label)
        counts[split] += 1

data_yaml = dataset_root / "data.yaml"
data_yaml.write_text(
    f"path: {json.dumps(str(dataset_root.resolve()))}\n"
    "train: images/train\n"
    "val: images/val\n"
    "names:\n"
    "  0: vehicle\n",
    encoding="utf-8",
)

print(f"\nTrain images: {counts['train']}")
print(f"Validation images: {counts['val']}")
print(f"Dataset config: {data_yaml}")