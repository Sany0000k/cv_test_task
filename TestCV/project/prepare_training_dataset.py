from pathlib import Path
import shutil


# Copy original images and verified labels into train and validation folders.
images_root = Path("data/frames/train")
labels_root = Path("data/pseudo_labels_all_images")
dataset_root = Path("dataset")

image_extensions = {".jpg", ".jpeg", ".png"}
validation_prefix = "4frame_"

images = sorted(
    path
    for path in images_root.rglob("*")
    if path.is_file()
    and path.suffix.lower() in image_extensions
    and not path.stem.endswith("_rot90")
)

if not images:
    raise SystemExit(f"No images found in: {images_root}")

missing_labels = []

for image_path in images:
    relative_path = image_path.relative_to(images_root)
    label_path = (labels_root / relative_path).with_suffix(".txt")
    if not label_path.exists():
        missing_labels.append(relative_path.as_posix())

if missing_labels:
    print("Missing label files:")
    for name in missing_labels[:20]:
        print(f"  {name}")
    raise SystemExit(f"{len(missing_labels)} images have no labels.")

counts = {"train": 0, "val": 0}

for image_path in images:
    relative_path = image_path.relative_to(images_root)
    label_path = (labels_root / relative_path).with_suffix(".txt")

    split = "val" if image_path.name.startswith(validation_prefix) else "train"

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
    "path: .\n"
    "train: images/train\n"
    "val: images/val\n"
    "names:\n"
    "  0: vehicle\n",
    encoding="utf-8",
)

print(f"Train images: {counts['train']}")
print(f"Validation images: {counts['val']}")
print(f"Dataset config: {data_yaml}")