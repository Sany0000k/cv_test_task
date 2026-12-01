from pathlib import Path
import json
import shutil

import cv2


# Read the verified dataset and write an augmented copy.
source_root = Path("dataset_balanced")
output_root = Path("dataset_augmented")

image_extensions = {".jpg", ".jpeg", ".png"}

source_train_images = source_root / "images" / "train"
source_train_labels = source_root / "labels" / "train"
source_val_images = source_root / "images" / "val"
source_val_labels = source_root / "labels" / "val"


def transform_labels(label_text, transform):
    """Transform normalized YOLO boxes to match an image transform."""
    transformed_lines = []

    for line in label_text.splitlines():
        values = line.strip().split()
        if not values:
            continue

        if len(values) != 5:
            raise ValueError(f"Expected 5 values in YOLO label line: {line}")

        class_id = values[0]
        x_center, y_center, box_width, box_height = map(float, values[1:])

        if transform == "hflip":
            x_center = 1.0 - x_center
        elif transform == "vflip":
            y_center = 1.0 - y_center
        elif transform == "rot90":
            x_center, y_center = 1.0 - y_center, x_center
            box_width, box_height = box_height, box_width

        transformed_lines.append(
            f"{class_id} {x_center:.6f} {y_center:.6f} "
            f"{box_width:.6f} {box_height:.6f}"
        )

    return "\n".join(transformed_lines) + ("\n" if transformed_lines else "")


def copy_split(image_source, label_source, split_name):
    """Copy one dataset split without changing its files."""
    if not image_source.exists():
        raise SystemExit(f"Image folder not found: {image_source}")
    if not label_source.exists():
        raise SystemExit(f"Label folder not found: {label_source}")

    image_count = 0

    for image_path in sorted(image_source.rglob("*")):
        if not image_path.is_file() or image_path.suffix.lower() not in image_extensions:
            continue

        relative_path = image_path.relative_to(image_source)
        label_path = (label_source / relative_path).with_suffix(".txt")

        if not label_path.exists():
            raise SystemExit(f"Missing label file: {label_path}")

        output_image = output_root / "images" / split_name / relative_path
        output_label = (
            output_root / "labels" / split_name / relative_path.with_suffix(".txt")
        )

        output_image.parent.mkdir(parents=True, exist_ok=True)
        output_label.parent.mkdir(parents=True, exist_ok=True)

        shutil.copy2(image_path, output_image)
        shutil.copy2(label_path, output_label)
        image_count += 1

    return image_count


if not source_train_images.exists() or not source_train_labels.exists():
    raise SystemExit(f"Source train split not found under: {source_root}")

output_train_images = output_root / "images" / "train"
output_train_labels = output_root / "labels" / "train"
output_train_images.mkdir(parents=True, exist_ok=True)
output_train_labels.mkdir(parents=True, exist_ok=True)

train_count = 0
augmentation_count = 0

for image_path in sorted(source_train_images.rglob("*")):
    if not image_path.is_file() or image_path.suffix.lower() not in image_extensions:
        continue

    relative_path = image_path.relative_to(source_train_images)
    label_path = (source_train_labels / relative_path).with_suffix(".txt")

    if not label_path.exists():
        raise SystemExit(f"Missing label file: {label_path}")

    image = cv2.imread(str(image_path))
    if image is None:
        print(f"Could not read image: {image_path}")
        continue

    label_text = label_path.read_text(encoding="utf-8")

    # Copy the original training image and its labels.
    original_output_image = output_train_images / relative_path
    original_output_label = (
        output_train_labels / relative_path.with_suffix(".txt")
    )
    original_output_image.parent.mkdir(parents=True, exist_ok=True)
    original_output_label.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(image_path, original_output_image)
    shutil.copy2(label_path, original_output_label)
    train_count += 1

    # Create geometry transforms and update their bounding boxes.
    variants = {
        "hflip": cv2.flip(image, 1),
        "vflip": cv2.flip(image, 0),
        "rot90": cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE),
        "light": cv2.convertScaleAbs(image, alpha=1.08, beta=8),
    }

    for suffix, variant_image in variants.items():
        variant_relative_path = relative_path.with_name(
            f"{relative_path.stem}_aug_{suffix}{relative_path.suffix}"
        )
        variant_label_path = (
            output_train_labels / variant_relative_path.with_suffix(".txt")
        )
        variant_image_path = output_train_images / variant_relative_path

        if suffix in {"hflip", "vflip", "rot90"}:
            variant_label_text = transform_labels(label_text, suffix)
        else:
            # Brightness changes do not move bounding boxes.
            variant_label_text = label_text

        variant_image_path.parent.mkdir(parents=True, exist_ok=True)
        variant_label_path.parent.mkdir(parents=True, exist_ok=True)

        if not cv2.imwrite(str(variant_image_path), variant_image):
            raise SystemExit(f"Could not save image: {variant_image_path}")

        variant_label_path.write_text(
            variant_label_text,
            encoding="utf-8",
        )
        augmentation_count += 1

# Keep validation images and labels unchanged.
val_count = copy_split(source_val_images, source_val_labels, "val")

data_yaml = output_root / "data.yaml"
data_yaml.write_text(
    f"path: {json.dumps(str(output_root.resolve()))}\n"
    "train: images/train\n"
    "val: images/val\n"
    "names:\n"
    "  0: vehicle\n",
    encoding="utf-8",
)

print(f"Original train images copied: {train_count}")
print(f"Augmented train images created: {augmentation_count}")
print(f"Validation images copied unchanged: {val_count}")
print(f"Dataset config: {data_yaml}")