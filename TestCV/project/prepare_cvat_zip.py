from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


# Package original training images and matching YOLO labels for CVAT.
frames_root = Path("data/frames/train")
labels_root = Path("data/pseudo_labels_all_images")
zip_path = Path("data/cvat_train_dataset.zip")

image_extensions = {".jpg", ".jpeg", ".png"}

if not frames_root.exists():
    raise SystemExit(f"Image folder not found: {frames_root}")

if not labels_root.exists():
    raise SystemExit(f"Label folder not found: {labels_root}")

images = sorted(
    path
    for path in frames_root.rglob("*")
    if path.is_file()
    and path.suffix.lower() in image_extensions
    and not path.stem.endswith("_rot90")
)

if not images:
    raise SystemExit(f"No original training images found in: {frames_root}")

pairs = []
missing_labels = []
empty_labels = 0

for image_path in images:
    relative_path = image_path.relative_to(frames_root)
    label_path = (labels_root / relative_path).with_suffix(".txt")

    if not label_path.exists():
        missing_labels.append(relative_path.as_posix())
        continue

    if not label_path.read_text(encoding="utf-8").strip():
        empty_labels += 1

    pairs.append((image_path, label_path, relative_path))

if missing_labels:
    print("No matching .txt file for:")
    for name in missing_labels[:20]:
        print(f"  {name}")
    raise SystemExit(f"{len(missing_labels)} images have no label file.")

zip_path.parent.mkdir(parents=True, exist_ok=True)

with ZipFile(zip_path, "w", compression=ZIP_DEFLATED) as archive:
    archive.writestr(
        "data.yaml",
        "path: ./\n"
        "train: train.txt\n"
        "names:\n"
        "  0: vehicle\n",
    )

    train_list = []

    for image_path, label_path, relative_path in pairs:
        image_member = Path("images/train") / relative_path
        label_member = Path("labels/train") / relative_path.with_suffix(".txt")

        archive.write(image_path, arcname=image_member.as_posix())
        archive.write(label_path, arcname=label_member.as_posix())
        train_list.append(image_member.as_posix())

    archive.writestr("train.txt", "\n".join(train_list) + "\n")

print(f"ZIP created: {zip_path}")
print(f"Images and labels: {len(pairs)}")
print(f"Empty label files, with no boxes: {empty_labels}")