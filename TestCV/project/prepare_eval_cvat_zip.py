from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


# Package eval images and labels in legacy CVAT YOLO 1.1 format.
images_root = Path("data/frames/eval")
labels_root = Path("data/pseudo_labels_eval_all_images")
zip_path = Path("data/cvat_eval_yolo11.zip")

image_extensions = {".jpg", ".jpeg", ".png"}

if not images_root.exists():
    raise SystemExit(f"Eval image folder not found: {images_root}")
if not labels_root.exists():
    raise SystemExit(f"Eval label folder not found: {labels_root}")

images = sorted(
    path
    for path in images_root.rglob("*")
    if path.is_file() and path.suffix.lower() in image_extensions
)

if not images:
    raise SystemExit(f"No eval images found in: {images_root}")

pairs = []
missing_labels = []

for image_path in images:
    relative_path = image_path.relative_to(images_root)
    label_path = (labels_root / relative_path).with_suffix(".txt")

    if label_path.exists():
        pairs.append((image_path, label_path, relative_path))
    else:
        missing_labels.append(relative_path.as_posix())

if missing_labels:
    print("Missing labels:")
    for name in missing_labels[:20]:
        print(f"  {name}")
    raise SystemExit(f"{len(missing_labels)} images have no matching label.")

zip_path.parent.mkdir(parents=True, exist_ok=True)

with ZipFile(zip_path, "w", compression=ZIP_DEFLATED) as archive:
    archive.writestr(
        "obj.data",
        "classes = 1\n"
        "names = obj.names\n"
        "train = train.txt\n",
    )
    archive.writestr("obj.names", "vehicle\n")

    train_paths = []

    for image_path, label_path, relative_path in pairs:
        image_member = Path("obj_train_data") / relative_path
        label_member = (
            Path("obj_train_data") / relative_path.with_suffix(".txt")
        )

        archive.write(image_path, arcname=image_member.as_posix())
        archive.write(label_path, arcname=label_member.as_posix())
        train_paths.append(image_member.as_posix())

    archive.writestr("train.txt", "\n".join(train_paths) + "\n")

print(f"Packaged {len(pairs)} images with matching labels.")
print(f"Archive: {zip_path}")