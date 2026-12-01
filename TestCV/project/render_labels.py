from pathlib import Path

import cv2


# Draw the current YOLO labels on the original training images.
frames_root = Path("data/frames/train")
labels_root = Path("data/pseudo_labels_all_images")
output_root = Path("data/review_manual")

image_extensions = {".jpg", ".jpeg", ".png"}

if not frames_root.exists():
    raise SystemExit(f"Training image folder not found: {frames_root}")

images = sorted(
    path
    for path in frames_root.rglob("*")
    if path.is_file()
    and path.suffix.lower() in image_extensions
    and not path.stem.endswith("_rot90")
)

if not images:
    raise SystemExit(f"No original images found in: {frames_root}")

for image_path in images:
    relative_path = image_path.relative_to(frames_root)
    label_path = (labels_root / relative_path).with_suffix(".txt")
    output_path = output_root / relative_path

    image = cv2.imread(str(image_path))
    if image is None:
        print(f"Could not read image: {image_path}")
        continue

    if not label_path.exists():
        print(f"Missing label file: {label_path}")
        continue

    image_height, image_width = image.shape[:2]

    with label_path.open("r", encoding="utf-8") as label_file:
        for line_number, line in enumerate(label_file, start=1):
            values = line.strip().split()
            if not values:
                continue

            if len(values) != 5:
                print(f"Skipping malformed label: {label_path}:{line_number}")
                continue

            class_id, x_center, y_center, box_width, box_height = map(
                float, values
            )

            # Convert normalized YOLO coordinates to pixel coordinates.
            x1 = int((x_center - box_width / 2) * image_width)
            y1 = int((y_center - box_height / 2) * image_height)
            x2 = int((x_center + box_width / 2) * image_width)
            y2 = int((y_center + box_height / 2) * image_height)

            x1 = max(0, min(image_width - 1, x1))
            y1 = max(0, min(image_height - 1, y1))
            x2 = max(0, min(image_width - 1, x2))
            y2 = max(0, min(image_height - 1, y2))

            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                image,
                "vehicle",
                (x1, max(y1 - 5, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image)
    print(f"Rendered: {output_path}")

print(f"\nReview images saved to: {output_root}")