from pathlib import Path

import cv2
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction


# Read original training images and save draft YOLO labels.
frames_root = Path("data/frames/eval")
labels_root = Path("data/pseudo_labels_eval_all_images")

image_extensions = {".jpg", ".jpeg", ".png"}
vehicle_class_ids = {2, 3, 5, 7}  # COCO: car, motorcycle, bus, truck

# Keep existing labels so rerunning this script does not erase manual edits.
OVERWRITE_EXISTING_LABELS = False

detection_model = AutoDetectionModel.from_pretrained(
    model_type="ultralytics",
    model_path="yolo11s.pt",
    confidence_threshold=0.10,
    device="mps",
)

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
    label_path.parent.mkdir(parents=True, exist_ok=True)

    if label_path.exists() and not OVERWRITE_EXISTING_LABELS:
        print(f"Keeping existing label: {label_path}")
        continue

    image = cv2.imread(str(image_path))
    if image is None:
        print(f"Could not read image: {image_path}")
        continue

    image_height, image_width = image.shape[:2]

    # Detect objects on image tiles to improve small vehicle detection.
    result = get_sliced_prediction(
        image,
        detection_model,
        slice_height=320,
        slice_width=320,
        overlap_height_ratio=0.2,
        overlap_width_ratio=0.2,
    )

    predictions = []

    for item in result.object_prediction_list:
        if int(item.category.id) not in vehicle_class_ids:
            continue

        x1, y1, x2, y2 = item.bbox.to_xyxy()
        x1 = max(0.0, min(float(image_width), x1))
        x2 = max(0.0, min(float(image_width), x2))
        y1 = max(0.0, min(float(image_height), y1))
        y2 = max(0.0, min(float(image_height), y2))

        if x2 > x1 and y2 > y1:
            predictions.append((x1, y1, x2, y2, float(item.score.value)))

    # Remove duplicate boxes from overlapping tiles.
    nms_boxes = [
        [x1, y1, x2 - x1, y2 - y1]
        for x1, y1, x2, y2, score in predictions
    ]
    scores = [score for x1, y1, x2, y2, score in predictions]

    keep = cv2.dnn.NMSBoxes(
        nms_boxes,
        scores,
        score_threshold=0.05,
        nms_threshold=0.45,
    )
    keep_indices = keep.flatten().tolist() if len(keep) else []

    # Save all vehicle categories as the single class "vehicle" (class 0).
    with label_path.open("w", encoding="utf-8") as label_file:
        for index in keep_indices:
            x1, y1, x2, y2, score = predictions[index]

            x_center = ((x1 + x2) / 2) / image_width
            y_center = ((y1 + y2) / 2) / image_height
            box_width = (x2 - x1) / image_width
            box_height = (y2 - y1) / image_height

            label_file.write(
                f"0 {x_center:.6f} {y_center:.6f} "
                f"{box_width:.6f} {box_height:.6f}\n"
            )

    print(f"Created: {label_path}")

print(f"\nDraft labels saved to: {labels_root}")