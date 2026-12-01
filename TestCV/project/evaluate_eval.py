from pathlib import Path
import csv
import json
import math
import re
import shutil

import cv2
from ultralytics import YOLO


# Configure paths and freeze these settings before evaluating the eval clip.
project_root = Path("/Users/alexanderchulanov/Documents/TestCV/project")
model_path = project_root / "runs/detect/augmented_1280/weights/best.pt"
images_root = project_root / "Data/frames/eval"
labels_root = project_root / "Data/pseudo_labels_eval_all_images"
output_root = project_root / "Data/eval_metrics"

# Set this to the confidence threshold selected using validation data.
CONF_THRESHOLD = 0.05
IMAGE_SIZE = 1280
IOU_THRESHOLD = 0.50

# Approximate camera and vehicle assumptions.
HORIZONTAL_FOV_DEG = 70.0
REFERENCE_CAR_LENGTH_M = 4.5

# Set the actual interval used when extracting eval frames.
FRAME_INTERVAL_SECONDS = 1.0

# If known, set the exact source-video duration in seconds.
# Otherwise, duration is estimated from the number of frames and interval.
EVAL_DURATION_SECONDS = None

DEVICE = "mps"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
BANDS = ("0-200m", "200-400m", "over-400m")


def estimate_distance(box, image_width):
    """Estimate distance from the longer side of a vehicle box."""
    x1, y1, x2, y2 = box
    vehicle_length_px = max(x2 - x1, y2 - y1)

    if vehicle_length_px <= 0:
        return float("inf")

    focal_px = image_width / (
        2.0 * math.tan(math.radians(HORIZONTAL_FOV_DEG / 2.0))
    )
    return REFERENCE_CAR_LENGTH_M * focal_px / vehicle_length_px


def get_band(distance_m):
    if distance_m <= 200:
        return "0-200m"
    if distance_m <= 400:
        return "200-400m"
    return "over-400m"


def box_iou(box_a, box_b):
    """Calculate intersection over union for two xyxy boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    intersection = iw * ih

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def read_gt(label_path, image_width, image_height):
    """Read YOLO boxes; an optional sixth field is a consistent track ID."""
    objects = []

    for line_number, line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        values = line.split()
        if not values:
            continue

        if len(values) not in (5, 6):
            raise ValueError(
                f"{label_path}:{line_number}: expected 5 YOLO fields "
                "or 6 fields including track_id"
            )

        class_id = int(float(values[0]))
        if class_id != 0:
            raise ValueError(
                f"{label_path}:{line_number}: expected vehicle class 0"
            )

        xc, yc, box_width, box_height = map(float, values[1:5])
        x1 = (xc - box_width / 2) * image_width
        y1 = (yc - box_height / 2) * image_height
        x2 = (xc + box_width / 2) * image_width
        y2 = (yc + box_height / 2) * image_height

        box = (
            max(0.0, min(float(image_width), x1)),
            max(0.0, min(float(image_height), y1)),
            max(0.0, min(float(image_width), x2)),
            max(0.0, min(float(image_height), y2)),
        )

        distance_m = estimate_distance(box, image_width)
        track_id = int(float(values[5])) if len(values) == 6 else None

        objects.append({
            "box": box,
            "distance_m": distance_m,
            "band": get_band(distance_m),
            "track_id": track_id,
        })

    return objects


def frame_time(image_path, fallback_index):
    """Read the trailing frame number and convert it to seconds."""
    match = re.search(r"(\d+)$", image_path.stem)
    frame_number = int(match.group(1)) if match else fallback_index + 1
    return max(0, frame_number - 1) * FRAME_INTERVAL_SECONDS


if not model_path.exists():
    raise SystemExit(f"Model not found: {model_path}")
if not images_root.exists():
    raise SystemExit(f"Eval image folder not found: {images_root}")
if not labels_root.exists():
    raise SystemExit(f"Eval labels folder not found: {labels_root}")

images = sorted(
    path for path in images_root.rglob("*")
    if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
)
if not images:
    raise SystemExit(f"No eval images found in: {images_root}")

output_root.mkdir(parents=True, exist_ok=True)
preview_root = output_root / "previews"
preview_root.mkdir(parents=True, exist_ok=True)

counts = {band: {"tp": 0, "fp": 0, "fn": 0} for band in BANDS}
track_first_visible = {}
track_first_detected = {}
track_band = {}
track_ids_available = True
frame_times = []

model = YOLO(str(model_path))

# Prepare a standard YOLO dataset copy for Ultralytics mAP evaluation.
eval_dataset = output_root / "eval_yolo_dataset"
if eval_dataset.exists():
    shutil.rmtree(eval_dataset)

eval_images_copy = eval_dataset / "images" / "val"
eval_labels_copy = eval_dataset / "labels" / "val"
eval_images_copy.mkdir(parents=True, exist_ok=True)
eval_labels_copy.mkdir(parents=True, exist_ok=True)

for frame_index, image_path in enumerate(images):
    relative_path = image_path.relative_to(images_root)
    label_path = (labels_root / relative_path).with_suffix(".txt")

    if not label_path.exists():
        raise SystemExit(f"Missing GT label: {label_path}")

    image = cv2.imread(str(image_path))
    if image is None:
        print(f"Could not read image: {image_path}")
        continue

    height, width = image.shape[:2]
    timestamp = frame_time(image_path, frame_index)
    frame_times.append(timestamp)

    gt_objects = read_gt(label_path, width, height)

    # Copy image-label pairs for Ultralytics' overall mAP calculation.
    copied_image = eval_images_copy / relative_path
    copied_label = eval_labels_copy / relative_path.with_suffix(".txt")
    copied_image.parent.mkdir(parents=True, exist_ok=True)
    copied_label.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(image_path, copied_image)
    shutil.copy2(label_path, copied_label)

    for obj in gt_objects:
        track_id = obj["track_id"]
        if track_id is None:
            track_ids_available = False
        else:
            track_first_visible.setdefault(track_id, timestamp)
            track_band.setdefault(track_id, obj["band"])

    result = model.predict(
        source=image,
        imgsz=IMAGE_SIZE,
        conf=CONF_THRESHOLD,
        device=DEVICE,
        verbose=False,
    )[0]

    predictions = []
    for box in result.boxes:
        xyxy = tuple(float(value) for value in box.xyxy[0].tolist())
        distance_m = estimate_distance(xyxy, width)

        predictions.append({
            "box": xyxy,
            "score": float(box.conf[0].item()),
            "distance_m": distance_m,
            "band": get_band(distance_m),
        })

    # Match detections by descending confidence, one prediction per GT box.
    unmatched_gt = set(range(len(gt_objects)))

    for pred_index in sorted(
        range(len(predictions)),
        key=lambda index: predictions[index]["score"],
        reverse=True,
    ):
        best_gt_index = None
        best_overlap = 0.0

        for gt_index in unmatched_gt:
            overlap = box_iou(
                predictions[pred_index]["box"],
                gt_objects[gt_index]["box"],
            )
            if overlap > best_overlap:
                best_overlap = overlap
                best_gt_index = gt_index

        if best_gt_index is not None and best_overlap >= IOU_THRESHOLD:
            unmatched_gt.remove(best_gt_index)
            gt_obj = gt_objects[best_gt_index]
            counts[gt_obj["band"]]["tp"] += 1

            if gt_obj["track_id"] is not None:
                track_first_detected.setdefault(gt_obj["track_id"], timestamp)
        else:
            counts[predictions[pred_index]["band"]]["fp"] += 1

    for gt_index in unmatched_gt:
        counts[gt_objects[gt_index]["band"]]["fn"] += 1

    # Save a preview with GT boxes in green and predictions in red.
    preview = image.copy()

    for obj in gt_objects:
        x1, y1, x2, y2 = map(int, obj["box"])
        cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(
            preview,
            f"GT {obj['band']}",
            (x1, max(y1 - 5, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 200, 0),
            1,
        )

    for pred in predictions:
        x1, y1, x2, y2 = map(int, pred["box"])
        cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(
            preview,
            f"P {pred['score']:.2f} {pred['band']}",
            (x1, min(y2 + 15, height - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 0, 255),
            1,
        )

    preview_path = preview_root / relative_path
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(preview_path), preview)

    print(f"Evaluated: {relative_path}")

if not frame_times:
    raise SystemExit("No eval frames were processed.")

duration_seconds = (
    EVAL_DURATION_SECONDS
    if EVAL_DURATION_SECONDS is not None
    else len(frame_times) * FRAME_INTERVAL_SECONDS
)
duration_minutes = duration_seconds / 60.0

metrics_csv = output_root / "metrics_by_band.csv"
with metrics_csv.open("w", newline="", encoding="utf-8") as csv_file:
    writer = csv.writer(csv_file)
    writer.writerow([
        "distance_band",
        "TP",
        "FP",
        "FN",
        "GT_objects",
        "detection_rate",
        "precision",
        "false_alarms_per_min",
        "TTFD_mean_seconds",
        "TTFD_median_seconds",
        "tracks_never_detected",
    ])

    for band in BANDS:
        tp = counts[band]["tp"]
        fp = counts[band]["fp"]
        fn = counts[band]["fn"]

        detection_rate = tp / (tp + fn) if tp + fn else ""
        precision = tp / (tp + fp) if tp + fp else ""
        false_alarms = fp / duration_minutes if duration_minutes else ""

        delays = []
        never_detected = ""

        if track_ids_available:
            band_tracks = [
                track_id
                for track_id, track_start_band in track_band.items()
                if track_start_band == band
            ]
            delays = [
                track_first_detected[track_id] - track_first_visible[track_id]
                for track_id in band_tracks
                if track_id in track_first_detected
            ]
            never_detected = len(band_tracks) - len(delays)

        mean_delay = sum(delays) / len(delays) if delays else ""
        median_delay = sorted(delays)[len(delays) // 2] if delays else ""

        writer.writerow([
            band,
            tp,
            fp,
            fn,
            tp + fn,
            detection_rate,
            precision,
            false_alarms,
            mean_delay,
            median_delay,
            never_detected,
        ])

print(f"\nMetrics saved to: {metrics_csv}")
print(f"Prediction/GT previews: {preview_root}")
print(f"Duration used for false alarms/min: {duration_seconds:.1f} sec")

if not track_ids_available:
    print(
        "TTFD is unavailable: GT labels need a sixth field with a consistent "
        "track_id across frames."
    )

# Compute the bonus overall mAP@0.5 on the eval set.
data_yaml = eval_dataset / "data.yaml"
data_yaml.write_text(
    f"path: {json.dumps(str(eval_dataset.resolve()))}\n"
    "train: images/val\n"
    "val: images/val\n"
    "names:\n"
    "  0: vehicle\n",
    encoding="utf-8",
)

val_results = model.val(
    data=str(data_yaml),
    imgsz=IMAGE_SIZE,
    device=DEVICE,
    verbose=False,
)

print(f"Overall eval mAP@0.5: {val_results.box.map50:.4f}")