from pathlib import Path

import cv2


# Set the time interval between extracted frames, in seconds.
FRAME_INTERVAL_SECONDS = 5.0

videos_root = Path("data/videos")
frames_root = Path("data/frames")
video_extensions = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


if FRAME_INTERVAL_SECONDS <= 0:
    raise SystemExit("FRAME_INTERVAL_SECONDS must be greater than zero.")

if not videos_root.exists():
    raise SystemExit(f"Video folder not found: {videos_root}")

videos = sorted(
    path
    for path in videos_root.rglob("*")
    if path.is_file() and path.suffix.lower() in video_extensions
)

if not videos:
    raise SystemExit(f"No video files found in: {videos_root}")

for video_path in videos:
    relative_video_path = video_path.relative_to(videos_root)
    output_dir = frames_root / relative_video_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        print(f"Could not open video: {video_path}")
        continue

    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        print(f"Could not determine FPS for: {video_path}")
        capture.release()
        continue

    # Convert the requested time interval into a frame interval.
    frame_interval = max(1, round(fps * FRAME_INTERVAL_SECONDS))
    frame_index = 0
    saved_count = 0

    while True:
        success, frame = capture.read()
        if not success:
            break

        if frame_index % frame_interval == 0:
            output_path = output_dir / f"{video_path.stem}frame_{saved_count + 1:06d}.jpg"

            if cv2.imwrite(str(output_path), frame):
                saved_count += 1

        frame_index += 1

    capture.release()
    print(f"{video_path.name}: saved {saved_count} frames to {output_dir}")

print("\nDone.")