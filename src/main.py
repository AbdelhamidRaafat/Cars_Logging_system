import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2

from video.video_reader import VideoReader
from detection.plate_detector import PlateDetector
from monitoring.roi_manager import ROIManager
from utils.image_utils import crop_plate

from config.config import (
    VIDEO_PATH,
    MODEL_PATH,
    OUTPUT_PLATE,
    OUTPUT_VIDEO,
    MONITORING_AREA,
    CONFIDENCE_THRESHOLD
)


def main():

    # 1. Initialize components
    video = VideoReader(str(VIDEO_PATH))

    detector = PlateDetector(
        model_path=str(MODEL_PATH),
        confidence=CONFIDENCE_THRESHOLD
    )

    roi = ROIManager(MONITORING_AREA)

    # 2. Prepare output directories
    OUTPUT_PLATE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_VIDEO.parent.mkdir(parents=True, exist_ok=True)

    x1, y1, x2, y2 = MONITORING_AREA

    print(f"Monitoring area: {MONITORING_AREA}")
    print(f"Output image: {OUTPUT_PLATE}")

    # Remove previous crop
    if OUTPUT_PLATE.exists():
        OUTPUT_PLATE.unlink()

    # 3. Initialize output video
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(OUTPUT_VIDEO),
        fourcc,
        video.fps,
        (video.width, video.height)
    )

    if not writer.isOpened():
        video.release()
        raise RuntimeError("Could not create output video.")

    frame_count = 0
    total_detections = 0
    saved_count = 0

    try:
        while True:

            # Read frame
            frame = video.read_frame()

            if frame is None:
                break

            frame_count += 1

            # Crop monitoring area
            roi_frame = frame[y1:y2, x1:x2]

            if roi_frame.size == 0:
                raise ValueError("Invalid monitoring area.")

            # Detect plates inside ROI only
            detections = detector.detect(roi_frame)

            debug_roi = roi_frame.copy()

            for detection in detections:
                rx1, ry1, rx2, ry2 = detection["bbox"]

                cv2.rectangle(
                    debug_roi,
                    (rx1, ry1),
                    (rx2, ry2),
                    (0, 255, 0),
                    2
                )

            debug_path = PROJECT_ROOT / "debug_roi.jpg"
            cv2.imwrite(str(debug_path), debug_roi)

            total_detections += len(detections)

            full_frame_detections = []

            for detection in detections:

                rx1, ry1, rx2, ry2 = detection["bbox"]

                # Convert ROI coordinates to original frame coordinates
                bbox = (
                    rx1 + x1,
                    ry1 + y1,
                    rx2 + x1,
                    ry2 + y1
                )

                confidence = detection["confidence"]

                print("YOLO bbox:", detection["bbox"])
                print("Full-frame bbox:", bbox)

                # Debug: crop using YOLO's exact bounding box
                debug_crop = frame[
                    bbox[1]:bbox[3],
                    bbox[0]:bbox[2]
                ]

                debug_path = PROJECT_ROOT / "debug_crop.jpg"

                success = cv2.imwrite(str(debug_path), debug_crop)

                print("Debug image saved:", success)
                print("Debug path:", debug_path)

                # Normal crop with padding
                plate_crop = crop_plate(frame, bbox)

                if plate_crop is None:
                    continue

                success = cv2.imwrite(str(OUTPUT_PLATE), plate_crop)

                if success:
                    saved_count += 1

                full_frame_detections.append({
                    "bbox": bbox,
                    "confidence": confidence
                })

                print("YOLO bbox:", detection["bbox"])
                print("Full-frame bbox:", bbox)

            # Draw detections and monitoring area
            output_frame = detector.draw_detections(
                frame.copy(),
                full_frame_detections
            )

            output_frame = roi.draw_roi(output_frame)

            cv2.putText(
                output_frame,
                f"Frame: {frame_count}/{video.total_frames}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

            writer.write(output_frame)

            # Progress report
            if frame_count % 25 == 0:
                print(
                    f"Processed {frame_count}/{video.total_frames} | "
                    f"Detections: {total_detections} | "
                    f"Saved crops: {saved_count}"
                )

    finally:
        video.release()
        writer.release()

    print("\n========== PROCESSING COMPLETE ==========")
    print(f"Frames processed: {frame_count}")
    print(f"Total detections: {total_detections}")
    print(f"Plate crops saved: {saved_count}")
    print(f"Latest plate: {OUTPUT_PLATE}")
    print(f"Annotated video: {OUTPUT_VIDEO}")


if __name__ == "__main__":
    main()
