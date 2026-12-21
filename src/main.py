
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

    print(f"Monitoring area: {MONITORING_AREA}")
    print(f"Output plate: {OUTPUT_PLATE}")
    print(f"Output video: {OUTPUT_VIDEO}")

    # Remove previous plate image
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
    accepted_detections = 0
    saved_crops = 0

    try:

        while True:

            # 4. Read frame
            frame = video.read_frame()

            if frame is None:
                break

            frame_count += 1

            # 5. Detect plates on the COMPLETE frame
            detections = detector.detect(frame)

            total_detections += len(detections)

            accepted_frame_detections = []

            for detection in detections:

                bbox = detection["bbox"]
                confidence = detection["confidence"]

                # 6. Accept only detections inside monitoring area
                if not roi.is_inside(bbox):
                    continue

                accepted_detections += 1

                # 7. Crop plate from the original full frame
                plate_crop = crop_plate(frame, bbox)

                if plate_crop is None or plate_crop.size == 0:
                    continue

                # 8. Save the latest accepted plate
                success = cv2.imwrite(
                    str(OUTPUT_PLATE),
                    plate_crop
                )

                if success:
                    saved_crops += 1

                # Keep accepted detection for video annotation
                accepted_frame_detections.append({
                    "bbox": bbox,
                    "confidence": confidence
                })

            # 9. Draw accepted detections
            output_frame = detector.draw_detections(
                frame.copy(),
                accepted_frame_detections
            )

            # Draw monitoring area
            output_frame = roi.draw_roi(output_frame)

            # Display processing information
            cv2.putText(
                output_frame,
                f"Frame: {frame_count}/{video.total_frames}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

            # 10. Write annotated frame
            writer.write(output_frame)

            # Progress report
            if frame_count % 25 == 0:
                print(
                    f"Processed: {frame_count}/{video.total_frames} | "
                    f"YOLO detections: {total_detections} | "
                    f"Accepted: {accepted_detections} | "
                    f"Saved crops: {saved_crops}"
                )

    finally:
        video.release()
        writer.release()

    # 11. Final report
    print("\n========== PROCESSING COMPLETE ==========")
    print(f"Frames processed: {frame_count}")
    print(f"Total YOLO detections: {total_detections}")
    print(f"Accepted detections: {accepted_detections}")
    print(f"Saved plate crops: {saved_crops}")
    print(f"Latest plate: {OUTPUT_PLATE}")
    print(f"Annotated video: {OUTPUT_VIDEO}")


if __name__ == "__main__":
    main()
