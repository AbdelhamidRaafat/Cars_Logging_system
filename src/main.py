
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2

from video.video_reader import VideoReader
from detection.plate_detector import PlateDetector
from monitoring.roi_manager import ROIManager
from ocr.paddle_ocr import PlateOCR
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

    ocr = PlateOCR(
        lang="en",
        device="gpu:0"
    )

    # 2. Prepare output directories
    LOGS_DIR = OUTPUT_PLATE.parent / "logs"
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_VIDEO.parent.mkdir(parents=True, exist_ok=True)

    print(f"Monitoring area: {MONITORING_AREA}")
    print(f"Output directory: {OUTPUT_PLATE.parent}")
    print(f"Output video: {OUTPUT_VIDEO}")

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
    successful_ocr = 0
    saved_vehicles = 0

    logged_track_ids = set()
    vehicle_number = 0
    last_plate_text = ""

    try:

        while True:

            # 4. Read frame
            frame = video.read_frame()

            if frame is None:
                break

            frame_count += 1

            # 5. Detect and track plates on the COMPLETE frame
            detections = detector.detect(frame)

            total_detections += len(detections)

            accepted_frame_detections = []

            roi_rejected = 0
            missing_track_ids = 0

            for detection in detections:

                bbox = detection["bbox"]
                confidence = detection["confidence"]
                track_id = detection["track_id"]

                # 6. Accept only detections inside monitoring area
                if not roi.is_inside(bbox):
                    roi_rejected += 1
                    continue

                if track_id is None:
                    missing_track_ids += 1

                accepted_detections += 1

                accepted_frame_detections.append({
                    "bbox": bbox,
                    "confidence": confidence,
                    "track_id": track_id
                })

                # A track ID is required for one-time logging
                if track_id is None:
                    continue

                # Skip already logged tracks
                if track_id in logged_track_ids:
                    continue

                # 7. Crop plate from original frame
                plate_crop = crop_plate(frame, bbox)

                if plate_crop is None or plate_crop.size == 0:
                    continue

                # 8. Run OCR
                ocr_result = ocr.recognize(plate_crop)

                plate_text = ocr_result["text"]
                plate_confidence = ocr_result["confidence"]

                if not plate_text:
                    continue

                successful_ocr += 1
                last_plate_text = plate_text

                # 9. Generate unique filenames
                next_number = vehicle_number + 1
                plate_filename = f"car_{next_number:03d}"

                image_path = LOGS_DIR / f"{plate_filename}.jpg"
                text_path = LOGS_DIR / f"{plate_filename}.txt"

                # Save plate image
                image_saved = cv2.imwrite(
                    str(image_path),
                    plate_crop
                )

                if not image_saved:
                    print(f"Could not save image: {image_path}")
                    continue

                # Save OCR text
                try:
                    text_path.write_text(
                        plate_text,
                        encoding="utf-8"
                    )
                except OSError as error:
                    image_path.unlink(missing_ok=True)
                    print(f"Could not save text: {error}")
                    continue

                # Mark track as logged only after both files are saved
                vehicle_number = next_number
                logged_track_ids.add(track_id)
                saved_vehicles += 1

                print(
                    f"\nVEHICLE LOGGED"
                    f"\nTrack ID: {track_id}"
                    f"\nPlate: {plate_text}"
                    f"\nOCR confidence: {plate_confidence:.3f}"
                    f"\nImage: {image_path.name}"
                    f"\nText: {text_path.name}\n"
                )

            

            # 10. Draw accepted detections
            output_frame = detector.draw_detections(
                frame.copy(),
                accepted_frame_detections
            )

            # Draw monitoring area
            output_frame = roi.draw_roi(output_frame)

            # 11. Write annotated frame
            writer.write(output_frame)

            # Progress report
            if frame_count % 25 == 0:
                print(
                    f"Processed: {frame_count}/{video.total_frames} | "
                    f"YOLO detections: {total_detections} | "
                    f"Accepted: {accepted_detections} | "
                    f"Logged vehicles: {saved_vehicles}"
                )

    finally:
        video.release()
        writer.release()

    # 12. Final report
    print("\n========== PROCESSING COMPLETE ==========")
    print(f"Frames processed: {frame_count}")
    print(f"Total YOLO detections: {total_detections}")
    print(f"Accepted detections: {accepted_detections}")
    print(f"Successful OCR results: {successful_ocr}")
    print(f"Vehicles logged: {saved_vehicles}")
    print(f"Output directory: {LOGS_DIR}")
    print(f"Annotated video: {OUTPUT_VIDEO}")


if __name__ == "__main__":
    main()
