import sys
from pathlib import Path

import cv2
import torch
import paddle

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from video.video_reader import VideoReader
from detection.plate_detector import PlateDetector
from monitoring.roi_manager import ROIManager
from ocr.paddle_ocr import PlateOCR
from utils.image_utils import crop_plate

from config.config import (
    MODEL_PATH,
    MONITORING_AREA,
    CONFIDENCE_THRESHOLD
)


# Select devices independently for YOLO and PaddleOCR
YOLO_DEVICE = 0 if torch.cuda.is_available() else "cpu"

OCR_DEVICE = (
    "gpu:0"
    if paddle.device.is_compiled_with_cuda()
    else "cpu"
)


def main(video_path, output_dir):

    video_path = Path(video_path)
    output_dir = Path(output_dir)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    # Create output directories
    logs_dir = output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    output_dir.mkdir(parents=True, exist_ok=True)

    output_video = output_dir / "annotated_video.mp4"

    print(f"YOLO Device: {YOLO_DEVICE}")
    print(f"OCR Device: {OCR_DEVICE}")
    print(f"Monitoring area: {MONITORING_AREA}")

    # 1. Initialize components
    video = VideoReader(str(video_path))

    writer = None

    try:

        detector = PlateDetector(
            model_path=str(MODEL_PATH),
            confidence=CONFIDENCE_THRESHOLD,
            device=YOLO_DEVICE
        )

        roi = ROIManager(MONITORING_AREA)

        ocr = PlateOCR(
            lang="en",
            device=OCR_DEVICE
        )

        # 2. Initialize output video
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        fps = video.fps if video.fps > 0 else 25.0

        writer = cv2.VideoWriter(
            str(output_video),
            fourcc,
            fps,
            (video.width, video.height)
        )

        if not writer.isOpened():
            raise RuntimeError("Could not create output video.")

        # 3. Statistics
        frame_count = 0
        total_detections = 0
        accepted_detections = 0
        successful_ocr = 0
        saved_vehicles = 0

        logged_track_ids = set()
        recognized_plates = []

        vehicle_number = 0

        # 4. Process video frames
        while True:

            frame = video.read_frame()

            if frame is None:
                break

            frame_count += 1

            # Detect and track plates
            detections = detector.detect(frame)

            total_detections += len(detections)

            accepted_frame_detections = []

            for detection in detections:

                bbox = detection["bbox"]
                confidence = detection["confidence"]
                track_id = detection["track_id"]

                # Check monitoring area
                if not roi.is_inside(bbox):
                    continue

                accepted_detections += 1

                accepted_frame_detections.append({
                    "bbox": bbox,
                    "confidence": confidence,
                    "track_id": track_id
                })

                if track_id is None:
                    continue

                if track_id in logged_track_ids:
                    continue

                # Crop plate
                plate_crop = crop_plate(frame, bbox)

                if plate_crop is None or plate_crop.size == 0:
                    continue

                # OCR
                ocr_result = ocr.recognize(plate_crop)

                plate_text = ocr_result["text"]
                plate_confidence = ocr_result["confidence"]

                if not plate_text:
                    continue

                successful_ocr += 1

                # Generate unique filenames
                next_number = vehicle_number + 1

                plate_filename = f"car_{next_number:03d}"

                image_path = logs_dir / f"{plate_filename}.jpg"
                text_path = logs_dir / f"{plate_filename}.txt"

                # Save plate image
                image_saved = cv2.imwrite(
                    str(image_path),
                    plate_crop
                )

                if not image_saved:
                    print(f"Could not save image: {image_path}")
                    continue

                # Save recognized text
                try:
                    text_path.write_text(
                        plate_text,
                        encoding="utf-8"
                    )

                except OSError as error:
                    image_path.unlink(missing_ok=True)
                    print(f"Could not save text: {error}")
                    continue

                # Mark track as logged
                vehicle_number = next_number
                logged_track_ids.add(track_id)

                saved_vehicles += 1

                recognized_plates.append({
                    "plate": plate_text,
                    "confidence": plate_confidence,
                    "track_id": track_id
                })

                print(
                    f"\nVEHICLE LOGGED"
                    f"\nTrack ID: {track_id}"
                    f"\nPlate: {plate_text}"
                    f"\nOCR confidence: {plate_confidence:.3f}\n"
                )

            # Draw detections
            output_frame = detector.draw_detections(
                frame.copy(),
                accepted_frame_detections
            )

            # Draw monitoring area
            output_frame = roi.draw_roi(output_frame)

            # Write processed frame
            writer.write(output_frame)

            # Progress report
            if frame_count % 25 == 0:
                print(
                    f"Processed: {frame_count}/{video.total_frames} | "
                    f"YOLO detections: {total_detections} | "
                    f"Accepted: {accepted_detections} | "
                    f"Logged vehicles: {saved_vehicles}"
                )

        print("\n========== PROCESSING COMPLETE ==========")
        print(f"Frames processed: {frame_count}")
        print(f"Total YOLO detections: {total_detections}")
        print(f"Accepted detections: {accepted_detections}")
        print(f"Successful OCR results: {successful_ocr}")
        print(f"Vehicles logged: {saved_vehicles}")
        print(f"Output video: {output_video}")

        return {
            "output_video": str(output_video),
            "recognized_plates": recognized_plates,
            "total_vehicles": saved_vehicles,
            "frames_processed": frame_count
        }

    finally:

        video.release()

        if writer is not None:
            writer.release()


if __name__ == "__main__":

    from config.config import VIDEO_PATH, CAPTURES_DIR

    result = main(
        video_path=VIDEO_PATH,
        output_dir=CAPTURES_DIR / "manual_run"
    )

    print(result)