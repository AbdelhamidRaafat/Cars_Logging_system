
import cv2
from pathlib import Path

from video.video_reader import VideoReader
from detection.plate_detector import PlateDetector
from monitoring.roi_manager import ROIManager
from utils.image_utils import crop_plate


VIDEO_PATH = "/mnt/d/ROUTE/Park_Logging_system/data/videos/test_video.avi"
MODEL_PATH = "/mnt/d/ROUTE/Park_Logging_system/models/license_plate_detector.pt"

OUTPUT_PLATE = Path("/mnt/d/ROUTE/Park_Logging_system/data/captures/plate.jpg")
OUTPUT_VIDEO = Path("/mnt/d/ROUTE/Park_Logging_system/data/captures/annotated_video.mp4")
ANNOTATED_OUTPUT = "/mnt/d/ROUTE/Park_Logging_system/data/captures/cropping_test.jpg"

MONITORING_AREA = (50, 420, 620, 665)


def main():

    video = VideoReader(VIDEO_PATH)

    detector = PlateDetector(
        model_path=MODEL_PATH,
        confidence=0.40
    )

    roi = ROIManager(MONITORING_AREA)

    OUTPUT_PLATE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_VIDEO.parent.mkdir(parents=True, exist_ok=True)

    x1, y1, x2, y2 = MONITORING_AREA

    # Initialize output video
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

            # 1. Read next frame
            frame = video.read_frame()

            if frame is None:
                break

            frame_count += 1

            # 2. Crop monitoring area only
            roi_frame = frame[y1:y2, x1:x2]

            if roi_frame.size == 0:
                print("Invalid monitoring area.")
                break

            # 3. Detect plates inside ROI
            detections = detector.detect(roi_frame)

            total_detections += len(detections)

            full_frame_detections = []

            for detection in detections:

                rx1, ry1, rx2, ry2 = detection["bbox"]

                # 4. Convert ROI coordinates to original coordinates
                bbox = (
                    rx1 + x1,
                    ry1 + y1,
                    rx2 + x1,
                    ry2 + y1
                )

                confidence = detection["confidence"]

                # 5. Crop plate from original frame
                plate_crop = crop_plate(frame, bbox)

                if plate_crop is None:
                    continue

                saved_count += 1

                crop_path = OUTPUT_PLATE

                cv2.imwrite(str(crop_path), plate_crop)

                full_frame_detections.append({
                    "bbox": bbox,
                    "confidence": confidence
                })

            # 6. Annotate original frame
            output_frame = detector.draw_detections(
                frame.copy(),
                full_frame_detections
            )

            output_frame = roi.draw_roi(output_frame)

            # Add frame counter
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

            # Progress report every 25 frames
            if frame_count % 25 == 0:
                print(
                    f"Processed {frame_count}/{video.total_frames} frames | "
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
    print(f"Annotated video: {OUTPUT_VIDEO}")
    print(f"Plate images: {OUTPUT_PLATE}")


if __name__ == "__main__":
    main()
