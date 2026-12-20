
import cv2

from video.video_reader import VideoReader
from detection.plate_detector import PlateDetector
from monitoring.roi_manager import ROIManager


VIDEO_PATH = "/mnt/d/ROUTE/Park_Logging_system/data/videos/test_video.avi"
MODEL_PATH = "/mnt/d/ROUTE/Park_Logging_system/models/license_plate_detector.pt"
OUTPUT_PATH = "/mnt/d/ROUTE/Park_Logging_system/data/captures/roi_test.jpg"

MONITORING_AREA = (50, 420, 620, 665)


def main():

    video = VideoReader(VIDEO_PATH)

    detector = PlateDetector(
        model_path=MODEL_PATH,
        confidence=0.40
    )

    roi = ROIManager(MONITORING_AREA)

    try:
        frame = video.read_frame()

        if frame is None:
            print("Could not read frame.")
            return

        detections = detector.detect(frame)

        for detection in detections:
            bbox = detection["bbox"]

            if roi.is_inside(bbox):
                print("Plate detected INSIDE monitoring area!")
            else:
                print("Plate detected OUTSIDE monitoring area.")

        frame = detector.draw_detections(frame.copy(), detections)
        frame = roi.draw_roi(frame)

        cv2.imwrite(OUTPUT_PATH, frame)

        print(f"ROI test saved to: {OUTPUT_PATH}")

    finally:
        video.release()


if __name__ == "__main__":
    main()
