from ultralytics import YOLO


class PlateDetector:
    def __init__(
        self,
        model_path,
        confidence=0.40,
        tracker="bytetrack.yaml",
        device="cpu"
    ):
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.tracker = tracker
        self.device = device

        print("License plate detector loaded successfully!")
        print(f"Tracker: {self.tracker}")
        print(f"Device: {self.device}")

    def detect(self, frame):
        results = self.model.track(
            source=frame,
            conf=self.confidence,
            tracker=self.tracker,
            persist=True,
            device=self.device,
            verbose=False
        )

        detections = []

        for result in results:
            boxes = result.boxes

            if boxes is None:
                continue

            track_ids = (
                boxes.id.int().cpu().tolist()
                if boxes.id is not None
                else [None] * len(boxes)
            )

            for box, track_id in zip(boxes, track_ids):
                x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()
                confidence = float(box.conf[0])

                detections.append({
                    "bbox": (
                        int(x1),
                        int(y1),
                        int(x2),
                        int(y2)
                    ),
                    "confidence": confidence,
                    "track_id": track_id
                })

        return detections

    def draw_detections(self, frame, detections):
        import cv2

        for detection in detections:
            x1, y1, x2, y2 = detection["bbox"]
            confidence = detection["confidence"]
            track_id = detection["track_id"]

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            if track_id is not None:
                label = f"ID: {track_id} | Plate: {confidence:.2f}"
            else:
                label = f"Plate: {confidence:.2f}"

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        return frame