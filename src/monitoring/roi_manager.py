
import cv2


class ROIManager:
    def __init__(self, monitoring_area):
        self.x1, self.y1, self.x2, self.y2 = monitoring_area

    def is_inside(self, bbox):
        """
        Check whether the center of a detected plate
        is inside the monitoring rectangle.
        """

        x1, y1, x2, y2 = bbox

        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2

        return (
            self.x1 <= center_x <= self.x2
            and self.y1 <= center_y <= self.y2
        )

    def draw_roi(self, frame):
        cv2.rectangle(
            frame,
            (self.x1, self.y1),
            (self.x2, self.y2),
            (255, 0, 0),
            2
        )

        cv2.putText(
            frame,
            "MONITORING AREA",
            (self.x1, self.y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 0, 0),
            2
        )

        return frame
