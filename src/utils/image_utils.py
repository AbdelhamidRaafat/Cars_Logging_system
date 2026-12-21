
def crop_plate(frame, bbox, horizontal_padding=0.30, vertical_padding=0.10):
    """
    Crop a license plate with additional horizontal and vertical padding.
    """
    height, width = frame.shape[:2]

    x1, y1, x2, y2 = map(int, bbox)

    box_width = x2 - x1
    box_height = y2 - y1

    pad_x = int(box_width * horizontal_padding)
    pad_y = int(box_height * vertical_padding)

    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(width, x2 + pad_x)
    y2 = min(height, y2 + pad_y)

    if x2 <= x1 or y2 <= y1:
        return None

    return frame[y1:y2, x1:x2].copy()
