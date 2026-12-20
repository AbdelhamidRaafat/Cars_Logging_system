
def crop_plate(frame, bbox):
    """
    Extract a license plate from a video frame.

    Args:
        frame: Original video frame.
        bbox: (x1, y1, x2, y2) bounding box.

    Returns:
        Cropped plate image, or None if invalid.
    """

    height, width = frame.shape[:2]

    x1, y1, x2, y2 = map(int, bbox)

    # Keep coordinates inside image boundaries
    x1 = max(0, min(x1, width))
    y1 = max(0, min(y1, height))
    x2 = max(0, min(x2, width))
    y2 = max(0, min(y2, height))

    if x2 <= x1 or y2 <= y1:
        return None

    cropped = frame[y1:y2, x1:x2].copy()

    if cropped.size == 0:
        return None

    return cropped
