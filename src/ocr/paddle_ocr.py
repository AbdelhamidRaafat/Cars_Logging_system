from paddleocr import PaddleOCR


class PlateOCR:
    """
    License plate text recognition using PaddleOCR.

    Input:
        A cropped license plate image as a NumPy array (OpenCV BGR format).

    Output:
        A dictionary containing recognized text and confidence.
    """

    def __init__(self, lang="en", device="gpu:0"):
        self.ocr = PaddleOCR(
            lang=lang,
            device=device,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )

        print(f"PaddleOCR initialized successfully on {device}.")

    def recognize(self, plate_crop):
        """
        Recognize text from a license plate crop.

        Returns:
            {
                "text": str,
                "confidence": float,
                "lines": list
            }
        """

        # Validate input
        if plate_crop is None:
            raise ValueError("Plate crop cannot be None.")

        if not hasattr(plate_crop, "size") or plate_crop.size == 0:
            raise ValueError("Plate crop is empty or invalid.")

        # Run OCR
        results = self.ocr.predict(plate_crop)

        recognized_lines = []
        confidence_scores = []

        # Extract recognized text and confidence
        for result in results:
            texts = result.get("rec_texts", [])
            scores = result.get("rec_scores", [])

            for text, score in zip(texts, scores):
                text = str(text).strip()
                score = float(score)

                if text:
                    recognized_lines.append({
                        "text": text,
                        "confidence": score
                    })

                    confidence_scores.append(score)

        # Handle cases where no text was recognized
        if not recognized_lines:
            return {
                "text": "",
                "confidence": 0.0,
                "lines": []
            }

        # Combine recognized lines
        full_text = " ".join(
            line["text"] for line in recognized_lines
        )

        average_confidence = (
            sum(confidence_scores) / len(confidence_scores)
        )

        return {
            "text": full_text,
            "confidence": average_confidence,
            "lines": recognized_lines
        }
