import os
import sys
import pickle
import struct
from pathlib import Path
from typing import List, Tuple, Optional, Any

os.environ["FLAGS_allocator_strategy"] = "auto_growth"

import cv2
import numpy as np
from paddleocr import TextRecognition

sys.path.insert(0, str(Path(__file__).parent))
import enhance


def _extract_text(result) -> Tuple[Optional[str], float]:
    """Extract text from TextRecognition result format."""
    if not result:
        return None, 0.0

    # TextRecognition returns a list of result dictionaries
    # Each result has 'rec_text' and 'rec_score' at the top level
    try:
        # Result is a list, get first item
        if isinstance(result, list) and len(result) > 0:
            first_result = result[0]

            # Try to access as dictionary first
            if isinstance(first_result, dict):
                # Check if rec_text and rec_score are at top level
                text = first_result.get("rec_text")
                score = first_result.get("rec_score", 0.0)

                # If not at top level, try 'res' sub-dict
                if text is None:
                    res_dict = first_result.get("res", {})
                    text = res_dict.get("rec_text")
                    score = res_dict.get("rec_score", 0.0)
            elif hasattr(first_result, "rec_text"):
                # It might be an object with attributes
                text = getattr(first_result, "rec_text", None)
                score = getattr(first_result, "rec_score", 0.0)
            else:
                print(
                    f"Unexpected result format: {type(first_result)}", file=sys.stderr
                )
                return None, 0.0

            if text:
                print(
                    f"OCR extracted: '{text}' (confidence: {score:.3f})",
                    file=sys.stderr,
                )
                return text, float(score)
            else:
                print(
                    f"No text found. Result keys: {list(first_result.keys()) if isinstance(first_result, dict) else 'not a dict'}",
                    file=sys.stderr,
                )
                return None, 0.0

        print(f"Result is not a list or is empty: {type(result)}", file=sys.stderr)
        return None, 0.0
    except Exception as e:
        print(
            f"Error extracting text: {e}, result type: {type(result)}", file=sys.stderr
        )
        import traceback

        traceback.print_exc(file=sys.stderr)
        return None, 0.0


def run_ocr_on_plate(
    plate_img: np.ndarray, ocr: TextRecognition, enhancer: enhance.ImageEnhancer
) -> Tuple[Optional[str], float]:

    if plate_img is None:
        return None, 0.0

    enhanced_img, errors = enhancer.enhance(plate_img)
    if errors:
        # Log errors but continue with whatever image we have
        print(f"Enhancement errors: {errors}", file=sys.stderr)

    result = ocr.predict(enhanced_img)
    return _extract_text(result)


def read_input() -> Optional[List[np.ndarray]]:

    try:
        # Read 4 bytes for length
        length_bytes = sys.stdin.buffer.read(4)
        if not length_bytes:
            return None
        length = struct.unpack("!I", length_bytes)[0]

        # Read the pickle data
        pickle_data = sys.stdin.buffer.read(length)
        if len(pickle_data) != length:
            return None

        return pickle.loads(pickle_data)
    except Exception as e:
        print(f"Error reading input: {e}", file=sys.stderr)
        return None


def write_output(data: Any) -> None:

    try:
        pickle_data = pickle.dumps(data)
        length_bytes = struct.pack("!I", len(pickle_data))
        sys.stdout.buffer.write(length_bytes)
        sys.stdout.buffer.write(pickle_data)
        sys.stdout.buffer.flush()
    except Exception as e:
        print(f"Error writing output: {e}", file=sys.stderr)


def main():

    try:
        # Initialize TextRecognition with GPU support
        # Use PP-OCRv5_mobile_rec for faster inference on license plates
        ocr = TextRecognition(
            model_name="PP-OCRv5_server_rec", device="gpu:0"  # Use GPU device 0
        )
        enhancer = enhance.ImageEnhancer()
        print("OCR Service Ready (GPU:0 enabled)", file=sys.stderr)
    except Exception as e:
        print(f"Failed to initialize OCR service: {e}", file=sys.stderr)
        sys.exit(1)

    while True:
        plate_images = read_input()
        if plate_images is None:
            break

        results = []
        for plate_img in plate_images:
            try:
                text, conf = run_ocr_on_plate(plate_img, ocr, enhancer)
                results.append((text, conf))
            except Exception as e:
                print(f"Error processing plate: {e}", file=sys.stderr)
                results.append((None, 0.0))

        write_output(results)


if __name__ == "__main__":
    main()
