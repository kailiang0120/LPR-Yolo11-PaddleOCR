import numpy as np
from typing import Sequence, Optional


def crop_plate(input_frame: np.ndarray, box: Sequence[float]) -> Optional[np.ndarray]:

    if input_frame is None or box is None:
        return None

    if len(box) != 4:
        return None

    h, w = input_frame.shape[:2]
    x1, y1, x2, y2 = map(int, box)

    x1 = max(0, min(w, x1))
    x2 = max(0, min(w, x2))
    y1 = max(0, min(h, y1))
    y2 = max(0, min(h, y2))

    if x2 <= x1 or y2 <= y1:
        return None

    return input_frame[y1:y2, x1:x2]
