from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
import os
from typing import Tuple, List, Optional


class ImageEnhancer:

    def __init__(self, sr_model_path: str = "models/FSRCNN_x4.pb"):

        self.sr_model = None
        self.sr_model_path = sr_model_path
        self._init_sr_model()

    def _init_sr_model(self):
        """Lazy initialization of the super-resolution model."""
        if os.path.exists(self.sr_model_path):
            try:
                self.sr_model = cv2.dnn_superres.DnnSuperResImpl_create()
                self.sr_model.readModel(self.sr_model_path)
                self.sr_model.setModel("fsrcnn", 4)
            except Exception as e:
                print(f"[WARN] Failed to load SR model from {self.sr_model_path}: {e}")
                self.sr_model = None
        else:
            print(f"[WARN] SR model not found at {self.sr_model_path}")

    def denoise(self, image: np.ndarray) -> np.ndarray:
        """Apply Fast Non-Local Means Denoising."""
        return cv2.fastNlMeansDenoisingColored(image, None, 5, 5, 7, 21)

    def super_resolution(self, image: np.ndarray) -> np.ndarray:
        """Apply super-resolution upsampling if model is available."""
        if self.sr_model is None:
            return image
        return self.sr_model.upsample(image)

    def sharpen(
        self, image: np.ndarray, amount: float = 1.5, sigma: float = 1.0
    ) -> np.ndarray:
        """Sharpen the image using unsharp masking."""
        blur = cv2.GaussianBlur(image, (0, 0), sigma)
        sharpen_image = cv2.addWeighted(image, 1 + amount, blur, -amount, 0)
        return sharpen_image

    def upscaling(self, image: np.ndarray, scale_factor: float) -> np.ndarray:
        """Resize image by a scale factor using bicubic interpolation."""
        width = int(image.shape[1] * scale_factor)
        height = int(image.shape[0] * scale_factor)
        dimensions = (width, height)
        upscaled_image = cv2.resize(image, dimensions, interpolation=cv2.INTER_CUBIC)
        return upscaled_image

    def enhance(self, image: np.ndarray) -> Tuple[np.ndarray, List[str]]:
        errors = []

        try:
            image = self.denoise(image)
        except Exception as e:
            errors.append(f"denoise: {e}")

        try:
            image = self.super_resolution(image)
        except Exception as e:
            errors.append(f"super_resolution: {e}")

        try:
            image = self.sharpen(image)
        except Exception as e:
            errors.append(f"sharpen: {e}")

        try:
            image = self.upscaling(image, 1.5)
        except Exception as e:
            errors.append(f"upscaling: {e}")

        return image, errors


def process_image(filename: str) -> str:
    input_dir = "cropped_frames"
    output_dir = "enhanced_frames"

    input_path = os.path.join(input_dir, filename)
    image = cv2.imread(input_path)

    if image is None:
        return f"[WARN] Could not load {filename}"

    enhancer = ImageEnhancer()
    enhanced_image, errors = enhancer.enhance(image)

    if errors:
        print(f"Errors enhancing {filename}: {errors}")

    name, ext = os.path.splitext(filename)
    output_path = os.path.join(output_dir, f"eh_{name}{ext}")
    cv2.imwrite(output_path, enhanced_image)
    return f"[OK] Saved {output_path}"


def main():
    input_dir = "cropped_frames"
    output_dir = "enhanced_frames"

    os.makedirs(output_dir, exist_ok=True)
    if not os.path.exists(input_dir):
        print(f"Input directory {input_dir} does not exist.")
        return

    file_list = os.listdir(input_dir)

    with ProcessPoolExecutor() as executor:
        for message in executor.map(process_image, file_list):
            print(message)


if __name__ == "__main__":
    main()
