import cv2
import numpy as np


def _to_uint8_bgr(image):
    if image is None:
        raise ValueError("enhance_image received None")

    if image.dtype == np.uint8:
        return image.copy()

    return np.clip(image, 0, 255).astype(np.uint8)


def white_balance(image, strength=0.5):
    result = image.astype(np.float32)

    avg_b = np.mean(result[:, :, 0])
    avg_g = np.mean(result[:, :, 1])
    avg_r = np.mean(result[:, :, 2])
    avg_gray = (avg_b + avg_g + avg_r) / 3

    balanced = result.copy()
    balanced[:, :, 0] *= avg_gray / (avg_b + 1e-6)
    balanced[:, :, 1] *= avg_gray / (avg_g + 1e-6)
    balanced[:, :, 2] *= avg_gray / (avg_r + 1e-6)

    result = cv2.addWeighted(result, 1.0 - strength, balanced, strength, 0)
    return np.clip(result, 0, 255).astype(np.uint8)


def reduce_green_cast(image):
    result = image.astype(np.float32)
    b_mean, g_mean, r_mean = cv2.mean(result)[:3]
    rb_mean = (r_mean + b_mean) / 2.0

    if g_mean > rb_mean * 1.08:
        green_scale = np.clip(rb_mean / (g_mean + 1e-6), 0.82, 1.0)
        result[:, :, 1] *= green_scale
        result[:, :, 0] *= 1.03
        result[:, :, 2] *= 1.04

    return np.clip(result, 0, 255).astype(np.uint8)


def clahe_enhance(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=4.0,
        tileGridSize=(8, 8)
    )

    l_channel = clahe.apply(l_channel)

    merged = cv2.merge((l_channel, a_channel, b_channel))
    result = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    return result


def gamma_correction(image, gamma=0.82):
    table = np.array([
        ((i / 255.0) ** gamma) * 255
        for i in range(256)
    ]).astype("uint8")

    result = cv2.LUT(image, table)
    return result


def stretch_luminance(image, blend=0.35):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    low, high = np.percentile(l_channel, (1, 99))
    stretched = (l_channel.astype(np.float32) - low) * 255.0 / (high - low + 1e-6)
    stretched = np.clip(stretched, 0, 255).astype(np.uint8)
    l_channel = cv2.addWeighted(l_channel, 1.0 - blend, stretched, blend, 0)

    merged = cv2.merge((l_channel, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def sharpen_image(image, amount=0.45, radius=1.1):
    blurred = cv2.GaussianBlur(image, (0, 0), radius)
    return cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0)


def enhance_image(image):
    image = _to_uint8_bgr(image)
    image = white_balance(image)
    image = reduce_green_cast(image)
    image = clahe_enhance(image)
    image = stretch_luminance(image)
    image = gamma_correction(image, gamma=0.82)
    image = sharpen_image(image)
    return np.clip(image, 0, 255).astype(np.uint8)


def calculate_image_quality(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))

    return {
        "brightness": brightness,
        "contrast": contrast
    }
