import cv2
import numpy as np

def preprocess_image(img_array):
    if len(img_array.shape) == 3:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(img_array, 127, 255, cv2.THRESH_BINARY)
    return binary

def hit_or_miss_transform(binary_img, kernel_hit, kernel_miss):
    erode_fg = cv2.erode(binary_img, kernel_hit)
    erode_bg = cv2.erode(cv2.bitwise_not(binary_img), kernel_miss)
    return cv2.bitwise_and(erode_fg, erode_bg)

def detect_shape_pattern(binary_img):
    results = {}

    k_hit  = np.array([[0,0,0],[0,1,0],[0,0,0]], dtype=np.uint8)
    k_miss = np.array([[1,1,1],[1,0,1],[1,1,1]], dtype=np.uint8)
    results['isolated'] = hit_or_miss_transform(binary_img, k_hit, k_miss)

    k_hit  = np.array([[0,0,0],[0,1,1],[0,1,0]], dtype=np.uint8)
    k_miss = np.array([[1,1,0],[1,0,0],[0,0,0]], dtype=np.uint8)
    results['corner_tl'] = hit_or_miss_transform(binary_img, k_hit, k_miss)

    k_hit  = np.array([[0,0,0],[1,1,0],[0,1,0]], dtype=np.uint8)
    k_miss = np.array([[0,1,1],[0,0,1],[0,0,0]], dtype=np.uint8)
    results['corner_tr'] = hit_or_miss_transform(binary_img, k_hit, k_miss)

    k_hit  = np.array([[0,1,0],[0,1,0],[0,0,0]], dtype=np.uint8)
    k_miss = np.array([[1,0,1],[1,0,1],[0,1,0]], dtype=np.uint8)
    results['end_n'] = hit_or_miss_transform(binary_img, k_hit, k_miss)

    return results

def get_hmt_feature_count(binary_img):
    patterns = detect_shape_pattern(binary_img)
    return [int(np.sum(v > 0)) for v in patterns.values()]