import cv2
import numpy as np
import os
import sys
import shutil
sys.path.append(os.path.dirname(__file__))
from feature_extractor import extract_features

BASE_DIR      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYNTHETIC_DIR = os.path.join(BASE_DIR, 'dataset', 'synthetic')
MPEG7_DIR     = os.path.join(BASE_DIR, 'dataset', 'mpeg7')

SYNTHETIC_CLASSES = ['circle', 'square', 'triangle', 'star', 'rectangle']

def generate_synthetic_dataset(save_dir=None, n_per_class=500):
    if save_dir is None:
        save_dir = SYNTHETIC_DIR

    # Always regenerate fresh
    if os.path.exists(save_dir):
        shutil.rmtree(save_dir)
    os.makedirs(save_dir, exist_ok=True)

    for cls in SYNTHETIC_CLASSES:
        cls_dir = os.path.join(save_dir, cls)
        os.makedirs(cls_dir, exist_ok=True)

        for i in range(n_per_class):
            img = np.zeros((128, 128), dtype=np.uint8)
            cx  = 64 + np.random.randint(-8, 8)
            cy  = 64 + np.random.randint(-8, 8)

            if cls == 'circle':
                r = np.random.randint(28, 50)
                cv2.circle(img, (cx, cy), r, 255, -1)

            elif cls == 'square':
                s = np.random.randint(28, 52)
                cv2.rectangle(img, (cx-s, cy-s), (cx+s, cy+s), 255, -1)

            elif cls == 'rectangle':
                w = np.random.randint(45, 60)
                h = np.random.randint(18, 34)
                cv2.rectangle(img, (cx-w, cy-h), (cx+w, cy+h), 255, -1)

            elif cls == 'triangle':
                style = i % 6
                if style == 0:
                    pts = np.array([[cx, cy-48],[cx-44, cy+36],[cx+44, cy+36]])
                elif style == 1:
                    pts = np.array([[cx, cy-44],[cx-50, cy+38],[cx+50, cy+38]])
                elif style == 2:
                    pts = np.array([[cx, cy-52],[cx-32, cy+40],[cx+32, cy+40]])
                elif style == 3:
                    pts = np.array([[cx-8, cy-46],[cx-48, cy+38],[cx+38, cy+38]])
                elif style == 4:
                    pts = np.array([[cx+8, cy-46],[cx-38, cy+38],[cx+48, cy+38]])
                else:
                    pts = np.array([[cx, cy-50],[cx-55, cy+42],[cx+55, cy+42]])
                cv2.fillPoly(img, [pts.astype(np.int32)], 255)

            elif cls == 'star':
                angles = np.linspace(0, 2*np.pi, 11)[:-1]
                outer  = np.random.randint(32, 44)
                inner  = np.random.randint(12, 18)
                r_vals = [outer if j%2==0 else inner for j in range(10)]
                rot    = np.random.uniform(0, np.pi/5)
                pts    = np.array([
                    [int(cx + r*np.sin(a+rot)), int(cy - r*np.cos(a+rot))]
                    for r, a in zip(r_vals, angles)
                ])
                cv2.fillPoly(img, [pts], 255)

            cv2.imwrite(os.path.join(cls_dir, f'{cls}_{i:04d}.png'), img)

    print(f"  Synthetic generated: {len(SYNTHETIC_CLASSES)} x {n_per_class} images")


def load_synthetic_dataset(data_dir=None):
    if data_dir is None:
        data_dir = SYNTHETIC_DIR

    X, y, label_map = [], [], {}
    label_counter = 0

    if not os.path.exists(data_dir):
        print(f"  [WARN] Not found: {data_dir}")
        return np.array([]), np.array([]), {}

    class_folders = sorted([
        f for f in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, f))
    ])

    for cls in class_folders:
        label_map[cls] = label_counter
        cls_dir = os.path.join(data_dir, cls)
        count = 0
        for fname in sorted(os.listdir(cls_dir)):
            if not fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue
            img = cv2.imread(os.path.join(cls_dir, fname), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, (128, 128))
            _, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
            feats = extract_features(binary)
            X.append(feats)
            y.append(label_counter)
            count += 1
        print(f"    {cls}: {count} images")
        label_counter += 1

    print(f"  Synthetic loaded: {len(X)} samples, {len(label_map)} classes")
    return np.array(X), np.array(y), label_map


def load_mpeg7_dataset(data_dir=None, offset=0):
    if data_dir is None:
        data_dir = MPEG7_DIR

    print(f"  [DEBUG] MPEG7 path   : {data_dir}")
    print(f"  [DEBUG] Folder exists: {os.path.exists(data_dir)}")

    X, y, label_map = [], [], {}
    label_counter = offset

    if not os.path.exists(data_dir):
        print(f"  [WARN] Not found: {data_dir}")
        return np.array([]), np.array([]), {}

    files = sorted([f for f in os.listdir(data_dir) if f.lower().endswith('.gif')])
    print(f"  [DEBUG] GIF files: {len(files)}")

    for fname in files:
        name_part  = fname.lower().replace('.gif', '')
        parts      = name_part.split('-')
        class_name = '-'.join(parts[:-1])
        if not class_name:
            continue

        if class_name not in label_map:
            label_map[class_name] = label_counter
            label_counter += 1

        img = cv2.imread(os.path.join(data_dir, fname), cv2.IMREAD_GRAYSCALE)
        if img is None:
            try:
                from PIL import Image as PILImage
                pil = PILImage.open(os.path.join(data_dir, fname)).convert('L')
                img = np.array(pil)
            except Exception:
                continue

        img = cv2.resize(img, (128, 128))
        _, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
        feats = extract_features(binary)
        X.append(feats)
        y.append(label_map[class_name])

    print(f"  MPEG7 loaded: {len(X)} samples, {len(label_map)} classes")
    return np.array(X), np.array(y), label_map


def load_combined_dataset(
    synthetic_dir=None, mpeg7_dir=None,
    use_synthetic=True, use_mpeg7=True
):
    if synthetic_dir is None: synthetic_dir = SYNTHETIC_DIR
    if mpeg7_dir     is None: mpeg7_dir     = MPEG7_DIR

    all_X, all_y       = [], []
    combined_label_map = {}

    if use_synthetic:
        print("[1/2] Loading synthetic dataset...")
        X_s, y_s, lmap_s = load_synthetic_dataset(synthetic_dir)
        if len(X_s) > 0:
            combined_label_map.update(lmap_s)
            all_X.append(X_s)
            all_y.append(y_s)

    if use_mpeg7:
        print("[2/2] Loading MPEG7 dataset...")
        offset = max(combined_label_map.values()) + 1 if combined_label_map else 0
        X_m, y_m, lmap_m = load_mpeg7_dataset(mpeg7_dir, offset=offset)
        if len(X_m) > 0:
            combined_label_map.update(lmap_m)
            all_X.append(X_m)
            all_y.append(y_m)

    if not all_X:
        raise ValueError("No data loaded.")

    X_combined = np.vstack(all_X)
    y_combined  = np.concatenate(all_y)
    print(f"\nCombined: {len(X_combined)} samples, {len(combined_label_map)} classes")
    return X_combined, y_combined, combined_label_map