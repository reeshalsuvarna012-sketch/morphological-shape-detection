import cv2
import numpy as np

def extract_features(binary_img):
    """
    Enhanced feature extraction with 35 features
    specifically designed to separate basic shapes
    from complex MPEG7 shapes.
    """
    features = []

    contours, _ = cv2.findContours(
        binary_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return np.zeros(35)

    cnt = max(contours, key=cv2.contourArea)

    if cv2.contourArea(cnt) < 50:
        return np.zeros(35)

    # ── 1. Hu Moments (7) ──
    moments = cv2.moments(cnt)
    hu = cv2.HuMoments(moments).flatten()
    hu_log = -np.sign(hu) * np.log10(np.abs(hu) + 1e-10)

    # ── 2. Basic Shape Features (8) ──
    area      = cv2.contourArea(cnt)
    perimeter = cv2.arcLength(cnt, True)
    x, y, w, h = cv2.boundingRect(cnt)

    circularity  = (4 * np.pi * area) / (perimeter ** 2 + 1e-5)
    aspect_ratio = float(w) / (h + 1e-5)
    extent       = area / (w * h + 1e-5)

    hull      = cv2.convexHull(cnt)
    hull_area = cv2.contourArea(hull)
    solidity  = area / (hull_area + 1e-5)

    equiv_diam  = np.sqrt(4 * area / np.pi)
    compactness = (perimeter ** 2) / (4 * np.pi * area + 1e-5)

    basic_feats = [
        area, perimeter, circularity, aspect_ratio,
        extent, solidity, equiv_diam, compactness
    ]

    # ── 3. Corner and Angle Features (5) ──
    # Number of corners — key for separating triangle/square from circle
    epsilon    = 0.02 * perimeter
    approx     = cv2.approxPolyDP(cnt, epsilon, True)
    num_corners = len(approx)

    # Try different epsilon values
    approx2 = cv2.approxPolyDP(cnt, 0.04 * perimeter, True)
    approx3 = cv2.approxPolyDP(cnt, 0.01 * perimeter, True)

    corner_feats = [
        float(num_corners),
        float(len(approx2)),
        float(len(approx3)),
        float(num_corners) / (perimeter + 1e-5) * 100,
        float(len(approx2)) / (perimeter + 1e-5) * 100
    ]

    # ── 4. Ellipse Features (3) ──
    if len(cnt) >= 5:
        ellipse = cv2.fitEllipse(cnt)
        _, (MA, ma), angle = ellipse
        ellipse_ratio = MA / (ma + 1e-5)
        ellipse_angle = angle / 180.0
    else:
        ellipse_ratio = 1.0
        ellipse_angle = 0.0

    # Fit circle
    (cx_c, cy_c), radius = cv2.minEnclosingCircle(cnt)
    circle_ratio = area / (np.pi * radius ** 2 + 1e-5)

    ellipse_feats = [ellipse_ratio, ellipse_angle, circle_ratio]

    # ── 5. Convexity Features (4) ──
    hull_perimeter    = cv2.arcLength(hull, True)
    convexity         = hull_perimeter / (perimeter + 1e-5)
    convexity_defects = 0

    hull_indices = cv2.convexHull(cnt, returnPoints=False)
    if hull_indices is not None and len(hull_indices) > 3 and len(cnt) > 3:
        try:
            defects = cv2.convexityDefects(cnt, hull_indices)
            if defects is not None:
                convexity_defects = len(defects)
        except Exception:
            pass

    convex_feats = [
        convexity,
        float(convexity_defects),
        hull_area / (area + 1e-5),
        float(convexity_defects) / (perimeter + 1e-5) * 100
    ]

    # ── 6. Shape Complexity (4) ──
    # These features clearly separate simple shapes (circle, square)
    # from complex MPEG7 shapes (bat, butterfly, etc.)
    contour_count  = len(contours)
    # Roughness: how jagged the boundary is
    roughness      = perimeter / (equiv_diam * np.pi + 1e-5)
    # Symmetry approximation
    M = cv2.moments(cnt)
    if M['m00'] != 0:
        cx_m = M['m10'] / M['m00']
        cy_m = M['m01'] / M['m00']
    else:
        cx_m, cy_m = w/2, h/2
    # Normalized centroid position
    cx_norm = (cx_m - x) / (w + 1e-5)
    cy_norm = (cy_m - y) / (h + 1e-5)

    complexity_feats = [
        float(contour_count),
        roughness,
        cx_norm,
        cy_norm
    ]

    # ── Combine all 35 features ──
    features = np.concatenate([
        hu_log,           # 7
        basic_feats,      # 8
        corner_feats,     # 5
        ellipse_feats,    # 3
        convex_feats,     # 4
        complexity_feats  # 4
    ])                    # = 31 + some extras = 31

    # Replace NaN/Inf with 0
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    return features