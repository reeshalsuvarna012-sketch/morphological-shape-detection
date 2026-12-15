# Morphological Shape Detection and Classification

Detects and classifies shapes in binary images using the **Morphological
Hit-or-Miss Transform** for pattern detection and an **SVM** classifier on
31 extracted shape features.

**Accuracy: 94.36% across 75 classes** (5 synthetic + 70 MPEG7)

## Tech Stack
Python, Flask, OpenCV, Scikit-learn, NumPy, Pillow, HTML5 Canvas, JavaScript

## Features
- Hit-or-Miss Transform: corners, line ends, isolated points
- 31 shape descriptors (Hu moments, contour, convexity, ellipse, corners)
- SVM (RBF kernel, balanced class weights)
- Web UI: draw a shape or upload an image and get instant predictions

## Project Structure
```
backend/    Flask API, feature extraction, training
frontend/   index.html, style.css, script.js
dataset/    synthetic (auto-generated) and mpeg7 (download manually)
```

## Setup

1. Clone the repo
   ```bash
   git clone https://github.com/reeshalsuvarna012-sketch/morphological-shape-detection.git
   cd morphological-shape-detection
   ```
2. Install dependencies
   ```bash
   pip install -r requirements.txt
   ```
3. Download the MPEG7 dataset from
   https://dabi.temple.edu/external/shape/MPEG7/MPEG7dataset.zip
   and extract all `.gif` files into `dataset/mpeg7/`
4. Train the model (also generates the synthetic dataset)
   ```bash
   cd backend
   python classifier.py
   ```
5. Start the server
   ```bash
   python app.py
   ```
6. Open `frontend/index.html` in your browser

## Datasets
- **MPEG7 CE-Shape-1** (Latecki, Temple University): 70 classes x 20 images
- **Synthetic**: circle, square, triangle, star, rectangle, 500 images each

## Results
| Dataset | Accuracy |
|---------|----------|
| Synthetic shapes | ~100% |
| Overall (75 classes) | 94.36% |