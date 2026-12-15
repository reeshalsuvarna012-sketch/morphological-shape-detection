from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
import pickle
import base64
import os
import sys
from io import BytesIO
from PIL import Image

sys.path.append(os.path.dirname(__file__))
from shape_detector import preprocess_image, detect_shape_pattern
from feature_extractor import extract_features

app = Flask(__name__)
CORS(app)

# Load model
model_path = os.path.join(os.path.dirname(__file__), 'model.pkl')
with open(model_path, 'rb') as f:
    saved = pickle.load(f)

model          = saved['model']
scaler         = saved['scaler']
index_to_label = saved['index_to_label']
label_map      = saved['label_map']


def decode_image(b64_str):
    """Decode base64 image from frontend canvas."""
    img_data = base64.b64decode(b64_str.split(',')[1])
    pil_img  = Image.open(BytesIO(img_data)).convert('L')
    img_arr  = np.array(pil_img)
    return cv2.resize(img_arr, (128, 128))


@app.route('/predict', methods=['POST'])
def predict():
    try:
        payload   = request.json
        img_array = decode_image(payload['image'])

        # Preprocess
        binary = preprocess_image(img_array)

        # Hit-or-miss transform
        hmt_results = detect_shape_pattern(binary)
        hmt_counts  = {k: int(np.sum(v > 0)) for k, v in hmt_results.items()}

        # Extract features
        features        = extract_features(binary)
        features_scaled = scaler.transform([features])

        # Predict
        pred_index = int(model.predict(features_scaled)[0])
        pred_proba = model.predict_proba(features_scaled)[0]

        shape_name = index_to_label[pred_index]
        confidence = float(pred_proba[pred_index]) * 100

        # Top 10 probabilities
        all_probs = {
            index_to_label[i]: round(float(p) * 100, 2)
            for i, p in enumerate(pred_proba)
        }
        top10 = dict(
            sorted(all_probs.items(), key=lambda x: x[1], reverse=True)[:10]
        )

        return jsonify({
            'shape':          shape_name,
            'confidence':     round(confidence, 2),
            'top10':          top10,
            'hmt_patterns':   hmt_counts,
            'total_classes':  len(index_to_label),
            'dataset':        'MPEG7 + Synthetic'
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/classes', methods=['GET'])
def get_classes():
    return jsonify({
        'classes': sorted(label_map.keys()),
        'total':   len(label_map)
    })


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status':        'running',
        'total_classes': len(index_to_label),
        'model':         'SVM + Morphological Features'
    })


if __name__ == '__main__':
    app.run(debug=True, port=5000)