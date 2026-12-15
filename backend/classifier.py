import numpy as np
import pickle
import os
import sys
sys.path.append(os.path.dirname(__file__))

from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from dataset_loader import generate_synthetic_dataset, load_combined_dataset

def train_model(use_synthetic=True, use_mpeg7=True):

    if use_synthetic:
        print("Generating synthetic dataset (500 per class)...")
        generate_synthetic_dataset()

    print("\nLoading datasets...")
    X, y, label_map = load_combined_dataset(
        use_synthetic=use_synthetic,
        use_mpeg7=use_mpeg7
    )

    index_to_label = {v: k for k, v in label_map.items()}

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    print("\nTraining SVM (balanced)...")
    clf = SVC(
        kernel='rbf',
        probability=True,
        C=20,
        gamma='scale',
        class_weight='balanced'
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    print(f"\nOverall Accuracy: {acc*100:.2f}%")

    # Show synthetic class results
    print("\n=== Synthetic Classes ===")
    for cls in ['circle','square','triangle','star','rectangle']:
        if cls not in label_map:
            continue
        idx  = label_map[cls]
        mask = y_test == idx
        if mask.sum() == 0:
            continue
        correct = (y_pred[mask] == idx).sum()
        total   = mask.sum()
        pct     = correct / total * 100
        bar     = '█' * int(pct // 5) + '░' * (20 - int(pct // 5))
        print(f"  {cls:12s} [{bar}] {pct:.0f}%")

    print("\n=== Full Report ===")
    print(classification_report(
        y_test, y_pred,
        target_names=[index_to_label[i] for i in sorted(index_to_label)],
        zero_division=0
    ))

    model_path = os.path.join(os.path.dirname(__file__), 'model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump({
            'model':          clf,
            'scaler':         scaler,
            'label_map':      label_map,
            'index_to_label': index_to_label
        }, f)

    print(f"\nmodel.pkl saved! Total classes: {len(label_map)}")

if __name__ == '__main__':
    train_model(use_synthetic=True, use_mpeg7=True)