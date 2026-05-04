import csv
import numpy as np
from collections import Counter

# 🔥 NEW: Feature extraction (better than normalization)
def extract_features(landmarks):
    import numpy as np
    
    landmarks = np.array(landmarks).reshape(21, 2)

    # 1. Translate (make wrist origin)
    wrist = landmarks[0]
    landmarks = landmarks - wrist

    features = []

    # ---------------------------
    # 🔹 DISTANCE FEATURES (existing)
    # ---------------------------

    # distances from wrist to all points
    for i in range(1, 21):
        dist = np.linalg.norm(landmarks[i])
        features.append(dist)

    # distances between fingertips
    fingertip_ids = [4, 8, 12, 16, 20]

    for i in range(len(fingertip_ids)):
        for j in range(i + 1, len(fingertip_ids)):
            d = np.linalg.norm(
                landmarks[fingertip_ids[i]] - landmarks[fingertip_ids[j]]
            )
            features.append(d)

    # ---------------------------
    # 🔥 ANGLE FEATURES (NEW)
    # ---------------------------

    def angle(a, b, c):
        ba = a - b
        bc = c - b
        cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
        return np.arccos(np.clip(cos_angle, -1.0, 1.0))

    # index finger: 5-6-8
    features.append(angle(landmarks[5], landmarks[6], landmarks[8]))

    # middle finger: 9-10-12
    features.append(angle(landmarks[9], landmarks[10], landmarks[12]))

    # ring finger: 13-14-16
    features.append(angle(landmarks[13], landmarks[14], landmarks[16]))

    # little finger: 17-18-20
    features.append(angle(landmarks[17], landmarks[18], landmarks[20]))

    # finger direction vectors (tip - base)

    # ---------------------------
    # 🔹 NORMALIZE FEATURES (IMPORTANT)
    # ---------------------------

    # convert to numpy
    features = np.array(features)

    # split features
    distance_features = features[:-4]   # all except last 4
    angle_features = features[-4:]      # last 4 are angles

    # normalize separately
    if np.max(distance_features) > 0:
        distance_features = distance_features / np.max(distance_features)

    angle_features = angle_features / np.pi   # angles in [0,1]

    # combine again
    features = np.concatenate([distance_features, angle_features])

    return features


# 📂 Load dataset
def load_data(file):
    X = []
    y = []

    with open(file, 'r') as f:
        reader = csv.reader(f)
        for row in reader:
            raw_features = list(map(float, row[:-1]))
            features = extract_features(raw_features)
            label = row[-1]

            X.append(features)
            y.append(label)

    return np.array(X), np.array(y)


def distance(a, b):
    return 1 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6)


def predict(input_vector, X, y):
    
    # Only extract features if raw landmarks
    if len(input_vector) == 42:
        input_vector = extract_features(input_vector)

    best_distance = float('inf')
    best_label = None

    for i in range(len(X)):
        d = np.linalg.norm(input_vector - X[i])

        if d < best_distance:
            best_distance = d
            best_label = y[i]

    # confidence (inverse distance)
    confidence = 1 / (1 + best_distance)

    if confidence < 0.50:
        return "Unknown", confidence

    return best_label, confidence


# 🧪 Test
if __name__ == "__main__":
    X, y = load_data("landmarks.csv")

    # take one sample from dataset
    test_sample = X[0]

    label, conf = predict(test_sample, X, y)

    print(f"Prediction: {label}")
    print(f"Confidence: {conf:.2f}")