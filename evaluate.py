import numpy as np
from classifier import load_data, predict

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
X_train, y_train = load_data("train.csv")
X_val, y_val = load_data("val.csv")

y_pred = []
confidences = []

# Predictions
for i in range(len(X_val)):
    pred, conf = predict(X_val[i], X_train, y_train)
    
    y_pred.append(pred)
    confidences.append(conf)

# Convert to numpy
y_val = np.array(y_val)
y_pred = np.array(y_pred)

# -----------------------------
# 📊 METRICS
# -----------------------------

accuracy = accuracy_score(y_val, y_pred)
precision = precision_score(y_val, y_pred, average='weighted', zero_division=0)
recall = recall_score(y_val, y_pred, average='weighted', zero_division=0)
f1 = f1_score(y_val, y_pred, average='weighted', zero_division=0)

print("\n📊 Evaluation Metrics:")
print(f"Accuracy : {accuracy:.2f}")
print(f"Precision: {precision:.2f}")
print(f"Recall   : {recall:.2f}")
print(f"F1 Score : {f1:.2f}")
