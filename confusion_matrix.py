import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from classifier import load_data, predict

# load data
X_train, y_train = load_data("train.csv")
X_val, y_val = load_data("val.csv")

y_true = []
y_pred = []

for i in range(len(X_val)):
    pred, conf = predict(X_val[i], X_train, y_train)

    # optional: skip unknown
    if pred == "Unknown":
        continue

    y_true.append(y_val[i])
    y_pred.append(pred)

# unique labels (sorted)
labels = sorted(list(set(y_true + y_pred)))

# compute confusion matrix
cm = confusion_matrix(y_true, y_pred, labels=labels)

# plot
plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=labels, yticklabels=labels)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Mudra Recognition")

plt.xticks(rotation=45)
plt.yticks(rotation=0)

plt.tight_layout()
plt.show()