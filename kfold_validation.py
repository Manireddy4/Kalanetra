import numpy as np
from classifier import load_data, predict

# 🔁 number of folds
K = 5

# load full dataset
X, y = load_data("landmarks.csv")

# shuffle data
indices = np.arange(len(X))
np.random.shuffle(indices)

X = X[indices]
y = y[indices]

# split into K folds
folds = np.array_split(np.arange(len(X)), K)

accuracies = []

for i in range(K):
    print(f"\n🔁 Fold {i+1}/{K}")

    # validation fold
    val_idx = folds[i]

    # training folds
    train_idx = np.concatenate([folds[j] for j in range(K) if j != i])

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    correct = 0
    total = len(X_val)
    unknown = 0

    for j in range(total):
        pred, conf = predict(X_val[j], X_train, y_train)

        if pred == "Unknown":
            unknown += 1
            continue

        if pred == y_val[j]:
            correct += 1

    # avoid division by zero
    effective_total = total - unknown if total - unknown > 0 else total
    accuracy = correct / effective_total

    print(f"Accuracy: {accuracy:.2f}")
    print(f"Unknown: {unknown}/{total}")

    accuracies.append(accuracy)

# final result
print("\n📊 Final Results")
print(f"Mean Accuracy: {np.mean(accuracies):.2f}")
print(f"Std Dev: {np.std(accuracies):.2f}")