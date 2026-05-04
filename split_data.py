import csv
import random
from collections import defaultdict

input_file = "landmarks.csv"

# store data per class
class_data = defaultdict(list)

with open(input_file, 'r') as f:
    reader = csv.reader(f)
    for row in reader:
        label = row[-1]
        class_data[label].append(row)

train_data = []
val_data = []

# split per class (VERY IMPORTANT)
for label, rows in class_data.items():
    random.shuffle(rows)

    split_idx = int(0.7 * len(rows))  # ✅ 30% train, 70% val

    train_data.extend(rows[:split_idx])
    val_data.extend(rows[split_idx:])

# save files
with open("train.csv", "w", newline='') as f:
    writer = csv.writer(f)
    writer.writerows(train_data)

with open("val.csv", "w", newline='') as f:
    writer = csv.writer(f)
    writer.writerows(val_data)

print("Train & Validation split done ✅")