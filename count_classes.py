import csv
from collections import Counter

file = "landmarks.csv"

labels = []

with open(file, 'r') as f:
    reader = csv.reader(f)
    for row in reader:
        labels.append(row[-1])  # last column = label

counts = Counter(labels)

print("\n📊 Samples per class:\n")
for label, count in counts.items():
    print(f"{label}: {count}")