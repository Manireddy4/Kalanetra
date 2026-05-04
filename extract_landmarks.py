import os
import cv2
import mediapipe as mp
import csv
import urllib.request
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# MediaPipe setup
model_path = 'hand_landmarker.task'
if not os.path.exists(model_path):
    print("Downloading hand landmarker model...")
    urllib.request.urlretrieve('https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task', model_path)

base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
landmarker = vision.HandLandmarker.create_from_options(options)

dataset_path = "hand signs"
output_file = "landmarks.csv"

data = []

for class_name in os.listdir(dataset_path):
    class_path = os.path.join(dataset_path, class_name)

    if not os.path.isdir(class_path):
        continue

    for img_name in os.listdir(class_path):
        img_path = os.path.join(class_path, img_name)

        image = cv2.imread(img_path)
        if image is None:
            continue

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        results = landmarker.detect(mp_image)

        if results.hand_landmarks:
            for hand_landmarks in results.hand_landmarks:
                row = []

                for lm in hand_landmarks:
                    row.append(lm.x)
                    row.append(lm.y)

                row.append(class_name)  # label
                data.append(row)

        else:
            print(f"Skipped (no hand): {img_path}")

# save to CSV
with open(output_file, mode='w', newline='') as f:
    writer = csv.writer(f)
    writer.writerows(data)

landmarker.close()

print("Landmarks saved successfully ✅")