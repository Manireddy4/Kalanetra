import cv2
import mediapipe as mp
import numpy as np
import os
import urllib.request
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from classifier import predict, extract_features, load_data

# load trained data
X, y = load_data("train.csv")

# MediaPipe setup
model_path = 'hand_landmarker.task'
if not os.path.exists(model_path):
    print("Downloading hand landmarker model...")
    urllib.request.urlretrieve('https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task', model_path)

base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1, min_hand_detection_confidence=0.7, min_hand_presence_confidence=0.7, min_tracking_confidence=0.7)
landmarker = vision.HandLandmarker.create_from_options(options)

# webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # flip for natural interaction
    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_image)

    label = "No Hand"
    confidence = 0

    if result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:

            # extract landmarks
            h, w, _ = frame.shape
            landmarks = []

            for lm in hand_landmarks:
                landmarks.append(lm.x)
                landmarks.append(lm.y)

            # predict
            pred, conf = predict(landmarks, X, y)

            label = pred
            confidence = conf

    # display result
    cv2.putText(frame, f"{label}", (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.putText(frame, f"Conf: {confidence:.2f}", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

    cv2.imshow("Mohiniyattam Mudra Recognition", frame)

    # press q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

landmarker.close()
cap.release()
cv2.destroyAllWindows()