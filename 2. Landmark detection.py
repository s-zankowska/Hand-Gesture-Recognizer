import mediapipe as mp
import os
import pickle
import cv2
import numpy as np
import matplotlib.pyplot as plt

model_path = 'hand_landmarker.task'
# Initialize the Hand Landmarker
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.7
    )
# 1. Define a function that reads the landmarks from hand images using mediapipe
def landmarks(imagename):

    # Load the image
    image = cv2.imread(str(imagename))
    if image is None:
        print("Error: Image not found!")
        exit()

    # Convert to RGB (MediaPipe expects RGB)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Create MediaPipe Image
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

    with HandLandmarker.create_from_options(options) as landmarker:
        detection_result = landmarker.detect(mp_image)
        if detection_result.hand_landmarks:
            for hand_landmarks in detection_result.hand_landmarks:
                x_landmarks = []
                y_landmarks = []
                for landmark in hand_landmarks:
                    x = landmark.x
                    y = landmark.y
                    x_landmarks.append(x)
                    y_landmarks.append(y)

                x_shifted = []
                y_shifted = []
                min_x = min(x_landmarks)
                min_y = min(y_landmarks)
                for i in range(len(x_landmarks)):
                    x_shifted.append(x_landmarks[i] - min_x)
                    y_shifted.append(y_landmarks[i] - min_y)
                image_landmarks = [x_shifted, y_shifted]
        else:
            image_landmarks = None
    return image_landmarks


# 2. Create the numerical dataset out of collected images using the previously defined function
data = []
labels = []

classes = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I',
           'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R',
           'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']

for entry in classes:
    data_dir = f"data{entry}"

    x_shifted = []
    y_shifted = []

    for img_path in os.listdir(data_dir):
        print(f"Adding {data_dir}/{img_path}")

        image_data = landmarks(f"{data_dir}/{img_path}")

        if image_data is not None:
            image_data_x = image_data[0]
            image_data_y = image_data[1]

            image_data_xy = []
            for i in range(len(image_data_x)):
                image_data_xy.append(image_data_x[i])
                image_data_xy.append(image_data_y[i])

            data.append(image_data_xy)
            labels.append(entry)

data_array = np.array(data)

f = open('data.pickle', 'wb')
pickle.dump({'data': data, 'labels': labels}, f)
f.close()


