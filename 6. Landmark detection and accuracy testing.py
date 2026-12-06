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


                image_landmarks = []
                min_x = min(x_landmarks)
                min_y = min(y_landmarks)
                for i in range(len(x_landmarks)):
                    x_shifted = x_landmarks[i] - min_x
                    y_shifted = y_landmarks[i] - min_y
                    image_landmarks.append(x_shifted)
                    image_landmarks.append(y_shifted)
        else:
            image_landmarks = None
    return image_landmarks

# Load the model
model_dict = pickle.load(open('./model.p', 'rb'))
model = model_dict['model']

classes = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I',
           'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R',
           'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']

def accuracy_auto():
    accuracy_dict = {}
    for entry in classes:

        correctly_classified = 0
        incorrectly_classified = 0
        counter = 1

        data_dir = f"2nd_data{entry}"

        for img_path in os.listdir(data_dir):
            print(f"collecting {entry} {counter} into directory {data_dir}")
            counter += 1

            image_landmarks = landmarks(f"{data_dir}/{img_path}")
            if image_landmarks is not None:
                prediction = model.predict([np.asarray(image_landmarks)])

                if prediction == entry:
                    correctly_classified += 1
                elif prediction != entry:
                    incorrectly_classified += 1

        accuracy_ratio = correctly_classified/(correctly_classified + incorrectly_classified)
        accuracy_dict[entry] = accuracy_ratio
    return accuracy_dict

def accuracy_manual(cat):
    correctly_classified = 0
    incorrectly_classified = 0

    data_dir = f"2nd_data{cat}"

    for img_path in os.listdir(data_dir):

        image_landmarks = landmarks(f"{data_dir}/{img_path}")
        if image_landmarks is not None:
            prediction = model.predict([np.asarray(image_landmarks)])
            print(prediction)

            if prediction == cat:
                correctly_classified += 1
            elif prediction != cat:
                incorrectly_classified += 1

    accuracy_ratio = correctly_classified / (correctly_classified + incorrectly_classified)
    return accuracy_ratio

accuracy_scores = accuracy_auto()
f = open('acc.pickle', 'wb')
pickle.dump(accuracy_scores, f)
f.close()


