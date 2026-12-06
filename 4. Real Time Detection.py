import pickle
import cv2
import mediapipe as mp
import numpy as np

# Load the model
model_dict = pickle.load(open('./model.p', 'rb'))
model = model_dict['model']

# Initialize MediaPipe Hand Landmarker
model_path = 'hand_landmarker.task'
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode
Hands = mp.tasks.vision.HandLandmarksConnections
Drawing = mp.tasks.vision.drawing_utils
DrawingStyles = mp.tasks.vision.drawing_styles

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.7
)

def test_model():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    with HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame.")
                break

            cv2.imshow('Camera', frame)

            # Press 's' to start processing
            if cv2.waitKey(1) == ord('s'):
                break

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame.")
                break

            cv2.imshow('Camera', frame)

            # Convert to RGB (MediaPipe expects RGB)
            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

            # Detect hand landmarks
            detection_result = landmarker.detect(mp_image)



            if detection_result.hand_landmarks:
                for hand_landmarks in detection_result.hand_landmarks:

                    Drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        Hands.HAND_CONNECTIONS,
                        DrawingStyles.get_default_hand_landmarks_style(),
                        DrawingStyles.get_default_hand_connections_style()
                    )

                    x_landmarks = []
                    y_landmarks = []
                    for landmark in hand_landmarks:
                        x_landmarks.append(landmark.x)
                        y_landmarks.append(landmark.y)

                    min_x = min(x_landmarks)
                    min_y = min(y_landmarks)
                    image_data = []
                    for i in range(len(x_landmarks)):
                        x_shifted = (x_landmarks[i] - min_x)
                        y_shifted = (y_landmarks[i] - min_y)
                        image_data.append(x_shifted)
                        image_data.append(y_shifted)

                    x1 = int(min(x_landmarks) * frame.shape[1]) - 10
                    y1 = int(min(y_landmarks) * frame.shape[0]) - 10
                    x2 = int(max(x_landmarks) * frame.shape[1]) + 10
                    y2 = int(max(y_landmarks) * frame.shape[0]) + 10

                    prediction = model.predict([np.asarray(image_data)])
                    predicted_character = str(prediction[0])

                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 4)
                    cv2.putText(frame, predicted_character, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 255), 3, cv2.LINE_AA)

            cv2.imshow('Camera', frame)

            # Press 'q' to quit
            if cv2.waitKey(1) == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

test_model()
