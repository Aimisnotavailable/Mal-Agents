import cv2
import mediapipe as mp
import joblib
import numpy as np
import urllib.request
import os

# ------------------------------------------------------------
# Download hand landmarker model if not present
# ------------------------------------------------------------
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_PATH = "hand_landmarker.task"
if not os.path.exists(MODEL_PATH):
    print("Downloading MediaPipe hand landmarker model...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Download complete.")

# ------------------------------------------------------------
# Load your trained model and label encoder
# ------------------------------------------------------------
model = joblib.load("model.pkl")
le = joblib.load("label_encoder.pkl")

# ------------------------------------------------------------
# Initialize MediaPipe HandLandmarker (Tasks API)
# ------------------------------------------------------------
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.VIDEO,   # for video stream
    num_hands=2,                            # detect up to 2 hands
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)
detector = HandLandmarker.create_from_options(options)

# ------------------------------------------------------------
# Helper: draw landmarks manually (since tasks doesn't include drawing)
# ------------------------------------------------------------
def draw_landmarks(frame, landmarks, connections, color=(0,255,0), thickness=2):
    h, w, _ = frame.shape
    points = {}
    for idx, lm in enumerate(landmarks):
        x, y = int(lm.x * w), int(lm.y * h)
        points[idx] = (x, y)
        cv2.circle(frame, (x, y), 4, color, -1)
    for connection in connections:
        start, end = connection
        if start in points and end in points:
            cv2.line(frame, points[start], points[end], color, thickness)

# Hand landmark connections (same as mp.solutions.hands.HAND_CONNECTIONS)
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),        # thumb
    (0,5),(5,6),(6,7),(7,8),        # index
    (0,9),(9,10),(10,11),(11,12),   # middle
    (0,13),(13,14),(14,15),(15,16), # ring
    (0,17),(17,18),(18,19),(19,20), # pinky
    (5,9),(9,13),(13,17)            # palm
]

# ------------------------------------------------------------
# Webcam capture loop
# ------------------------------------------------------------
cap = cv2.VideoCapture(0)
print("Press 'q' to quit.")
frame_timestamp_ms = 0  # timestamp for video mode (increment each frame)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Mirror view
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Convert to MediaPipe Image
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    # Detect hands
    detection_result = detector.detect_for_video(mp_image, frame_timestamp_ms)
    frame_timestamp_ms += 1

    # Prepare feature vector (up to 2 hands, 21 landmarks × 4 values each)
    hand_data = []
    
    if detection_result.hand_landmarks:
        # Sort hands by x-coordinate of wrist (landmark 0)
        hands_with_landmarks = list(detection_result.hand_landmarks)
        # Sort left to right
        hands_with_landmarks.sort(key=lambda h: h[0].x)
        
        # Draw all detected hands
        for hand_landmarks in hands_with_landmarks:
            draw_landmarks(frame, hand_landmarks, HAND_CONNECTIONS)
        
        # Extract features for first two hands
        for hand_landmarks in hands_with_landmarks[:2]:
            row = []
            for lm in hand_landmarks:
                row.extend([lm.x, lm.y, lm.z, 1.0])   # visibility not provided by Tasks, set to 1.0
            hand_data.append(row)
    
    # Pad to exactly two hands (84 zeros per missing hand)
    while len(hand_data) < 2:
        hand_data.append([0.0] * 84)   # 21*4 = 84
    
    # Concatenate both hands → feature vector of length 168
    X = np.array([hand_data[0] + hand_data[1]])  # shape (1, 168)
    pred_encoded = model.predict(X)[0]
    prediction_text = le.inverse_transform([pred_encoded])[0]
    
    # Display prediction on frame
    cv2.putText(frame, f"Sign: {prediction_text}", (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
    
    cv2.imshow("ASL Recognition (2 Hands)", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
detector.close()   # clean up