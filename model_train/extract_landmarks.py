# extract_landmarks.py
import os
import csv
import cv2
import mediapipe as mp

# Download hand landmarker model if not present
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_PATH_LOCAL = "hand_landmarker.task"
if not os.path.exists(MODEL_PATH_LOCAL):
    print("Downloading MediaPipe hand landmarker model...")
    import urllib.request
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH_LOCAL)
    print("Download complete.")

# Initialize MediaPipe HandLandmarker (Tasks API)
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH_LOCAL),
    running_mode=VisionRunningMode.VIDEO,   # for video stream
    num_hands=2,                            # detect up to 2 hands
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)
hands = HandLandmarker.create_from_options(options)

# Video folder and output CSV
VIDEO_DIR = "./videos"
OUTPUT_CSV = "dataset.csv"

# Column names for CSV (21 landmarks × 4 values × 2 hands = 168 features)
landmark_names = []
for hand_idx in [1, 2]:
    for i in range(21):
        landmark_names.extend([f"h{hand_idx}_x{i}", f"h{hand_idx}_y{i}",
                               f"h{hand_idx}_z{i}", f"h{hand_idx}_v{i}"])
header = landmark_names + ["label"]

# Offset for timestamps to keep them monotonically increasing across videos
VIDEO_TIMESTAMP_OFFSET = 1_000_000_000  # ~11.5 days in ms

with open(OUTPUT_CSV, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(header)

    # Process each video, keeping track of video index for offset
    for video_index, video_file in enumerate(os.listdir(VIDEO_DIR)):
        if not video_file.endswith(".mp4"):
            continue

        label = os.path.splitext(video_file)[0]  # e.g., "hello"
        video_path = os.path.join(VIDEO_DIR, video_file)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Could not open {video_file}")
            continue

        print(f"Processing {video_file} -> label: {label}")
        frame_count = 0
        video_offset = video_index * VIDEO_TIMESTAMP_OFFSET

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Add offset to keep timestamps monotonic across videos
            timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC)) + video_offset

            # Convert BGR to RGB for MediaPipe
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            results = hands.detect_for_video(mp_image, timestamp_ms)

            # Prepare two hands data (zero padding if missing)
            hand_data = []
            if results.hand_landmarks:
                # Sort hands by x-coordinate (left to right) for consistency
                hands_list = sorted(results.hand_landmarks, key=lambda h: h[0].x)
                # Take first two detected hands
                for hand_landmarks in hands_list[:2]:
                    row_part = []
                    for lm in hand_landmarks:
                        row_part.extend([lm.x, lm.y, lm.z, lm.visibility])
                    hand_data.append(row_part)

            # Pad to exactly two hands with zeros
            while len(hand_data) < 2:
                hand_data.append([0.0] * 84)   # 21 * 4 = 84

            # Concatenate both hands
            full_row = hand_data[0] + hand_data[1]
            full_row.append(label)
            writer.writerow(full_row)
            frame_count += 1

        cap.release()
        print(f"  Extracted {frame_count} frames with hand data")

hands.close()
print(f"\nDataset saved to {OUTPUT_CSV}")