import cv2
import face_recognition
import numpy as np
from PIL import Image
import os

# --- Load known faces ---
known_dir = "known"
known_encodings = []
known_names = []

for filename in os.listdir(known_dir):
    if filename.lower().endswith((".jpg", ".jpeg", ".png")):
        path = os.path.join(known_dir, filename)
        try:
            # Convert image to RGB 8-bits
            img = Image.open(path).convert("RGB")
            img_array = np.array(img, dtype=np.uint8)

            encs = face_recognition.face_encodings(img_array)
            if encs:
                known_encodings.append(encs[0])
                known_names.append(os.path.splitext(filename)[0])
            else:
                print(f"No face found in {filename}, skipping")
        except Exception as e:
            print(f"Error loading {filename}: {e}")

print("Known faces loaded:", known_names)

# --- Open webcam ---
video_capture = cv2.VideoCapture(0)
if not video_capture.isOpened():
    raise Exception("Could not open webcam")

while True:
    ret, frame = video_capture.read()
    if not ret:
        break

    # Convert webcam frame to RGB 8-bit
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb_frame = np.array(rgb_frame, dtype=np.uint8)
    # Detect faces
    face_locations = face_recognition.face_locations(rgb_frame)
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

    # Compare with known faces
    for encoding, (top, right, bottom, left) in zip(face_encodings, face_locations):
        matches = face_recognition.compare_faces(known_encodings, encoding)
        name = "Unknown"
        if True in matches:
            first_match_index = matches.index(True)
            name = known_names[first_match_index]

        # Draw rectangle and label
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(frame, name, (left, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # Show video
    cv2.imshow("Face Recognition", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video_capture.release()
cv2.destroyAllWindows()
