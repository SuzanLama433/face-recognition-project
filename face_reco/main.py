import cv2
import face_recognition
import os
import numpy as np
from datetime import datetime

# Folder for saved faces
FACE_DIR = "faces"
if not os.path.exists(FACE_DIR):
    os.makedirs(FACE_DIR)

# Attendance file
ATTENDANCE_FILE = "attendance.csv"

# ------------------------------
#   SAVE NEW USER FACE
# ------------------------------
def register_new_face():
    cam = cv2.VideoCapture(0)
    print("Camera opened. Please look directly at the camera.")

    name = input("Enter your name: ").strip()
    file_path = f"{FACE_DIR}/{name}.jpg"

    while True:
        ret, frame = cam.read()
        cv2.imshow("Capture - Press C to Save", frame)

        if cv2.waitKey(1) & 0xFF == ord('c'):
            cv2.imwrite(file_path, frame)
            print(f"Saved face as {file_path}")
            break

    cam.release()
    cv2.destroyAllWindows()


# ------------------------------
#   LOAD ALL SAVED FACES
# ------------------------------
def load_known_faces():
    known_encodings = []
    known_names = []

    for file in os.listdir(FACE_DIR):
        if file.endswith(".jpg") or file.endswith(".png"):
            img = face_recognition.load_image_file(f"{FACE_DIR}/{file}")
            img = img[:, :, :3]  # force RGB
            encoding = face_recognition.face_encodings(img)

            if len(encoding) > 0:
                known_encodings.append(encoding[0])
                known_names.append(os.path.splitext(file)[0])

    return known_encodings, known_names


# ------------------------------
#   MARK ATTENDANCE
# ------------------------------
def mark_attendance(name):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open(ATTENDANCE_FILE, "a") as f:
        f.write(f"{name},{now}\n")

    print(f"Attendance marked for {name}")


# ------------------------------
#   FACE RECOGNITION ATTENDANCE
# ------------------------------
def take_attendance():
    known_encodings, known_names = load_known_faces()

    print("Loaded faces:", known_names)

    cam = cv2.VideoCapture(0)

    while True:
        ret, frame = cam.read()

        # Convert to RGB 8-bit
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb = np.array(rgb, dtype=np.uint8)

        # Detect faces
        locations = face_recognition.face_locations(rgb)
        encodings = face_recognition.face_encodings(rgb, locations)

        # Match each face
        for encode, loc in zip(encodings, locations):
            matches = face_recognition.compare_faces(known_encodings, encode)
            name = "Unknown"

            if True in matches:
                idx = matches.index(True)
                name = known_names[idx]
                mark_attendance(name)

            # Draw rectangle
            top, right, bottom, left = loc
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.putText(frame, name, (left, top - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        cv2.imshow("Attendance System", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()


# ------------------------------
#   MAIN MENU
# ------------------------------
while True:
    print("\n1. Register New Face")
    print("2. Take Attendance")
    print("3. Exit")

    choice = input("Choose option: ")

    if choice == "1":
        register_new_face()

    elif choice == "2":
        take_attendance()

    elif choice == "3":
        break

    else:
        print("Invalid option, try again.")
