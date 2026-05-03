import cv2
import numpy as np
import face_recognition
import os
from datetime import datetime
import csv

# ------------------------------
# 1. LOAD & ENCODE KNOWN FACES
# ------------------------------

def load_face(image_path, name):
    img = cv2.imread(image_path)

    if img is None:
        print(f"❌ ERROR: Cannot load image: {image_path}")
        return None, None

    # Convert BGR → RGB
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Detect face
    boxes = face_recognition.face_locations(rgb)

    if len(boxes) == 0:
        print(f"❌ No face found in: {name}")
        return None, None

    enc = face_recognition.face_encodings(rgb, boxes)[0]
    print(f"✔️ Loaded: {name}")
    return enc, name


known_face_encodings = []
known_face_names = []

# Your saved images
faces_folder = r"C:\Users\Admin\Documents\Photos"
face_files = {
    "Divya": os.path.join(faces_folder, "Divya.jpg"),
    "Jyothi": os.path.join(faces_folder, "Jyothi.jpg")
}

# Load them SAFELY
for name, path in face_files.items():
    enc, nm = load_face(path, name)
    if enc is not None:      # FIXED CONDITION
        known_face_encodings.append(enc)
        known_face_names.append(name)

# ------------------------------
# 2. SETUP ATTENDANCE CSV
# ------------------------------

students = known_face_names.copy()

csv_file = open("attendance.csv", "a", newline="")
writer = csv.writer(csv_file)

# Header only once
if os.stat("attendance.csv").st_size == 0:
    writer.writerow(["Name", "Time"])

# ------------------------------
# 3. START WEBCAM
# ------------------------------

video = cv2.VideoCapture(0)

print("\n📷 Starting Attendance System...")
print("Press 'q' to quit.\n")

# ------------------------------
# 4. PROCESS EACH FRAME
# ------------------------------

while True:
    ret, frame = video.read()
    if not ret:
        print("❌ Webcam Error")
        break

    # Speed optimization
    small = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

    # Detect faces
    face_locations = face_recognition.face_locations(rgb_small)

    # Encode faces
    encodings = face_recognition.face_encodings(rgb_small, face_locations)

    for enc, loc in zip(encodings, face_locations):

        matches = face_recognition.compare_faces(known_face_encodings, enc)
        distances = face_recognition.face_distance(known_face_encodings, enc)

        name = "Unknown"

        if len(distances) > 0:
            best = np.argmin(distances)
            if matches[best]:
                name = known_face_names[best]

        # Scale box to original size
        top, right, bottom, left = loc
        top *= 4
        right *= 4
        bottom *= 4
        left *= 4

        # Draw box
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)

        # Label
        cv2.rectangle(frame, (left, bottom - 30), (right, bottom), (0, 255, 0), -1)
        cv2.putText(frame, name, (left + 5, bottom - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2)

        # Save attendance
        if name in students:
            students.remove(name)
            tm = datetime.now().strftime("%H:%M:%S")
            writer.writerow([name, tm])
            print(f"✔️ Attendance marked for {name} at {tm}")

    cv2.imshow("Face Recognition Attendance", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()
csv_file.close()

print("\n✔️ Attendance Saved Successfully!")