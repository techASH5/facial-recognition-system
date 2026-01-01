import cv2
import face_recognition
import pickle
import os
import numpy as np
import time

DATA_FILE = "face_data.pkl"

# Load existing data
def load_data():
    if os.path.exists(DATA_FILE):
        try:
            with open(DATA_FILE, "rb") as f:
                return pickle.load(f)
        except (EOFError, pickle.UnpicklingError):
            return [], []
    return [], []

known_encodings, known_names = load_data()

# Global States
camera_on = True
video = cv2.VideoCapture(0)
enroll_mode = False
new_face_encoding = None
input_name = ""

# UI Constants
STOP_BTN = (520, 20, 100, 35)  # Professional top-right position
PRIMARY_COLOR = (45, 45, 45)   # Charcoal
ACCENT_GREEN = (0, 215, 135)
ACCENT_RED = (80, 80, 255)
UI_WHITE = (245, 245, 245)

def draw_overlay(img, alpha=0.6):
    overlay = img.copy()
    # Top bar - Slimmer and cleaner
    cv2.rectangle(overlay, (0, 0), (640, 60), (20, 20, 20), -1)
    return cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)

def handle_click(event, x, y, flags, param):
    global camera_on, video
    if event == cv2.EVENT_LBUTTONDOWN:
        # Professional Stop Button check
        if (STOP_BTN[0] <= x <= STOP_BTN[0] + STOP_BTN[2] and 
            STOP_BTN[1] <= y <= STOP_BTN[1] + STOP_BTN[3]):
            if camera_on:
                camera_on = False
                video.release()

cv2.namedWindow("Face Detection")
cv2.setMouseCallback("Face Detection", handle_click)

def save_new_face(encoding, name):
    global known_encodings, known_names
    known_encodings.append(encoding)
    known_names.append(name)
    with open(DATA_FILE, "wb") as f:
        pickle.dump((known_encodings, known_names), f)
    print(f"Learned new face: {name}")

print("System Active. Press Q to Exit Application completely.")

face_locations = []
face_names = []
process_this_frame = True

while True:
    if camera_on:
        ret, frame = video.read()
        if not ret:
            camera_on = False
            continue
    else:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(frame, "SYSTEM STANDBY", (180, 250), cv2.FONT_HERSHEY_DUPLEX, 1, (100, 100, 100), 2)
        cv2.imshow('Face Detection', frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): break
        continue

    # Professional UI Overlay
    frame = draw_overlay(frame)
    
    # Status Indicator (Removed 'LIVE' text as requested, kept subtle pulse)
    status_color = ACCENT_GREEN if not enroll_mode else (0, 165, 255)
    cv2.circle(frame, (35, 30), 6, status_color, -1)

    # Professional Stop Button (Glassmorphism style)
    cv2.rectangle(frame, (STOP_BTN[0], STOP_BTN[1]), (STOP_BTN[0]+STOP_BTN[2], STOP_BTN[1]+STOP_BTN[3]), (50, 50, 200), -1)
    cv2.putText(frame, "STOP", (STOP_BTN[0]+22, STOP_BTN[1]+25), cv2.FONT_HERSHEY_DUPLEX, 0.6, UI_WHITE, 1)

    if not enroll_mode:
        # Optimization: Recognition
        small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        if process_this_frame:
            face_locations = face_recognition.face_locations(rgb_small_frame)
            face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

            face_names = []
            for face_encoding in face_encodings:
                matches = face_recognition.compare_faces(known_encodings, face_encoding, tolerance=0.48)
                name = "Unknown"
                if True in matches:
                    first_match_index = matches.index(True)
                    name = known_names[first_match_index]
                else:
                    if new_face_encoding is None:
                        new_face_encoding = face_encoding
                        enroll_mode = True
                        input_name = ""
                face_names.append(name)

        process_this_frame = not process_this_frame

    # Draw Face Metadata
    for (top, right, bottom, left), name in zip(face_locations, face_names):
        top, right, bottom, left = top*2, right*2, bottom*2, left*2
        
        # All known faces are now GREEN as requested
        color = ACCENT_GREEN if name != "Unknown" else ACCENT_RED
        label = f"HI {name.upper()}" if name != "Unknown" else "UNKNOWN"

        # Sleek Corner Brackets
        length = 30
        t, r, b, l = top, right, bottom, left
        cv2.line(frame, (l, t), (l + length, t), color, 3)
        cv2.line(frame, (l, t), (l, t + length), color, 3)
        cv2.line(frame, (r, t), (r - length, t), color, 3)
        cv2.line(frame, (r, t), (r, t + length), color, 3)
        cv2.line(frame, (l, b), (l + length, b), color, 3)
        cv2.line(frame, (l, b), (l, b - length), color, 3)
        cv2.line(frame, (r, b), (r - length, b), color, 3)
        cv2.line(frame, (r, b), (r, b - length), color, 3)

        cv2.putText(frame, label, (l, t - 15), cv2.FONT_HERSHEY_DUPLEX, 0.7, color, 1)

    # Enrollment Input Overlay (Sideways, pinned to right center)
    if enroll_mode:
        overlay = frame.copy()
        # Side-panel style enrollment box
        cv2.rectangle(overlay, (400, 150), (630, 330), (30, 30, 30), -1)
        frame = cv2.addWeighted(overlay, 0.85, frame, 0.15, 0)
        cv2.putText(frame, "NEW FACE", (420, 190), cv2.FONT_HERSHEY_DUPLEX, 0.7, UI_WHITE, 1)
        cv2.putText(frame, "NAME:", (420, 230), cv2.FONT_HERSHEY_DUPLEX, 0.6, (0, 255, 255), 1)
        cv2.putText(frame, f"{input_name}_", (420, 260), cv2.FONT_HERSHEY_DUPLEX, 0.8, ACCENT_GREEN, 1)
        cv2.putText(frame, "[ENTER] SAVE", (420, 295), cv2.FONT_HERSHEY_DUPLEX, 0.4, (180, 180, 180), 1)
        cv2.putText(frame, "[ESC] CANCEL", (420, 315), cv2.FONT_HERSHEY_DUPLEX, 0.4, (180, 180, 180), 1)

    cv2.imshow('Face Detection', frame)
    
    key = cv2.waitKey(1) & 0xFF
    
    if enroll_mode:
        if key == 13: # ENTER
            if input_name.strip():
                save_new_face(new_face_encoding, input_name.strip())
            enroll_mode = False
            new_face_encoding = None
        elif key == 27: # ESC
            enroll_mode = False
            new_face_encoding = None
        elif key == 8: # Backspace
            input_name = input_name[:-1]
        elif key != 255: # Capture ALL characters including 'q' while typing
            try:
                char = chr(key)
                if char.isprintable():
                    input_name += char
            except:
                pass
    else:
        # Exit via 'q' only when NOT in enrollment mode
        if key == ord('q'):
            break

    # PROFESSIONAL EXIT: Check if the window's "X" (cross button) was clicked
    if cv2.getWindowProperty('Face Detection', cv2.WND_PROP_VISIBLE) < 1:
        break

if video.isOpened():
    video.release()
cv2.destroyAllWindows()
