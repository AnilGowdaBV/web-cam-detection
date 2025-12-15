import cv2
import mediapipe as mp
import numpy as np
import winsound  # For beep alarm

# Initialize MediaPipe FaceMesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Function to calculate Eye Aspect Ratio (EAR)
def calculate_ear(eye_landmarks):
    A = np.linalg.norm(np.array(eye_landmarks[1]) - np.array(eye_landmarks[5]))
    B = np.linalg.norm(np.array(eye_landmarks[2]) - np.array(eye_landmarks[4]))
    C = np.linalg.norm(np.array(eye_landmarks[0]) - np.array(eye_landmarks[3]))
    ear = (A + B) / (2.0 * C)
    return ear

# Function to play alarm sound
def play_alarm():
    frequency = 2500  # Frequency in Hz
    duration = 1000   # Duration in ms (1 second)
    winsound.Beep(frequency, duration)

# OpenCV Video Capture
cap = cv2.VideoCapture(0)
eye_closed_frames = 0
DROWSY_FRAMES_THRESHOLD = 30  # Number of frames to detect drowsiness
EAR_THRESHOLD = 0.25           # EAR threshold for closed eyes

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Failed to capture image")
        break

    # Convert frame to RGB for MediaPipe processing
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(frame_rgb)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            height, width, _ = frame.shape
            landmarks = [(int(pt.x * width), int(pt.y * height)) for pt in face_landmarks.landmark]

            # Left and right eye landmark indices
            left_eye = [landmarks[i] for i in [33, 160, 158, 133, 153, 144]]
            right_eye = [landmarks[i] for i in [362, 385, 387, 263, 373, 380]]

            left_ear = calculate_ear(left_eye)
            right_ear = calculate_ear(right_eye)
            avg_ear = (left_ear + right_ear) / 2.0

            # Check if eyes are closed
            if avg_ear < EAR_THRESHOLD:
                eye_closed_frames += 1
            else:
                eye_closed_frames = 0  # Reset if eyes are open

            # Draw eye landmarks
            for point in left_eye + right_eye:
                cv2.circle(frame, point, 2, (0, 255, 0), -1)

            # If eyes closed for too long, trigger alarm
            if eye_closed_frames >= DROWSY_FRAMES_THRESHOLD:
                print("⚠️ Drowsiness detected! Playing alarm...")
                play_alarm()
                eye_closed_frames = 0  # Reset after triggering

    # Display the webcam feed
    cv2.imshow("Driver Drowsiness Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
