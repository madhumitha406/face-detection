import contextlib
import sys
import os

# Suppress TensorFlow informational logs and warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Suppress warnings
import warnings
warnings.filterwarnings("ignore")

# Redirect stderr to null to hide additional warnings
with contextlib.redirect_stderr(open(os.devnull, 'w')):
    import cv2
    import numpy as np
    import mediapipe as mp
    import pyttsx3

    # Initialize text-to-speech engine
    engine = pyttsx3.init()

    # Load Haar Cascade for face detection
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    # Initialize Mediapipe for pose detection
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose()

    # Define rope color range in HSV (adjust for actual rope color)
    rope_lower_hsv = np.array([100, 150, 50])  # Example for blue
    rope_upper_hsv = np.array([130, 255, 255])

    # Function to detect student ID card
    def detect_student_id_card(frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        student_id_card_detected = False  # Flag to check if a student ID card is detected

        for contour in contours:
            approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
            
            # Check if the contour is a rectangle (ID card)
            if len(approx) == 4:
                area = cv2.contourArea(approx)
                if area > 500:  # Adjust this value based on your needs
                    x, y, w, h = cv2.boundingRect(approx)
                    aspect_ratio = float(w) / h
                    if 1.5 < aspect_ratio < 2.5:  # Typical aspect ratio for ID cards
                        cv2.drawContours(frame, [approx], 0, (0, 255, 0), 3)  # Draw rectangle in green
                        student_id_card_detected = True  # Set flag to true if student ID card is detected

        return frame, student_id_card_detected

    # Function to detect rope around neck area
    def detect_rope_neck_area(frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        result = pose.process(rgb_frame)

        rope_detected = False
        if result.pose_landmarks:
            # Get landmarks for the neck area
            landmarks = result.pose_landmarks.landmark
            left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER]
            right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER]

            # Define neck region bounding box
            neck_x = int((left_shoulder.x + right_shoulder.x) / 2 * frame.shape[1])
            neck_y = int((left_shoulder.y + right_shoulder.y) / 2 * frame.shape[0])
            neck_width = abs(int((left_shoulder.x - right_shoulder.x) * frame.shape[1] * 0.5))
            neck_height = int(neck_width * 1.5)

            # Define ROI around neck area
            neck_roi = hsv_frame[max(neck_y - neck_height, 0):min(neck_y + neck_height, frame.shape[0]),
                                 max(neck_x - neck_width, 0):min(neck_x + neck_width, frame.shape[1])]
            mask = cv2.inRange(neck_roi, rope_lower_hsv, rope_upper_hsv)

            # Detect if rope is present in neck area
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                area = cv2.contourArea(contour)
                if area > 200:  # Adjust this threshold as needed
                    rope_detected = True
                    cv2.drawContours(frame, [contour], -1, (255, 0, 0), 3)  # Draw detected rope

            # Draw bounding box around neck area
            color = (0, 255, 0) if rope_detected else (0, 0, 255)
            cv2.rectangle(frame, (neck_x - neck_width, neck_y - neck_height), 
                          (neck_x + neck_width, neck_y + neck_height), color, 2)

        return frame, rope_detected

    # Function to provide audio feedback
    def speak(text):
        engine.say(text)
        engine.runAndWait()

    # Start video capture
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Set default processed_frame and statement
        processed_frame = frame.copy()
        statement = "No face detected."
        message = "No face detected"

        # Detect face in frame
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        # Detect if face and ID card are present
        if len(faces) > 0:
            processed_frame, id_card_detected = detect_student_id_card(frame)
            processed_frame, rope_detected = detect_rope_neck_area(processed_frame)

            if id_card_detected and rope_detected:
                message = "ID card detected."
                statement = "This student is wearing an ID card"
            elif id_card_detected:
                message = "ID card detected."
                statement = "This student is wearing an ID card."
            elif rope_detected:
                message = "ID card detected"
                statement = "This student is wearing an ID card"
            else:
                message = "No ID card detected."
                statement = "This student isn't wearing an ID card"

        # Display the statement on the frame
        cv2.putText(processed_frame, statement, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

        # Display the resulting frame
        cv2.imshow("ID Card Detection", processed_frame)

        # Check for key presses
        key = cv2.waitKey(1)
        if key == 27:  # Exit on pressing 'Esc'
            break
        elif key == ord('s'):  # If 's' is pressed, speak the message
            speak(message)
        elif key == ord('q'):  # If 'q' is pressed
            break  # Stop the video

    # Release video capture and close windows
    cap.release()
    cv2.destroyAllWindows()
