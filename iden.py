import os
import contextlib
import tensorflow as tf

# Suppress oneDNN custom operation warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # '2' hides info and warnings, '3' hides all

# Suppress other TensorFlow warnings (if needed)
tf.get_logger().setLevel('ERROR')

from absl import logging

logging.set_verbosity(logging.ERROR)

import cv2
import numpy as np
import pytesseract
import mediapipe as mp
import pyttsx3


# Redirect stderr to null to hide additional warnings
with contextlib.redirect_stderr(open(os.devnull, 'w')):
    # Set the path to the Tesseract executable
    pytesseract.pytesseract.tesseract_cmd = r"C:\Users\USER\Downloads\tessdata"
    # Initialize text-to-speech engine
    engine = pyttsx3.init()

    # Load Haar Cascade for face detection
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    # Initialize Mediapipe for pose detection
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose()

    # Load YOLO
    net = cv2.dnn.readNet(r'C:\Users\USER\Downloads\yolov3.weights', r'C:\Users\USER\Downloads\yolov3.cfg')
    layer_names = net.getLayerNames()
    output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]

    # Define rope color range in HSV (adjust for actual rope color)
    rope_lower_hsv = np.array([100, 150, 50])  # Example for blue
    rope_upper_hsv = np.array([130, 255, 255])

    # Function to detect student ID card
    def detect_student_id_card(frame):
        height, width = frame.shape[:2]

        # Create a blob from the image and perform forward pass
        blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
        net.setInput(blob)
        outs = net.forward(output_layers)

        # Process the detections
        student_id_card_detected = False
        extracted_text = ""

        for out in outs:
            for detection in out:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]

                # Filter out weak predictions
                if confidence > 0.5:  # Adjust the confidence threshold as needed
                    center_x = int(detection[0] * width)
                    center_y = int(detection[1] * height)
                    w = int(detection[2] * width)
                    h = int(detection[3] * height)

                    # Draw bounding box
                    cv2.rectangle(frame, (center_x - w // 2, center_y - h // 2), 
                                  (center_x + w // 2, center_y + h // 2), (0, 255, 0), 2)

                    # Extract ID card region
                    id_card_region = frame[center_y - h // 2: center_y + h // 2, 
                                           center_x - w // 2: center_x + w // 2]
                    # Convert to grayscale and threshold
                    gray_id_card = cv2.cvtColor(id_card_region, cv2.COLOR_BGR2GRAY)
                    _, thresh_id_card = cv2.threshold(gray_id_card, 150, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                    
                    # Extract text using Tesseract
                    extracted_text = pytesseract.image_to_string(thresh_id_card)
                    student_id_card_detected = True  # Set flag to true if ID card is detected

        return frame, student_id_card_detected, extracted_text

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
            neck_roi = hsv_frame[neck_y - neck_height:neck_y + neck_height, neck_x - neck_width:neck_x + neck_width]
            mask = cv2.inRange(neck_roi, rope_lower_hsv, rope_upper_hsv)
            
            # Detect if rope is present in neck area
            rope_detected = np.count_nonzero(mask) > 500  # Adjust threshold if needed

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

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Set default processed_frame and statement
        processed_frame = frame.copy()
        statement = "No face detected."

        # Detect face in frame
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        # Detect if face and ID card are present
        if len(faces) > 0:
            processed_frame, id_card_detected, extracted_text = detect_student_id_card(frame)
            processed_frame, rope_detected = detect_rope_neck_area(processed_frame)

            # Prepare messages based on detections
            if id_card_detected and rope_detected:
                message = "ID card detected."
                statement = "This student is wearing an ID card."
            elif id_card_detected:
                message = "ID card detected."
                statement = f"This student is wearing an ID card. Extracted text: {extracted_text}"
            elif rope_detected:
                message = "ID card detected."
                statement = "This student is wearing a rope."
            else:
                message = "ID card not detected."
                statement = "This student isn't wearing an ID card."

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
