import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import winsound  # Phát âm thanh trên Windows
# Load the model (ensure the model is saved and loaded properly with TensorFlow)
model = tf.keras.models.load_model(r'D:\MyModel\mymodel2.h5')  # Thay đổi từ .pkl sang .h5 vì joblib không hỗ trợ TensorFlow models

# Define image preprocessing pipeline
def preprocess_image(frame):
    image_size = (224, 224)  # Ensure this matches the input size of your model
    resized_frame = cv2.resize(frame, image_size)
    normalized_frame = resized_frame / 255.0  # Normalize pixel values to [0, 1]
    preprocessed_frame = np.expand_dims(normalized_frame, axis=0)  # Add batch dimension
    return preprocessed_frame

# Define labels
labels = {0: "Awake", 1: "Drowsy"}  # Update based on your class mapping

# Initialize video capture
cap = cv2.VideoCapture(0)  # Use 0 for default camera; change to video file path if needed

if not cap.isOpened():
    print("Error: Could not open video stream.")
    exit()

# Variables to track label switches
switch_count = 0
prev_label = None

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break

    # Preprocess the frame
    input_frame = preprocess_image(frame)

    # Predict using the model
    prediction = model.predict(input_frame)
    predicted_class = int(prediction[0] >= 0.5)  # Apply threshold for binary classification
    label = labels[predicted_class]

    # Check for label switches
    if prev_label is not None and label != prev_label:
        switch_count += 1
    else:
        switch_count = max(0, switch_count - 1)  # Reduce switch count gradually if no change

    prev_label = label

    # Trigger warning if switches exceed threshold
    if switch_count > 2:
        warning_message = "WARNING: Drowsiness Detected!"
        cv2.putText(frame, warning_message, (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
        winsound.Beep(1000, 500)  # Beep sound with 1000Hz for 500ms

    # Display the result on the frame
    cv2.putText(frame, f"Status: {label}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

    # Show the video frame
    cv2.imshow("Driver Drowsiness Detection", frame)

    # Break on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()