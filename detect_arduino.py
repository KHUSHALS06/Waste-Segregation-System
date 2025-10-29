import serial
import time
from ultralytics import YOLO
import cv2
import pickle

# Initialize Serial Communication
arduino = serial.Serial(port='COM7', baudrate=9600, timeout=1)
time.sleep(2)  # Allow connection

# Load YOLOv8 model
model = YOLO("C:/Users/khush/Downloads/train.v1i.yolov8/runs/detect/train2/weights/best.pt")

cap = cv2.VideoCapture(0)  # Open webcam

last_command = None

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    # Run YOLO detection
    results = model(frame)
    
    # Extract detected class names
    detected_classes = [model.names[int(box.cls)] for box in results[0].boxes]

    # Define sorting classes (ignore glass and others)
    class_priority = {"plastic": '1', "paper": '2', "metal": '3'}
    
    command = None
    for obj in class_priority:
        if obj in detected_classes:
            command = class_priority[obj]
            break  # Stop at the highest-priority object
    
    if command and command != last_command:
        arduino.write(command.encode())  # Send command to Arduino
        print(f"Sent command: {command}")
        last_command = command  # Update last command
        time.sleep(3)  # Reduced delay for faster processing

    cv2.imshow("YOLO Detection", results[0].plot())  # Show results

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
arduino.close()
