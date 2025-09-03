
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import sys

# File paths
script_dir = os.path.dirname(os.path.abspath(__file__))
weights_path = os.path.join(script_dir, 'yolov3.weights')
config_path = os.path.join(script_dir, 'yolov3.cfg')
classes_path = os.path.join(script_dir, 'coco.names')

# Loading data
try:
    with open(classes_path, 'r') as f:
        classes = [line.strip() for line in f.readlines()]
except FileNotFoundError:
    print(f"Error: The file '{classes_path}' was not found.")
    print("Please make sure yolov3.weights, yolov3.cfg, and coco.names are in the same directory.")
    sys.exit()

# Loading yolo
try:
    net = cv2.dnn.readNetFromDarknet(config_path, weights_path)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
except cv2.error as e:
    print(f"Error loading model files: {e}")
    print("Please make sure yolov3.weights, yolov3.cfg, and coco.names are in the same directory.")
    sys.exit()

layer_names = net.getLayerNames()
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]

# Webcam.
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open video stream. Make sure your webcam is connected.")
    sys.exit()

frame_width = int(cap.get(3))
frame_height = int(cap.get(4))

#Loop of webcame
while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to read frame from webcam.")
        break
    height, width, channels = frame.shape
    
    blob = cv2.dnn.blobFromImage(frame, 1/255.0, (416, 416), swapRB=True, crop=False)
    
    net.setInput(blob)
    outs = net.forward(output_layers)
    
    class_ids = []
    confidences = []
    boxes = []
    
    #why
    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > 0.5:
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)
                
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)
                
                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    # Infamous NMS
    indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)

    colors = np.random.uniform(0, 255, size=(len(classes), 3))
    font = cv2.FONT_HERSHEY_PLAIN
    
    if len(indexes) > 0:
        for i in indexes.flatten():
            x, y, w, h = boxes[i]
            label = str(classes[class_ids[i]])
            confidence = str(round(confidences[i], 2))
            color = colors[class_ids[i]]
            
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, f"{label} {confidence}", (x, y - 5), font, 1, color, 2)
            
            print(f"Detected: {label} with confidence {confidence}")

    cv2.imshow('Object Detection', frame)
    # emergency breaks
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Free at last
cap.release()
cv2.destroyAllWindows()

