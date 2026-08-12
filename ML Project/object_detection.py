import cv2
import numpy as np
import time
from datetime import datetime
import os
import urllib.request

# -----------------------------------------
# Download YOLOv3-Tiny weights if missing
# -----------------------------------------

weights_url = "https://pjreddie.com/media/files/yolov3-tiny.weights"
weights_file = "yolov3-tiny.weights"

if not os.path.exists(weights_file):
    print("Downloading YOLOv3-Tiny weights...")
    urllib.request.urlretrieve(weights_url, weights_file)
    print("Download completed.")

# -----------------------------------------
# Load YOLOv3-Tiny model
# -----------------------------------------

net = cv2.dnn.readNet(
    weights_file,
    "yolov3-tiny.cfg"
)

# -----------------------------------------
# Load class labels
# -----------------------------------------

with open("coco.names", "r") as f:
    classes = [line.strip() for line in f.readlines()]

# -----------------------------------------
# Target objects
# -----------------------------------------

TARGET_CLASSES = [
    "person",
    "bicycle",
    "traffic light",
    "car",
    "motorbike",
    "bus",
    "truck"
]

# -----------------------------------------
# Random colors
# -----------------------------------------

colors = np.random.uniform(
    0, 255,
    size=(len(classes), 3)
)

# -----------------------------------------
# Output layers
# -----------------------------------------

output_layers = net.getUnconnectedOutLayersNames()

# -----------------------------------------
# Video path
# -----------------------------------------

video_path = r"3530201-hd_1280_720_30fps.mp4"

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Unable to open video.")
    exit()

# -----------------------------------------
# Variables
# -----------------------------------------

frame_id = 0
start_time = time.time()

# -----------------------------------------
# CSV Log
# -----------------------------------------

log_file = open(
    "multi_object_log.csv",
    "w"
)

log_file.write(
    "Timestamp,Object,Count\n"
)

# -----------------------------------------
# Main loop
# -----------------------------------------

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    frame_id += 1

    height, width = frame.shape[:2]

    # -------------------------------------
    # YOLO preprocessing
    # -------------------------------------

    blob = cv2.dnn.blobFromImage(
        frame,
        1 / 255.0,
        (416, 416),
        swapRB=True,
        crop=False
    )

    net.setInput(blob)

    outputs = net.forward(output_layers)

    boxes = []
    confidences = []
    class_ids = []

    # -------------------------------------
    # Object Detection
    # -------------------------------------

    for output in outputs:

        for detection in output:

            scores = detection[5:]

            class_id = np.argmax(scores)

            confidence = scores[class_id]

            label = classes[class_id]

            if (
                confidence > 0.30
                and (
                    TARGET_CLASSES is None
                    or label in TARGET_CLASSES
                )
            ):

                center_x = int(
                    detection[0] * width
                )

                center_y = int(
                    detection[1] * height
                )

                w = int(
                    detection[2] * width
                )

                h = int(
                    detection[3] * height
                )

                x = int(center_x - w / 2)
                y = int(center_y - h / 2)

                boxes.append(
                    [x, y, w, h]
                )

                confidences.append(
                    float(confidence)
                )

                class_ids.append(
                    class_id
                )

    # -------------------------------------
    # Non-Maximum Suppression
    # -------------------------------------

    indices = cv2.dnn.NMSBoxes(
        boxes,
        confidences,
        0.30,
        0.40
    )

    object_counts = {}

    # -------------------------------------
    # Draw Bounding Boxes
    # -------------------------------------

    if len(indices) > 0:

        for i in indices.flatten():

            x, y, w, h = boxes[i]

            class_id = class_ids[i]

            label = classes[class_id]

            # Object count
            if label not in object_counts:
                object_counts[label] = 1
            else:
                object_counts[label] += 1

            color = colors[class_id]

            # Bounding box
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                color,
                2
            )

            # Object label
            cv2.putText(
                frame,
                label,
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

    # -------------------------------------
    # Display Object Count + CSV Logging
    # -------------------------------------

    y_offset = 30

    timestamp = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    for obj, count in object_counts.items():

        cv2.putText(
            frame,
            f"{obj}: {count}",
            (10, y_offset),
            cv2.FONT_HERSHEY_DUPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        y_offset += 30

        # CSV logging
        log_file.write(
            f"{timestamp},{obj},{count}\n"
        )

    # -------------------------------------
    # FPS Calculation
    # -------------------------------------

    elapsed_time = time.time() - start_time

    if elapsed_time > 0:
        fps = frame_id / elapsed_time
    else:
        fps = 0

    cv2.putText(
        frame,
        f"FPS: {fps:.2f}",
        (10, y_offset + 10),
        cv2.FONT_HERSHEY_DUPLEX,
        0.6,
        (0, 255, 0),
        2
    )

    # -------------------------------------
    # Show Video
    # -------------------------------------

    cv2.imshow(
        "Multi-Class Object Detection",
        frame
    )

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# -----------------------------------------
# Release Resources
# -----------------------------------------

cap.release()

log_file.close()

cv2.destroyAllWindows()

print("Detection completed.")
print("Log saved as multi_object_log.csv")
