import cv2
import torch
import numpy as np
import pandas as pd

# Load the pre-trained YOLOv5 model (YOLOv5s for speed)
model = torch.hub.load('ultralytics/yolov5', 'yolov5s')  # 'yolov5s', 'yolov5m', 'yolov5l', 'yolov5x'

# Parameters
CONFIDENCE_THRESHOLD = 0.5  # Detection confidence threshold
PROXIMITY_THRESHOLD = 100  # Distance threshold to consider persons as close (in pixels)

# Initialize video capture
cap = cv2.VideoCapture('dataset_video.mp4')  # Change to your video file path

# Helper function to calculate distance between two bounding boxes' centers
def calculate_distance(box1, box2):
    center1 = [(box1[0] + box1[2]) / 2, (box1[1] + box1[3]) / 2]  # (x1 + x2) / 2, (y1 + y2) / 2
    center2 = [(box2[0] + box2[2]) / 2, (box2[1] + box2[3]) / 2]
    return np.linalg.norm(np.array(center1) - np.array(center2))  # Euclidean distance

# Track frames where a crowd is detected
crowd_logs = []  # To store results for CSV

frame_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    print(f"Processing frame {frame_count}...")

    # Perform inference with YOLOv5
    results = model(frame)  # YOLOv5 inference

    # Parse results
    boxes = results.xyxy[0].cpu().numpy()  # Bounding boxes [x1, y1, x2, y2, confidence, class]
    class_ids = boxes[:, 5].astype(int)  # Extract class ids
    confidences = boxes[:, 4]  # Extract confidence scores

    # Filter for persons (class 0 is 'person' in COCO dataset)
    persons = []
    for i in range(len(boxes)):
        if class_ids[i] == 0 and confidences[i] > CONFIDENCE_THRESHOLD:
            persons.append(boxes[i])

    # Identify groups of three or more persons standing close
    groups = []
    for i, person1 in enumerate(persons):
        group = [i]  # Start a new group with the current person
        for j, person2 in enumerate(persons):
            if i != j and calculate_distance(person1, person2) < PROXIMITY_THRESHOLD:
                group.append(j)
        if len(group) >= 3:  # At least 3 persons in a group
            groups.append(group)

    # Combine all groups into a single list of unique persons
    crowd_person_indices = set()
    for group in groups:
        crowd_person_indices.update(group)

    # Log the frame number and crowd size if a crowd is detected
    if len(crowd_person_indices) >= 3:  # A crowd exists
        crowd_logs.append({
            "Frame Number": frame_count,
            "Crowd Size": len(crowd_person_indices)
        })
        print(f"Crowd detected in frame {frame_count}, Crowd size: {len(crowd_person_indices)}")

    # Draw bounding boxes for persons
    for person in persons:
        x1, y1, x2, y2 = map(int, person[:4])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)  # Draw bounding box
        cv2.putText(frame, "Person", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Highlight crowd members
    for person_index in crowd_person_indices:
        x1, y1, x2, y2 = map(int, persons[person_index][:4])
        cv2.circle(frame, (int((x1 + x2) / 2), int((y1 + y2) / 2)), 10, (0, 0, 255), 2)  # Mark crowd members

    # Show the frame with bounding boxes and crowd markers
    cv2.imshow("Crowd Detection", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the video capture and close all OpenCV windows
cap.release()
cv2.destroyAllWindows()

# Save crowd logs to CSV
if crowd_logs:
    df = pd.DataFrame(crowd_logs)
    df.to_csv("crowd_logs1.csv", index=False)
    print("Crowd logs saved to 'crowd_logs1.csv'.")
else:
    print("No crowds detected.")
