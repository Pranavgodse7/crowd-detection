import cv2
import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from torchvision.transforms import functional as F
import numpy as np

# Load pre-trained model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
weights = FasterRCNN_ResNet50_FPN_Weights.COCO_V1
model = fasterrcnn_resnet50_fpn(weights=weights)
model.eval().to(device)

# Hyperparameters
PROXIMITY_THRESHOLD = 75  # Distance in pixels to define "close"
CONFIDENCE_THRESHOLD = 0.5  # Confidence for person detection


# Helper Functions
def detect_persons(frame, model):
    """Detect persons in a frame using the pre-trained model."""
    # Convert frame to tensor
    image_tensor = F.to_tensor(frame).unsqueeze(0).to(device)

    # Perform inference
    with torch.no_grad():
        outputs = model(image_tensor)[0]

    # Extract bounding boxes and filter by person class (label = 1) and confidence
    persons = [
        box.cpu().numpy()
        for box, label, score in zip(outputs['boxes'], outputs['labels'], outputs['scores'])
        if label == 1 and score > CONFIDENCE_THRESHOLD
    ]
    return persons


def is_close(box1, box2):
    """Check if two bounding boxes are close based on PROXIMITY_THRESHOLD."""
    center1 = ((box1[0] + box1[2]) / 2, (box1[1] + box1[3]) / 2)
    center2 = ((box2[0] + box2[2]) / 2, (box2[1] + box2[3]) / 2)
    return np.linalg.norm(np.array(center1) - np.array(center2)) < PROXIMITY_THRESHOLD


def find_crowds(persons):
    """Identify groups of persons forming a crowd."""
    crowds = []
    n = len(persons)
    for i in range(n):
        group = [i]
        for j in range(n):
            if i != j and is_close(persons[i], persons[j]):
                group.append(j)
        if len(group) >= 3:  # At least 3 persons in a crowd
            crowds.append(group)
    return [list(set(c)) for c in crowds]


# Process the input video with real-time display
def process_video(video_path):
    cap = cv2.VideoCapture(video_path)  # Read the video file
    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # Resize the frame for better performance (optional)
        frame_resized = cv2.resize(frame, (1280, 720))  # Resize to a smaller size

        # Detect persons in the frame
        persons = detect_persons(frame_resized, model)

        if len(persons) >= 3:  # Only process if there are at least 3 persons
            crowds = find_crowds(persons)

            # Draw bounding boxes for each detected person
            for box in persons:
                cv2.rectangle(frame_resized, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 255, 0), 2)

            # Optional: Display the crowd information on the frame
            cv2.putText(frame_resized, f"Detected Crowds: {len(crowds)}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

        # Display the frame with bounding boxes and crowd info
        cv2.imshow("Crowd Detection", frame_resized)

        # Check for 'q' key to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# Run the process with the given video path
video_path = "dataset_video.mp4"  # Replace this with the path to your video
process_video(video_path)
