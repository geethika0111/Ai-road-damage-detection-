from ultralytics import YOLO
import cv2
import os

# Load the trained YOLOv11 model
model = YOLO("model/yolo11l_640_best.pt")

print("YOLOv11 Model Loaded Successfully!")

# Display available damage categories
print("\nAvailable Damage Categories:")
print(model.names)

# Input road image
image_path = "dataset/test_road.jpg"

# Check whether image exists
if not os.path.exists(image_path):
    print("Error: Road image not found!")
    exit()

# Perform road damage detection
results = model.predict(
    source=image_path,
    imgsz=640,
    conf=0.25,
    classes=list(range(8)),
    save=True
)

# Display detection results
for result in results:

    print("\nDetection Results:")

    if result.boxes is not None:
        for box in result.boxes:

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            damage_name = model.names[class_id]

            print("Damage:", damage_name)
            print("Confidence:", round(confidence * 100, 2), "%")

    print("\nDetection Completed!")

print("\nRoad Damage Detection Finished Successfully!")