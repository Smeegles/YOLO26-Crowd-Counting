# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 2026

@author: Kyle D Dattoo
"""

from pathlib import Path
from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt

# 1. Define project paths
PROJECT_DIR = Path(r"C:\Dev\Projects\YOLO26")

MODEL_PATH = PROJECT_DIR / "yolo26n.pt"
IMAGE_PATH = PROJECT_DIR / "images" / "bus.jpg"
OUTPUT_PATH = PROJECT_DIR / "outputs" / "bus_detected.jpg"

# 2. Load the pretrained YOLO26 model
model = YOLO(str(MODEL_PATH))

# 3. Perform person detection using the GPU
results = model.predict(
    source=str(IMAGE_PATH),
    device=0,
    classes=[0],
    conf=0.25,
    imgsz=640,
    verbose=True
)

# 4. Extract the detection results
result = results[0]

person_count = len(result.boxes)

print("\n" + "=" * 50)
print("PERSON DETECTION RESULTS")
print("=" * 50)

print(f"People detected: {person_count}")

# 5. Print individual detections
for i, box in enumerate(result.boxes, start=1):

    confidence = box.conf.item()
    class_id = int(box.cls.item())

    x1, y1, x2, y2 = box.xyxy[0].tolist()

    print(f"\nPerson {i}")
    print(f"Class ID: {class_id}")
    print(f"Confidence: {confidence:.2%}")
    print(f"Bounding box: "
          f"({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})")

# 6. Generate the annotated image
annotated_image = result.plot()

# 7. Save the annotated image
saved = cv2.imwrite(str(OUTPUT_PATH), annotated_image)

if saved:
    print(f"\nImage saved to: {OUTPUT_PATH}")
else:
    print("\nWARNING: Image could not be saved.")

# 8. Convert BGR to RGB for Matplotlib
display_image = cv2.cvtColor(
    annotated_image,
    cv2.COLOR_BGR2RGB
)

# 9. Display the result
plt.figure(figsize=(10, 8))
plt.imshow(display_image)
plt.title(f"YOLO26 - People detected: {person_count}")
plt.axis("off")
plt.tight_layout()
plt.show()