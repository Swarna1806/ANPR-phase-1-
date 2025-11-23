import cv2
from ultralytics import YOLO
import easyocr

# Load your YOLO model
model = YOLO("models/license_plate_detector.pt")

# Load OCR model
reader = easyocr.Reader(['en'], gpu=False)  # Set gpu=True in Colab

# INPUT IMAGE
IMAGE_PATH = "input3.jpg"     # <-- You will upload this file in Colab

# Read image
img = cv2.imread(IMAGE_PATH)

# Run YOLO detection
results = model(img)[0]

plates = []

# Loop through detected boxes
for box in results.boxes:
    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)

    # Crop the plate region
    plate_img = img[y1:y2, x1:x2]

    # Run OCR
    ocr_result = reader.readtext(plate_img, detail=0)

    if len(ocr_result) > 0:
        plates.append({
            "bbox": (x1, y1, x2, y2),
            "text": ocr_result[0]
        })

# Print results
print("Detected license plates:")
for p in plates:
    print("Plate:", p["text"], " BBox:", p["bbox"])

# Draw boxes and save output
for p in plates:
    x1, y1, x2, y2 = p["bbox"]
    cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 2)
    cv2.putText(img, p["text"], (x1,y1-10), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0,255,0), 2)

cv2.imwrite("output.jpg", img)
print("Saved annotated image as output.jpg")
