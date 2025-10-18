# ===========================================
# BLIND ASSISTANCE SYSTEM (YOLOv8 + Speech)
# Prototype Version (Laptop Camera)
# ===========================================

from ultralytics import YOLO
import cv2
import pyttsx3
import time

# Initialize YOLOv8 model (you can use yolov8n.pt or yolov8s.pt)
model = YOLO("yolov8n.pt")  # 'n' = nano model for speed

# Initialize camera
cap = cv2.VideoCapture(0)

# Initialize speech engine
engine = pyttsx3.init()
engine.setProperty('rate', 160)  # Adjust voice speed
engine.setProperty('volume', 1.0)

# Track last spoken object to avoid repetition
last_spoken = ""
last_time = time.time()

# Function to get object direction
def get_direction(x, width):
    if x < width / 3:
        return "on left"
    elif x > 2 * width / 3:
        return "on right"
    else:
        return "ahead"

print("🔍 Starting Blind Assistance System...")
print("Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera not accessible.")
        break

    # Get frame dimensions
    h, w, _ = frame.shape

    # Run YOLO detection
    results = model(frame, verbose=False)
    detections = results[0].boxes.data.cpu().numpy() if len(results[0].boxes) > 0 else []

    current_objects = []

    for det in detections:
        x1, y1, x2, y2, conf, cls = det
        label = model.names[int(cls)]
        confidence = float(conf)

        # Ignore very small/confusing detections
        if confidence < 0.6:
            continue

        # Draw box
        color = (0, 255, 0)
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        cv2.putText(frame, f"{label} {confidence:.2f}",
                    (int(x1), int(y1) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # Add object info
        obj_center_x = (x1 + x2) / 2
        direction = get_direction(obj_center_x, w)
        current_objects.append(f"{label} {direction}")

    # Speak only if new object or after 3 seconds
    if current_objects:
        sentence = ", ".join(current_objects)
        if sentence != last_spoken and (time.time() - last_time > 3):
            print(f"🗣️ Speaking: {sentence}")
            engine.say(sentence)
            engine.runAndWait()
            last_spoken = sentence
            last_time = time.time()

    # Display frame
    cv2.imshow("Blind Assistance View", frame)

    # Exit key
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
