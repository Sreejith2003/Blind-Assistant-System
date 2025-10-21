from ultralytics import YOLO
import cv2
import pyttsx3
import threading
from flask import Flask, Response, render_template
import uuid
import time

app = Flask(__name__)

# Load YOLOv8 model
model = YOLO("yolov8n.pt")

# Initialize camera
cap = cv2.VideoCapture(0)

# Initialize text-to-speech
engine = pyttsx3.init()
engine.setProperty('rate', 150)  # Adjust speech rate for clarity

# Lock to prevent speech overlap
speech_lock = threading.Lock()
last_speech_time = 0
min_speech_interval = 1.0  # Minimum time (seconds) between announcements

def speak(text):
    def _speak():
        with speech_lock:
            engine.say(text)
            engine.runAndWait()
    threading.Thread(target=_speak, daemon=True).start()

def generate_frames():
    global last_speech_time
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)
        highest_conf = 0.0
        highest_conf_label = None
        highest_conf_box = None

        # Find the object with the highest confidence score
        for result in results:
            for box in result.boxes:
                conf = float(box.conf[0])  # Confidence score
                cls = int(box.cls[0])
                label = model.names[cls]

                if conf > highest_conf:
                    highest_conf = conf
                    highest_conf_label = label
                    highest_conf_box = box

                # Draw boxes for all detected objects
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # Announce only the highest-confidence object if it exists
        current_time = time.time()
        if highest_conf_label and (current_time - last_speech_time) >= min_speech_interval:
            print(f"Detected (highest confidence): {highest_conf_label} ({highest_conf:.2f})")
            speak(f"{highest_conf_label} ahead")
            last_speech_time = current_time

        # Encode frame to JPEG
        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            continue
        frame = buffer.tobytes()

        # Yield frame for streaming
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)

# Cleanup function
@app.teardown_appcontext
def cleanup(exception=None):
    cap.release()
    cv2.destroyAllWindows()