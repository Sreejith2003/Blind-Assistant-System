# Blind Assistance System (In Active Development)

This project is a Flask-based web application designed to assist visually impaired users by detecting objects in real-time using a webcam, the YOLOv8 object detection model, and text-to-speech announcements. The system streams a video feed with bounding boxes and labels to a web interface, announcing the object with the highest confidence score in each frame to avoid speech overlap. This project is under active development, and the codebase is subject to frequent changes and improvements.

# Project Status





**Work in Progress:** The codebase is actively being developed, with regular updates to features, performance, and stability.



**Current Version:** Experimental, with ongoing modifications to object detection, speech functionality, and frontend.



**Contributions:** Feedback, bug reports, and contributions are welcome as the project evolves. See Contributing for details.

# Features





- **Real-Time Object Detection:** Uses YOLOv8 (yolov8n.pt) to detect objects in webcam frames.



- **Text-to-Speech Announcements:** Announces the object with the highest confidence score per frame (e.g., "person ahead") using pyttsx3.



- **Web Interface:** Streams the video feed with bounding boxes and confidence scores via Flask.



- **Speech Overlap Prevention:** Limits announcements to one per second with a thread lock for clarity.



- **Responsive Frontend:** Displays the video feed in a simple, centered webpage layout.



- **Dynamic Development:** Code is regularly updated to improve detection accuracy, speech handling, and user experience.
