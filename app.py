from flask import Flask, render_template, request
from ultralytics import YOLO
import os
import cv2

app = Flask(__name__,
            template_folder='templates',
            static_folder='static')

# Load YOLO model
model = YOLO("yolov8n.pt")

UPLOAD_FOLDER = 'static/uploads'
OUTPUT_FOLDER = 'static/outputs'

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    if 'image' not in request.files:
        return "No file uploaded"

    file = request.files['image']

    upload_path = os.path.join(UPLOAD_FOLDER, file.filename)

    file.save(upload_path)

    # Run YOLO prediction
    results = model(upload_path)

    # Save output image
    output_path = os.path.join(OUTPUT_FOLDER, file.filename)

    annotated_frame = results[0].plot()

    cv2.imwrite(output_path, annotated_frame)

    # Detect horse
    detected_objects = []

    for box in results[0].boxes:
        cls_id = int(box.cls[0])

        class_name = model.names[cls_id]

        detected_objects.append(class_name)

    horse_detected = "horse" in detected_objects

    return render_template(
        'result.html',
        image_name=file.filename,
        horse_detected=horse_detected,
        detected_objects=detected_objects
    )


if __name__ == '__main__':
    app.run(debug=True)