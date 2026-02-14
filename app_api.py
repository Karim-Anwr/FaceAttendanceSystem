# app_api.py
from flask import Flask, request, jsonify
import cv2
from collections import deque
from main import recognize_face, mark_attendance

app = Flask(__name__)
name_buffer = deque(maxlen=5)

@app.route('/recognize', methods=['POST'])
def recognize():
    data = request.files.get('image')
    if data:
        img_path = "temp.jpg"
        data.save(img_path)
        frame = cv2.imread(img_path)
    else:
        cap = cv2.VideoCapture(0)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            return jsonify({"error": "Cannot read frame"}), 400

    name, score = recognize_face(frame)
    name_buffer.append(name)
    display_name = max(set(name_buffer), key=name_buffer.count)
    mark_attendance(display_name)

    return jsonify({"name": display_name, "score": float(score)})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
