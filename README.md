# Face Recognition Attendance System with Anti-Spoofing

A professional **Face Recognition Attendance System** with **Anti-Spoofing**, designed to be accurate, stable, and user-friendly.

---

## 📌 Features

- Real-time face detection using MediaPipe.
- Face alignment for more accurate recognition.
- Face recognition powered by ArcFace ONNX model.
- Anti-Spoofing detection using MiniFASNet models.
- Attendance logging to CSV and exportable to Excel.
- GUI with PyQt6 for interactive dashboard.
- Spoof attempts log and audio feedback.

---

## 📥 Required Models

- **ArcFace ONNX** model: [Download w600k_r50.onnx](https://your-download-link.com/w600k_r50.onnx)
- **MiniFASNet Anti-Spoof models**: place `.pth` files in  
`Anti_Spoof/resources/anti_spoof_models/`

---

## 🖼 Screenshots

![Dashboard](D:/Computer Vision/Projects/Attendance System using CV (s)/photos/Screenshot 2025-11-22 191430.png)  
![Detection](D:/Computer Vision/Projects/Attendance System using CV (s)/photos/Screenshot 2025-11-22 205354.png)  
![Spoof Attempts](D:/Computer Vision/Projects/Attendance System using CV (s)/photos/Screenshot 2025-11-22 191526.png)

---

## ⚡ How It Works

1. **Face Detection:** Detects faces in real-time frames using MediaPipe.
2. **Face Alignment:** Aligns faces for better recognition.
3. **Anti-Spoofing:** Verifies if face is real using MiniFASNet models.
4. **Face Recognition:** Matches detected faces with known embeddings.
5. **Attendance Logging:** Records recognized faces with timestamp.
6. **GUI Feedback:** Color-coded bounding boxes & audio alerts.

---

## 🔗 References

- [ArcFace ONNX Model](https://github.com/deepinsight/insightface)
- [MiniFASNet Anti-Spoofing Models](https://github.com/ZhaoJ9014/face.evoLVe.PyTorch)
