# gui.py
from face_utils import detector, recognize, mark_attendance, ATTENDANCE_FILE, anti_spoof_check
from tracker import FaceTrack
from PyQt6.QtWidgets import QApplication, QWidget, QLabel, QPushButton, QVBoxLayout, QHBoxLayout, QTableWidget, QTableWidgetItem, QFileDialog
from PyQt6.QtCore import QTimer, Qt
from PyQt6.QtGui import QImage, QPixmap, QFont
import cv2, sys, pandas as pd, os
from collections import deque

try:
    import winsound
except:
    winsound = None

class AttendanceGUI(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Face Attendance System Pro++")
        self.setGeometry(50, 20, 1500, 800)
        self.setStyleSheet("background-color:#121212;color:#FFFFFF;")
        self.layout = QHBoxLayout()
        self.setLayout(self.layout)

        # Left panel
        self.left_panel = QVBoxLayout()
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.left_panel.addWidget(self.image_label)

        self.btn_layout = QHBoxLayout()
        self.start_btn = QPushButton("Start Camera")
        self.stop_btn = QPushButton("Stop Camera")
        self.clear_btn = QPushButton("Clear Attendance")
        self.export_btn = QPushButton("Export Excel")
        for btn, color in zip([self.start_btn, self.stop_btn, self.clear_btn, self.export_btn],
                              ["#4CAF50", "#F44336", "#2196F3", "#FF9800"]):
            btn.setStyleSheet(f"QPushButton {{background-color:{color};padding:10px;border-radius:8px;color:#FFF;}} QPushButton:hover {{background-color:#FFF;color:{color};border:2px solid {color};}}")

        self.start_btn.clicked.connect(self.start_camera)
        self.stop_btn.clicked.connect(self.stop_camera)
        self.clear_btn.clicked.connect(self.clear_attendance)
        self.export_btn.clicked.connect(self.export_excel)

        for b in [self.start_btn, self.stop_btn, self.clear_btn, self.export_btn]:
            self.btn_layout.addWidget(b)
        self.left_panel.addLayout(self.btn_layout)
        self.layout.addLayout(self.left_panel, 2)

        # Right panel
        self.right_panel = QVBoxLayout()
        self.att_table = QTableWidget()
        self.att_table.setColumnCount(2)
        self.att_table.setHorizontalHeaderLabels(["Name", "Time"])
        self.att_table.setFont(QFont("Arial", 12))
        self.right_panel.addWidget(QLabel("✅ Attendance"))
        self.right_panel.addWidget(self.att_table)

        self.spoof_table = QTableWidget()
        self.spoof_table.setColumnCount(2)
        self.spoof_table.setHorizontalHeaderLabels(["Time", "Detected"])
        self.spoof_table.setFont(QFont("Arial", 12))
        self.right_panel.addWidget(QLabel("❌ Spoof Attempts"))
        self.right_panel.addWidget(self.spoof_table)

        self.layout.addLayout(self.right_panel, 1)

        # OpenCV
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(0)
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.tracker = FaceTrack(buffer_len=5, max_miss=10)
        self.new_face_ids = set()
        self.frame_count = 0

    def start_camera(self):
        self.timer.start(50)

    def stop_camera(self):
        self.timer.stop()

    def clear_attendance(self):
        if os.path.exists(ATTENDANCE_FILE):
            os.remove(ATTENDANCE_FILE)
        self.att_table.setRowCount(0)
        self.spoof_table.setRowCount(0)
        self.new_face_ids.clear()

    def export_excel(self):
        if not os.path.exists(ATTENDANCE_FILE):
            return
        df = pd.read_csv(ATTENDANCE_FILE)
        path, _ = QFileDialog.getSaveFileName(self, "Export Attendance", "attendance.xlsx", "Excel Files (*.xlsx)")
        if path:
            df.to_excel(path, index=False)

    def update_frame(self):
        try:
            ret, frame = self.cap.read()
            if not ret:
                return
            self.frame_count += 1
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = detector.process(rgb)
            detections = []
            if results and getattr(results, "detections", None):
                ih, iw, _ = frame.shape
                for d in results.detections:
                    box = d.location_data.relative_bounding_box
                    x, y, w, h = int(box.xmin * iw), int(box.ymin * ih), int(box.width * iw), int(box.height * ih)
                    x, y = max(0, x), max(0, y)
                    pad_w, pad_h = int(0.1 * w), int(0.1 * h)
                    x1 = max(0, x - pad_w)
                    y1 = max(0, y - pad_h)
                    w1 = min(iw - x1, w + 2 * pad_w)
                    h1 = min(ih - y1, h + 2 * pad_h)
                    detections.append((x1, y1, w1, h1))

            ids = self.tracker.assign_ids(detections, frame)
            for det, tid in zip(detections, ids):
                if tid is None:
                    continue
                x, y, w, h = det
                face = frame[y:y+h, x:x+w].copy()
                if face.size == 0:
                    continue
                tid_data = self.tracker.tracks.get(tid, None)
                if tid_data is None:
                    continue

                # Anti-Spoof
                if tid_data.get("anti_spoof_passed") is None:
                    tid_data["anti_spoof_passed"] = anti_spoof_check(face)
                    tid_data["spoof_score"] = 1.0 if tid_data["anti_spoof_passed"] else 0.0
                    if not tid_data["anti_spoof_passed"]:
                        now = pd.Timestamp.now().strftime("%H:%M:%S")
                        self.add_spoof_log(now, f"Fake Face Detected ({tid_data['spoof_score']:.2f})")

                if not tid_data["anti_spoof_passed"]:
                    final_name = "Spoof"
                    final_emotion = "N/A"
                else:
                    if self.frame_count % 5 == 0:
                        name, emotion, spoof_score = recognize(face)
                        tid_data["name"] = name
                        tid_data["emotion"] = emotion
                        tid_data["spoof_score"] = spoof_score
                    final_name = tid_data.get("name", "Unknown")
                    final_emotion = tid_data.get("emotion", "N/A")

                tid_data.setdefault("buffer", deque(maxlen=5))
                tid_data["buffer"].append((final_name, 1))
                names = [n for n, _ in tid_data["buffer"]]
                final_name = max(set(names), key=lambda n: names.count(n))
                mark_attendance(final_name)

                color = (0, 255, 0) if final_name not in ["Unknown", "Spoof"] else (0, 0, 255)
                overlay = frame.copy()
                cv2.rectangle(overlay, (x, y), (x+w, y+h), color, -1)
                cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, f"ID:{tid} {final_name} | {final_emotion}", (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                if tid not in self.new_face_ids and final_name not in ["Unknown", "Spoof"]:
                    try:
                        if winsound:
                            winsound.Beep(1000, 150)
                    except:
                        pass
                    self.new_face_ids.add(tid)

            # Convert frame to QImage (صورة تظهر في PyQt6)
            h, w, ch = frame.shape
            bytes_per_line = ch * w
            qimg = QImage(frame.data, w, h, frame.strides[0], QImage.Format.Format_RGB888)
            self.image_label.setPixmap(QPixmap.fromImage(qimg))

            self.update_table()
        except Exception as e:
            print("Unhandled error in update_frame():", e)

    def update_table(self):
        if os.path.exists(ATTENDANCE_FILE):
            df = pd.read_csv(ATTENDANCE_FILE).sort_values(by="Time").reset_index(drop=True)
            self.att_table.setRowCount(len(df))
            for i, row in df.iterrows():
                self.att_table.setItem(i, 0, QTableWidgetItem(str(row["Name"])))
                self.att_table.setItem(i, 1, QTableWidgetItem(str(row["Time"])))

    def add_spoof_log(self, time, text):
        row = self.spoof_table.rowCount()
        self.spoof_table.insertRow(row)
        self.spoof_table.setItem(row, 0, QTableWidgetItem(time))
        self.spoof_table.setItem(row, 1, QTableWidgetItem(text))

    def closeEvent(self, event):
        try:
            if self.cap is not None and self.cap.isOpened():
                self.cap.release()
        except:
            pass
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    gui = AttendanceGUI()
    gui.show()
    sys.exit(app.exec())
