import sys
sys.path.append(r"D:\Computer Vision\Projects\Attendance System using CV (s)\Anti_Spoof")


from gui import AttendanceGUI
from PyQt6.QtWidgets import QApplication
import sys

if __name__=="__main__":
    app = QApplication(sys.argv)
    window = AttendanceGUI()
    window.show()
    sys.exit(app.exec())
