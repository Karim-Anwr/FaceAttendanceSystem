# face_utils

import cv2
import numpy as np
import os
import pandas as pd
from datetime import datetime
import onnxruntime as ort
from Anti_Spoof.anti_spoof_predict import AntiSpoofPredict
import mediapipe as mp
from hsemotion_onnx.facial_emotions import HSEmotionRecognizer

# ---------------------- Paths ----------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARCFACE_PATH = os.path.join(BASE_DIR, "w600k_r50.onnx")
KNOWN_EMB_PATH = os.path.join(BASE_DIR, "known_embeddings.npy")
KNOWN_NAMES_PATH = os.path.join(BASE_DIR, "known_names.npy")
ATTENDANCE_FILE = os.path.join(BASE_DIR, "Attendance.csv")
MODEL_DIR = os.path.join(BASE_DIR, "Anti_Spoof", "resources", "anti_spoof_models")

# ---------------------- Emotion Model ----------------------
fer = HSEmotionRecognizer(model_name='enet_b0_8_best_afew')

def predict_emotion(face):
    try:
        emotion, _ = fer.predict_emotions(face, logits=False)
        return emotion
    except:
        return "N/A"

# ---------------------- ArcFace ----------------------
arc_session = None
arc_input_name = None
if os.path.exists(ARCFACE_PATH):
    try:
        arc_session = ort.InferenceSession(ARCFACE_PATH, providers=['CPUExecutionProvider'])
        arc_input_name = arc_session.get_inputs()[0].name
    except Exception as e:
        print("❌ ArcFace load failed:", e)

# ---------------------- Anti-Spoof ----------------------
anti_spoof_predictor = AntiSpoofPredict(MODEL_DIR)
def anti_spoof_check(face, threshold=0.5):
    try:
        return anti_spoof_predictor.is_real(face, threshold)
    except:
        return True

# ---------------------- Utilities ----------------------
def adjust_gamma(image, gamma=1.0):
    table = np.array([(i / 255.0) ** (1 / gamma) * 255 for i in range(256)], dtype="uint8")
    return cv2.LUT(image, table)

def normalize_lighting(img):
    try:
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        y = cv2.equalizeHist(y)
        return cv2.cvtColor(cv2.merge((y, cr, cb)), cv2.COLOR_YCrCb2BGR)
    except:
        return img

# ---------------------- Face Alignment ----------------------
mp_mesh = mp.solutions.face_mesh
mesh = mp_mesh.FaceMesh(refine_landmarks=True)
mp_detect = mp.solutions.face_detection
detector = mp_detect.FaceDetection(model_selection=0, min_detection_confidence=0.6)

TEMPLATE = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041]
], dtype=np.float32)

def get_5_landmarks(img):
    h, w = img.shape[:2]
    res = mesh.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if not res.multi_face_landmarks:
        return None
    lm = res.multi_face_landmarks[0].landmark
    idx = [33, 263, 1, 61, 291]
    pts = np.array([[lm[i].x * w, lm[i].y * h] for i in idx], dtype=np.float32)
    return pts

def align_face(img, output_size=(112,112)):
    pts = get_5_landmarks(img)
    if pts is None: return None
    M = cv2.estimateAffinePartial2D(pts, TEMPLATE)[0]
    if M is None: return None
    aligned = cv2.warpAffine(img, M, output_size)
    return aligned

# ---------------------- Embeddings ----------------------
def get_embedding(face):
    if arc_session is None: return None
    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    face = (face.astype(np.float32)/255.0 - 0.5)/0.5
    face = np.transpose(face, (2,0,1))[None, :].astype(np.float32)
    emb = arc_session.run(None, {arc_input_name: face})[0][0]
    return emb / np.linalg.norm(emb)

# ---------------------- Load Known ----------------------
if os.path.exists(KNOWN_EMB_PATH) and os.path.exists(KNOWN_NAMES_PATH):
    known_emb = np.load(KNOWN_EMB_PATH)
    known_names = np.load(KNOWN_NAMES_PATH, allow_pickle=True)
    if known_emb.ndim == 1:
        known_emb = known_emb.reshape(1,-1)
else:
    known_emb = np.array([]); known_names = np.array([])

THRESHOLD = 0.45

# ---------------------- Recognition + Emotion + Spoof ----------------------
def recognize(face):
    try:
        if face is None or face.size==0:
            return "Unknown","N/A",0.0

        face_norm = normalize_lighting(face)
        face_gamma = adjust_gamma(face_norm, 1.15)
        aligned = align_face(face_gamma)
        if aligned is None: return "Unknown","N/A",0.0

        emb = get_embedding(aligned)
        if emb is None or known_emb.size==0:
            name = "Unknown"
            score = 0.0
        else:
            sims = np.dot(known_emb, emb)
            idx = np.argmax(sims)
            score = float(sims[idx])
            name = known_names[idx] if score>THRESHOLD else "Unknown"

        emotion = predict_emotion(aligned)
        spoof_score = 1.0 if anti_spoof_check(aligned) else 0.0

        return name, emotion, spoof_score

    except:
        return "Unknown","N/A",0.0

ATTENDANCE_FILE = "Attendance.csv"

def mark_attendance(name):
    if name in ["Unknown", "Spoof"]:
        return

    if not os.path.exists(ATTENDANCE_FILE):
        pd.DataFrame(columns=["Name", "Time"]).to_csv(ATTENDANCE_FILE, index=False)

    df = pd.read_csv(ATTENDANCE_FILE)

    if name not in df["Name"].values:
        now = datetime.now().strftime("%H:%M:%S")
        df.loc[len(df)] = [name, now]
        df.to_csv(ATTENDANCE_FILE, index=False)
        print(f"🟢 Marked attendance for {name}")
