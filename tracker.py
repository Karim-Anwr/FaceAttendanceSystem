import cv2
import uuid
from collections import deque

def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0]+boxA[2], boxB[0]+boxB[2])
    yB = min(boxA[1]+boxA[3], boxB[1]+boxB[3])
    interArea = max(0,xB-xA)*max(0,yB-yA)
    boxAArea = boxA[2]*boxA[3]
    boxBArea = boxB[2]*boxB[3]
    denom = boxAArea+boxBArea-interArea
    return interArea/denom if denom>0 else 0.0

class FaceTrack:
    def __init__(self, max_miss=10, buffer_len=5):
        self.tracks = {}
        self.max_miss = max_miss
        self.buffer_len = buffer_len

    def create_tracker(self):
        for func in ["cv2.legacy.TrackerCSRT_create","cv2.TrackerCSRT_create",
                     "cv2.legacy.TrackerKCF_create","cv2.TrackerKCF_create"]:
            try:
                return eval(func)()
            except:
                continue
        return None

    def add_face(self, frame, box):
        x,y,w,h = box
        if w<=0 or h<=0: return None
        tracker = self.create_tracker()
        if tracker is None: return None
        try:
            tracker.init(frame, tuple(box))
        except:
            tracker.init(frame, (int(x),int(y),int(w),int(h)))
        track_id = str(uuid.uuid4())[:8]
        self.tracks[track_id] = {
            "tracker": tracker,
            "box": box,
            "miss": 0,
            "buffer": deque(maxlen=self.buffer_len),
            "name": "Unknown",
            "anti_spoof_passed": None
        }
        return track_id

    def match_existing(self, new_box):
        best_id = None; best_iou=0.0
        for tid,data in list(self.tracks.items()):
            prev_box = data.get("box",None)
            if prev_box is None: continue
            val = iou(new_box, prev_box)
            if val>best_iou:
                best_iou=val; best_id=tid
        return best_id if best_iou>0.5 else None

    def assign_ids(self, detected_faces, frame):
        ids=[]
        for box in detected_faces:
            match = self.match_existing(box)
            if match:
                ids.append(match)
                self.tracks[match]["box"]=box
                self.tracks[match]["miss"]=0
            else:
                new_id = self.add_face(frame, box)
                ids.append(new_id)
        matched = set([i for i in ids if i is not None])
        for tid in list(self.tracks.keys()):
            if tid not in matched:
                self.tracks[tid]["miss"]+=1
                if self.tracks[tid]["miss"]>self.max_miss:
                    del self.tracks[tid]
        return ids
