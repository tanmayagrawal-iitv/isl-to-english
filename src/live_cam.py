"""Camera half of the live demo (needs MediaPipe + OpenCV, NOT PyTorch). Run it in the venv312 window.
Detects each signed utterance, hands it to live_translator.py through the 'exchange' folder, and shows the answers.
Usage:  python live_cam.py --coords pixel --mirror_preview [--zoom 1.6] [--fullscreen]       (q in the video window = quit)
Tune: --rest_line (bigger = hands may be lower and still count as signing), --end_s (pause that ends an utterance).
"""
import argparse, sys, time
import cv2, numpy as np
import mediapipe as mp
from webcam_features import landmarks_to_row, face_raw
from face_points import FACE_RICH
from live_segmenter import Segmenter, is_active
from live_exchange import save_segment, read_result
from live_overlay import draw_overlay

ap = argparse.ArgumentParser()
ap.add_argument("--coords", required=True, choices=["pixel", "normalized"]); ap.add_argument("--exchange", default="exchange")
ap.add_argument("--cam", type=int, default=0); ap.add_argument("--complexity", type=int, default=1)
ap.add_argument("--rest_line", type=float, default=1.3); ap.add_argument("--end_s", type=float, default=0.9)
ap.add_argument("--mirror_preview", action="store_true", help="mirrored preview only; features use the unmirrored frame")
ap.add_argument("--zoom", type=float, default=1.5, help="enlarge the displayed video and text (1.0 = camera size)")
ap.add_argument("--fullscreen", action="store_true")
a = ap.parse_args()
if not hasattr(mp, "solutions"):
    sys.exit('This mediapipe has no legacy "solutions". Use the Python 3.12 environment with mediapipe==0.10.14.')

hol = mp.solutions.holistic.Holistic(static_image_mode=False, model_complexity=a.complexity)
du, hs = mp.solutions.drawing_utils, mp.solutions.holistic
seg, cap, t0, ftimes, pending, history = Segmenter(end_s=a.end_s), cv2.VideoCapture(a.cam), time.time(), [], [], []
cap.set(3, 640); cap.set(4, 480)
WIN = "live ISL -> English (q = quit)"
cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
if a.fullscreen: cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
print("Camera on. Start live_translator.py in the other window. Raise your hands to sign, lower them to finish.")
while True:
    ok, frame = cap.read()
    if not ok: sys.exit("Cannot read the camera. Close other apps using it, or try --cam 1.")
    t = time.time() - t0; h, w = frame.shape[:2]
    res = hol.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    row = landmarks_to_row(res, w, h, a.coords == "pixel")
    full = np.concatenate([row, face_raw(res, w, h, a.coords == "pixel", FACE_RICH)])   # 67 body/hand rows + 98 face + 3 reference rows
    out = seg.update(t, full, is_active(row, a.rest_line))
    if out is not None: pending.append(save_segment(a.exchange, *out))
    for n in list(pending):                                   # collect finished translations
        r = read_result(a.exchange, n)
        if r is not None: history.append(r); pending.remove(n)
    ftimes = (ftimes + [t])[-20:]
    img = frame.copy()
    for lm, conn in ((res.pose_landmarks, hs.POSE_CONNECTIONS), (res.left_hand_landmarks, hs.HAND_CONNECTIONS), (res.right_hand_landmarks, hs.HAND_CONNECTIONS)):
        if lm is not None: du.draw_landmarks(img, lm, conn)
    if a.mirror_preview: img = cv2.flip(img, 1)
    if a.zoom != 1.0: img = cv2.resize(img, None, fx=a.zoom, fy=a.zoom, interpolation=cv2.INTER_LINEAR)
    fps = (len(ftimes) - 1) / (ftimes[-1] - ftimes[0]) if len(ftimes) > 1 else 0
    status, col = ("SIGNING", (0, 255, 0)) if seg.state == "signing" else ("idle", (200, 200, 200))
    if pending: status, col = "translating...", (0, 200, 255)
    cv2.imshow(WIN, draw_overlay(img, status, col, fps, history, a.zoom))
    if cv2.waitKey(1) & 0xFF == ord("q"): break
cap.release(); cv2.destroyAllWindows()
