import cv2
import mediapipe as mp
import numpy as np
import streamlit as st
import time
import math

st.set_page_config(page_title="Clone Tracker", layout="centered")
st.title("🧬 CLONE TRACKER – Neon Pose Mirror")

# ---------------- MediaPipe ----------------
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=0,
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ---------------- Webcam ----------------
cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

# ---------------- Constants ----------------
KEY_JOINTS = {11,12,13,14,15,16,23,24,25,26,27,28}

POSE_CONNECTIONS = [
    (11,12),(11,13),(13,15),(12,14),(14,16),
    (11,23),(12,24),(23,24),(23,25),(24,26),
    (25,27),(26,28)
]

# ---------------- Color ----------------
def get_gradient_color(t):
    hue = (t * 120) % 360
    c = 1.0
    x = c * (1 - abs((hue / 60) % 2 - 1))

    if hue < 60: r,g,b = c,x,0
    elif hue < 120: r,g,b = x,c,0
    elif hue < 180: r,g,b = 0,c,x
    elif hue < 240: r,g,b = 0,x,c
    elif hue < 300: r,g,b = x,0,c
    else: r,g,b = c,0,x

    return int(r*255), int(g*255), int(b*255)

def draw_glow_line(img, p1, p2, color):
    cv2.line(img, p1, p2, tuple(c//2 for c in color), 8)
    cv2.line(img, p1, p2, color, 4)

def draw_glow_joint(img, center, color):
    cv2.circle(img, center, 10, tuple(c//2 for c in color), -1)
    cv2.circle(img, center, 6, color, -1)
    cv2.circle(img, center, 3, (255,255,255), -1)

# ---------------- Streamlit Frame ----------------
frame_placeholder = st.empty()

start_time = time.time()
trail = []
MAX_TRAIL = 8

st.info("Press **STOP** in Streamlit to exit")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)

    h, w = frame.shape[:2]
    t = time.time() - start_time
    color = get_gradient_color(t)
    pulse = 0.8 + 0.2 * math.sin(t * 6)
    neon = tuple(int(c * pulse) for c in color)

    glow = np.zeros_like(frame)

    if results.pose_landmarks:
        lm = results.pose_landmarks.landmark
        pts = [(int((1-p.x)*w), int(p.y*h)) for p in lm]

        for i,j in POSE_CONNECTIONS:
            draw_glow_line(glow, pts[i], pts[j], neon)

        current = []
        for i,(x,y) in enumerate(pts):
            draw_glow_joint(glow, (x,y), neon)
            if i in KEY_JOINTS:
                current.append((x,y))

        trail.append(current)
        if len(trail) > MAX_TRAIL:
            trail.pop(0)

        for idx,pts in enumerate(trail):
            alpha = (idx+1)/len(trail)*0.4
            trail_color = tuple(int(c*alpha) for c in neon)
            for x,y in pts:
                cv2.circle(glow, (x,y), 4, trail_color, -1)

    output = cv2.addWeighted(frame, 0.7, glow, 0.6, 0)

    frame_placeholder.image(
        cv2.cvtColor(output, cv2.COLOR_BGR2RGB),
        channels="RGB"
    )

cap.release()
