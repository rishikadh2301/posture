import cv2
import numpy as np
from pose_module import PoseDetector  # assuming you have your PoseDetector class ready

def is_visible(lm):
    return lm[3] > 0.5   # Mediapipe confidence > 50%

detector = PoseDetector()

# Helper to calculate angle between 3 points
def get_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    ab = a - b
    cb = c - b
    radians = np.arccos(np.clip(np.dot(ab, cb) / (np.linalg.norm(ab) * np.linalg.norm(cb)), -1.0, 1.0))
    return np.degrees(radians)

# Check posture function for each exercise
def check_posture(exercise, lm_list):
    feedback = []

    if not lm_list:
        return ["No person detected"]

    # Landmark indices
    L_SHOULDER, L_ELBOW, L_WRIST = 11, 13, 15
    L_HIP, L_KNEE, L_ANKLE = 23, 25, 27
    R_SHOULDER, R_ELBOW, R_WRIST = 12, 14, 16
    R_HIP, R_KNEE, R_ANKLE = 24, 26, 28

    # Check if key joints are actually visible (no fake knees)
    if not (is_visible(lm_list[L_HIP]) and is_visible(lm_list[L_KNEE]) and is_visible(lm_list[L_ANKLE])):
        return ["Move back / Knees not fully visible"]

    if not (is_visible(lm_list[R_HIP]) and is_visible(lm_list[R_KNEE]) and is_visible(lm_list[R_ANKLE])):
        return ["Move back / Legs not visible"]

    # ------------------- Bench Press -------------------
    if exercise == "bench":
        elbow_angle = get_angle(lm_list[L_SHOULDER][1:], lm_list[L_ELBOW][1:], lm_list[L_WRIST][1:])
        shoulder_angle = get_angle(lm_list[L_ELBOW][1:], lm_list[L_SHOULDER][1:], lm_list[L_HIP][1:])

        if 75 <= elbow_angle <= 90:
            feedback.append("wrong Elbow angle good")
        else:
            feedback.append(f"wrong Elbow angle = {int(elbow_angle)}° (Keep between 75–90°)")

        if 60 <= shoulder_angle <= 75:
            feedback.append("pass: Shoulder position safe")
        else:
            feedback.append(f"wrong Shoulder angle = {int(shoulder_angle)}° (Keep between 60–75°)")

    # ------------------- Squat -------------------
    elif exercise == "squat":
        # Back alignment
        back_angle = get_angle(lm_list[L_SHOULDER][1:], lm_list[L_HIP][1:], lm_list[L_ANKLE][1:])
        if 140 <= back_angle <= 160:
            feedback.append("pass: Back straight")
        else:
            feedback.append(f"Fix: Back not straight = {int(back_angle)}°")

        # Knee angle
        knee_angle = get_angle(lm_list[L_HIP][1:], lm_list[L_KNEE][1:], lm_list[L_ANKLE][1:])
        if 80 <= knee_angle <= 100:
            feedback.append("pass: Knee depth good")
        else:
            feedback.append(f"wrong Knee angle = {int(knee_angle)}° (Target 80–100°)")

        # Hip angle
        hip_angle = get_angle(lm_list[L_SHOULDER][1:], lm_list[L_HIP][1:], lm_list[L_KNEE][1:])
        if 100 <= hip_angle <= 120:
            feedback.append("pass: Hip engagement correct")
        else:
            feedback.append(f"wrong Hip angle = {int(hip_angle)}° (Target 100–120°)")

    # ------------------- Weightlifting -------------------
    elif exercise == "weightlifting":
        # Back angle
        back_angle = get_angle(lm_list[L_SHOULDER][1:], lm_list[L_HIP][1:], lm_list[L_ANKLE][1:])
        if 30 <= back_angle <= 45:
            feedback.append("pass: Back angle neutral")
        else:
            feedback.append(f"wrong Back angle = {int(back_angle)}° (Keep 30–45°)")

        # Hip angle
        hip_angle = get_angle(lm_list[L_SHOULDER][1:], lm_list[L_HIP][1:], lm_list[L_KNEE][1:])
        if 60 <= hip_angle <= 80:
            feedback.append("pass: Hip setup correct")
        else:
            feedback.append(f"wrong Hip angle = {int(hip_angle)}° (Target 60–80°)")

    return feedback
