import cv2
import mediapipe as mp
import math

class PoseDetector:
    def __init__(self):
        self.pose = mp.solutions.pose.Pose()
        self.mp_draw = mp.solutions.drawing_utils

    def find_pose(self, img):
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.pose.process(img_rgb)
        if self.results.pose_landmarks:
            self.mp_draw.draw_landmarks(
                img,
                self.results.pose_landmarks,
                mp.solutions.pose.POSE_CONNECTIONS
            )
        return img

    def find_position(self, img):
        lm_list = []
        if self.results.pose_landmarks:
            h, w, _ = img.shape
            for id, lm in enumerate(self.results.pose_landmarks.landmark):
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_list.append([id, cx, cy, lm.visibility])
        return lm_list


    def find_angle(self, p1, p2, p3, lm_list):
        x1, y1 = lm_list[p1][1:]
        x2, y2 = lm_list[p2][1:]
        x3, y3 = lm_list[p3][1:]

        angle = math.degrees(math.atan2(y3 - y2, x3 - x2) -
                             math.atan2(y1 - y2, x1 - x2))
        angle = abs(angle)
        if angle > 180:
            angle = 360 - angle
        return angle
