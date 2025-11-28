import cv2
import numpy as np

# ---------------- STEP 3: FIX ANGLE CALCULATION ----------------
def get_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    cosine = np.dot(ba, bc) / (np.linalg.norm(ba)*np.linalg.norm(bc))
    cosine = np.clip(cosine, -1, 1)
    angle = np.degrees(np.arccos(cosine))
    return angle

def landmarks_list_to_array(landmark_list, image_shape):
    rows, cols, _ = image_shape

    if landmark_list is None:
        return None

    return np.asarray([(lmk.x * cols, lmk.y * rows)
                       for lmk in landmark_list.landmark])


def label_params(frame, params, coords):

    if coords is None:
        return

    params = params * 180/3.14159265

    neck = (coords[11]+coords[12])/2
    # print(neck)
    cv2.putText(frame, str(np.round(params[0], 2)), (int(neck[0]), int(neck[1]) + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    knee = (coords[25] + coords[26]) / 2
    # print(knee)
    cv2.putText(frame, str(np.round(params[1], 2)), (int(knee[0]), int(knee[1]) - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    hip = (coords[23]+coords[24])/2
    # print(hip)
    cv2.putText(frame, str(np.round(params[2], 2)), (int(hip[0]), int(hip[1]) - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    ankle = (coords[27] + coords[28]) / 2
    # print(ankle)
    cv2.putText(frame, str(np.round(params[3], 2)), (int(ankle[0]), int(ankle[1]) - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    y_knee = (coords[25] + coords[26]) / 2
    # print(y_knee)
    cv2.putText(frame, str(np.round(params[4], 2)), (int(y_knee[0]), int(y_knee[1]) - 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)


def label_final_results(image, label):
    expanded_labels = {
        "c": "Correct Form",
        "k": "Knee Ahead, push your butt out",
        "h": "Back Wrongly Positioned, keep your chest up",
        "r": "Back Wrongly Positioned, keep your chest up",
        "x": "Correct Depth"
    }

    image_width, image_height, _ = image.shape

    label_list = [character for character in label]
    described_label = list(map(lambda x: expanded_labels[x], label_list))

    color = (42, 210, 48) if "c" in label_list else (13, 13, 205)

    cv2.rectangle(image,
        (0, 0), (image_height, 74),
        color,
        -1
    )

    cv2.putText(
        image, "   "+" + ".join(word for word in described_label),
        (0, 43),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )
import math

def calculate_angle(a, b, c):
    """Returns the angle (in degrees) at point b formed by points a-b-c."""
    ang = math.degrees(
        math.atan2(c[1] - b[1], c[0] - b[0]) -
        math.atan2(a[1] - b[1], a[0] - b[0])
    )
    ang = abs(ang)
    if ang > 180:
        ang = 360 - ang
    return ang


def check_badminton_ready(lm_list):
    """
    Checks if player is in a badminton ready position:
    - Knees slightly bent (angle 150–170°)
    - Back fairly straight (shoulder-hip-knee angle 150–180°)
    - Feet apart (distance threshold)
    """
    if not lm_list or len(lm_list) < 29:
        return ["wrong: Person not fully detected"]

    # Extract key landmarks
    left_hip = lm_list[23][1:]
    right_hip = lm_list[24][1:]
    left_knee = lm_list[25][1:]
    right_knee = lm_list[26][1:]
    left_ankle = lm_list[27][1:]
    right_ankle = lm_list[28][1:]
    left_shoulder = lm_list[11][1:]
    right_shoulder = lm_list[12][1:]

    feedback = []

    # 1️⃣ Knee bend check
    left_knee_angle = calculate_angle(left_hip, left_knee, left_ankle)
    right_knee_angle = calculate_angle(right_hip, right_knee, right_ankle)

    if 150 <= left_knee_angle <= 170 and 150 <= right_knee_angle <= 170:
        feedback.append("pass: Knees slightly bent")
    else:
        feedback.append("wrong: Bend knees slightly more")

    # 2️⃣ Back posture check
    back_angle_left = calculate_angle(left_shoulder, left_hip, left_knee)
    back_angle_right = calculate_angle(right_shoulder, right_hip, right_knee)
    avg_back_angle = (back_angle_left + back_angle_right) / 2

    if 150 <= avg_back_angle <= 180:
        feedback.append("pass: Back straight")
    else:
        feedback.append("wrong: Straighten your back")

    # 3️⃣ Foot distance check
    foot_distance = abs(left_ankle[0] - right_ankle[0])
    if foot_distance > 100:  # adjust this threshold as needed
        feedback.append("pass: Feet shoulder-width apart")
    else:
        feedback.append("wrong: Spread your feet slightly wider")

    return feedback
