import cv2
from pose_module import PoseDetector
from excercise_logic import check_badminton_ready 
from gym_logic import check_posture                 



# --------------- SETTINGS ---------------
mode = "gym"           # Change to "badminton" or "gym"
current_exercise = "squat"  # Used only in gym mode
# ----------------------------------------

cap = cv2.VideoCapture(0)
detector = PoseDetector()
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)    #correct frame size (update)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

while True:
    success, img = cap.read()
    if not success:
        break
    img = cv2.flip(img, 1)              #flipped cam(update)
    img = detector.find_pose(img)
    lm_list = detector.find_position(img)

    if lm_list:
        # ---------------- BADMINTON MODE ----------------
        if mode == "badminton":
            feedback = check_badminton_ready(lm_list)

            # Handle both string and list feedback gracefully
            if isinstance(feedback, str):
                cv2.putText(img, feedback, (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            elif isinstance(feedback, list):
                y = 40
                for msg in feedback:
                    cv2.putText(img, msg, (10, y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    y += 30

        # ---------------- GYM MODE ----------------
        elif mode == "gym":
            feedback = check_posture(current_exercise, lm_list)

            y = 40
            for msg in feedback:
                color = (0, 255, 0) if "pass" in msg else (0, 0, 255)
                cv2.putText(img, msg, (10, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                y += 30

    window_title = "Badminton Posture Check" if mode == "badminton" else f"{current_exercise.capitalize()} Posture Check"
    cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)  # allows resizing
    cv2.setWindowProperty(window_title, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN) #cross out(update)
    cv2.imshow(window_title, img)

    # press 'q' to quit
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:
        break
    if cv2.getWindowProperty(window_title, cv2.WND_PROP_VISIBLE) < 1:
        break


cap.release()
cv2.destroyAllWindows()
