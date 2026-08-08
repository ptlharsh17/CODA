import cv2
import mediapipe as mp
import csv
import os
from vision.utils.normalizer import normalize_landmarks

# =====================================
# SETTINGS
# =====================================

DATASET_FOLDER = "dataset"

os.makedirs(DATASET_FOLDER, exist_ok=True)

current_label = "A"

# =====================================
# MEDIAPIPE
# =====================================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

camera = cv2.VideoCapture(0)

print("CODA Smart Dataset Collector Started")

# =====================================
# MAIN LOOP
# =====================================

while True:

    success, frame = camera.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    csv_file = os.path.join(DATASET_FOLDER, f"{current_label}.csv")

    sample_count = 0

    if os.path.exists(csv_file):
        with open(csv_file, "r") as f:
            sample_count = sum(1 for _ in f)

    # ---------- TEXT ----------

    cv2.putText(
        frame,
        f"Label : {current_label}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    cv2.putText(
        frame,
        f"Samples : {sample_count}",
        (20,80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255,0,0),
        2
    )

    cv2.putText(
        frame,
        "A-Z : Change Label",
        (20,120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255,255,255),
        2
    )

    cv2.putText(
        frame,
        "S : Save   Q : Quit",
        (20,155),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255,255,255),
        2
    )

    detected_landmarks = None

    if results.multi_hand_landmarks:

        detected_landmarks = results.multi_hand_landmarks[0]

        mp_draw.draw_landmarks(
            frame,
            detected_landmarks,
            mp_hands.HAND_CONNECTIONS
        )

    cv2.imshow("CODA Smart Dataset Collector", frame)

    key = cv2.waitKey(1) & 0xFF

    # Quit
    if key == ord("q"):
        break

    # Save sample
    elif key == ord("s"):

        if detected_landmarks is not None:

            row = normalize_landmarks(detected_landmarks)

            with open(csv_file, "a", newline="") as file:

                writer = csv.writer(file)

                writer.writerow(row)

            print(f"Saved {current_label} sample #{sample_count+1}")

    # Change label (A-Z)
    elif ord("a") <= key <= ord("z"):

        current_label = chr(key).upper()

        print(f"Current Label -> {current_label}")

camera.release()
hands.close()
cv2.destroyAllWindows()