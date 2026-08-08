import cv2
import mediapipe as mp
import csv
import os
from vision.utils.normalizer import normalize_landmarks

# ==========================================
# CODA DATASET COLLECTOR
# ==========================================

LABEL = "A"

DATASET_FOLDER = "dataset"

os.makedirs(DATASET_FOLDER, exist_ok=True)

CSV_FILE = os.path.join(
    DATASET_FOLDER,
    f"{LABEL}.csv"
)


# ==========================================
# COUNT EXISTING SAMPLES
# ==========================================

sample_count = 0

if os.path.exists(CSV_FILE):

    with open(CSV_FILE, "r", newline="") as file:
        reader = csv.reader(file)
        sample_count = sum(1 for row in reader)


# ==========================================
# MEDIAPIPE SETUP
# ==========================================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


# ==========================================
# CAMERA SETUP
# ==========================================

camera = cv2.VideoCapture(0)

if not camera.isOpened():

    print("ERROR: Camera could not be opened.")
    exit()


# ==========================================
# INSTRUCTIONS
# ==========================================

print()
print("====================================")
print("        CODA Dataset Collector")
print("====================================")
print()

print(f"Current Label: {LABEL}")

print()
print("Press S to save sample")
print("Press Q to quit")

print()
print("====================================")
print()


# ==========================================
# MAIN LOOP
# ==========================================

while True:

    success, frame = camera.read()

    if not success:
        print("ERROR: Could not read camera frame.")
        break


    # Mirror camera
    frame = cv2.flip(frame, 1)


    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    # Process hand
    results = hands.process(rgb_frame)


    # ======================================
    # DISPLAY INFORMATION
    # ======================================

    cv2.putText(
        frame,
        f"Label: {LABEL}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )


    cv2.putText(
        frame,
        f"Samples: {sample_count}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 0, 0),
        2
    )


    # ======================================
    # HAND DETECTION
    # ======================================

    detected_landmarks = None

    if results.multi_hand_landmarks:

        detected_landmarks = results.multi_hand_landmarks[0]

        mp_draw.draw_landmarks(
            frame,
            detected_landmarks,
            mp_hands.HAND_CONNECTIONS
        )


        cv2.putText(
            frame,
            "HAND DETECTED",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    else:

        cv2.putText(
            frame,
            "NO HAND",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )


    # ======================================
    # SHOW CAMERA
    # ======================================

    cv2.imshow(
        "CODA Dataset Collector",
        frame
    )


    # ======================================
    # KEYBOARD INPUT
    # ======================================

    key = cv2.waitKey(1) & 0xFF


    # Quit
    if key == ord("q"):
        break


    # Save sample
    if key == ord("s"):

        if detected_landmarks is None:

            print(
                "No hand detected. Sample NOT saved."
            )

            continue


        # ==================================
        # CREATE LANDMARK ROW
        # ==================================

        row = normalize_landmarks(detected_landmarks)


        # ==================================
        # SAVE TO CSV
        # ==================================

        with open(
            CSV_FILE,
            "a",
            newline=""
        ) as file:

            writer = csv.writer(file)

            writer.writerow(row)


        sample_count += 1

        print(
            f"Saved {LABEL} sample #{sample_count}"
        )


# ==========================================
# CLEANUP
# ==========================================

camera.release()

hands.close()

cv2.destroyAllWindows()

print()
print("CODA Dataset Collector Closed.")