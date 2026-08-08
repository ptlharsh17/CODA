import os
import cv2
import joblib
import mediapipe as mp
import numpy as np
from collections import deque, Counter

from vision.utils.normalizer import normalize_landmarks

# ======================================================
# LOAD MODEL
# ======================================================

MODEL_PATH = os.path.join("models", "coda_model.pkl")

model = joblib.load(MODEL_PATH)

# ======================================================
# MEDIAPIPE
# ======================================================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ======================================================
# PREDICTION SMOOTHING
# ======================================================

prediction_history = deque(maxlen=7)

stable_prediction = "No Hand"
stable_confidence = 0.0

# ======================================================
# SENTENCE
# ======================================================

sentence = ""

last_added_letter = None
letter_added = False

# ======================================================
# CAMERA
# ======================================================

camera = cv2.VideoCapture(0)

print("======================================")
print("          CODA AI Started")
print("======================================")
print("Prediction smoothing: ON")
print("Sentence builder: ON")
print("--------------------------------------")
print("SPACE = Add Space")
print("BACKSPACE = Delete")
print("C = Clear Sentence")
print("Q = Quit")
print("======================================")

while True:

    success, frame = camera.read()

    if not success:
        print("Failed to read camera.")
        break

    # ==================================================
    # AI PROCESSING
    # ==================================================

    original_frame = frame.copy()

    rgb = cv2.cvtColor(
        original_frame,
        cv2.COLOR_BGR2RGB
    )

    results = hands.process(rgb)

    current_prediction = None
    current_confidence = 0.0

    # ==================================================
    # HAND DETECTED
    # ==================================================

    if results.multi_hand_landmarks:

        hand = results.multi_hand_landmarks[0]

        mp_draw.draw_landmarks(
            original_frame,
            hand,
            mp_hands.HAND_CONNECTIONS
        )

        # Normalize landmarks
        row = normalize_landmarks(hand)

        # Model prediction
        probabilities = model.predict_proba([row])[0]

        best_index = np.argmax(probabilities)

        current_prediction = model.classes_[best_index]

        current_confidence = probabilities[best_index] * 100

        # ==================================================
        # SMOOTHING
        # ==================================================

        if current_confidence >= 45:

            prediction_history.append(
                current_prediction
            )

            counts = Counter(
                prediction_history
            )

            most_common_prediction, count = (
                counts.most_common(1)[0]
            )

            if count >= 4:

                stable_prediction = (
                    most_common_prediction
                )

                stable_confidence = (
                    current_confidence
                )

        # ==================================================
        # ADD LETTER
        # ==================================================

        if (
            stable_prediction != "No Hand"
            and stable_prediction != "Uncertain"
            and stable_prediction != last_added_letter
        ):

            if not letter_added:

                sentence += stable_prediction

                last_added_letter = (
                    stable_prediction
                )

                letter_added = True

    else:

        # ==================================================
        # HAND REMOVED
        # ==================================================

        prediction_history.clear()

        stable_prediction = "No Hand"
        stable_confidence = 0.0

        letter_added = False
        last_added_letter = None

    # ==================================================
    # DISPLAY
    # ==================================================

    display_frame = cv2.flip(
        original_frame,
        1
    )

    cv2.putText(
        display_frame,
        f"Prediction : {stable_prediction}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        display_frame,
        f"Confidence : {stable_confidence:.2f}%",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 0),
        2
    )

    cv2.putText(
        display_frame,
        "Smoothing : ON",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # ==================================================
    # SENTENCE
    # ==================================================

    cv2.putText(
        display_frame,
        f"Sentence : {sentence}",
        (20, 170),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    # ==================================================
    # CONTROLS
    # ==================================================

    cv2.putText(
        display_frame,
        "SPACE: Space | BACKSPACE: Delete | C: Clear",
        (20, 420),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    cv2.putText(
        display_frame,
        "Q: Quit",
        (20, 450),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 255),
        2
    )

    cv2.imshow(
        "CODA AI Prediction",
        display_frame
    )

    # ==================================================
    # KEYBOARD CONTROLS
    # ==================================================

    key = cv2.waitKey(1) & 0xFF

    # Quit
    if key == ord("q"):
        break

    # Add space
    elif key == ord(" "):
        if sentence and not sentence.endswith(" "):
            sentence += " "

    # Delete last character
    elif key == 8:
        if sentence:
            sentence = sentence[:-1]

    # Clear sentence
    elif key == ord("c"):
        sentence = ""

# ======================================================
# CLEANUP
# ======================================================

camera.release()
hands.close()
cv2.destroyAllWindows()