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

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "coda_model.pkl"
)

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
# CAMERA
# ======================================================

camera = cv2.VideoCapture(0)


# ======================================================
# PREDICTION SMOOTHING
# ======================================================

prediction_history = deque(maxlen=7)

stable_prediction = "No Hand"
stable_confidence = 0.0


# ======================================================
# TOP 3 PREDICTIONS
# ======================================================

top_predictions = []


# ======================================================
# SENTENCE BUILDER
# ======================================================

sentence = ""

last_added_letter = None
letter_added = False


# ======================================================
# GENERATE VIDEO FRAMES
# ======================================================

def generate_frames():

    global sentence
    global last_added_letter
    global letter_added
    global stable_prediction
    global stable_confidence
    global top_predictions

    while True:

        success, frame = camera.read()

        if not success:
            break


        # ==================================================
        # ORIGINAL FRAME FOR AI
        # ==================================================

        original_frame = frame.copy()

        rgb = cv2.cvtColor(
            original_frame,
            cv2.COLOR_BGR2RGB
        )

        results = hands.process(rgb)


        # ==================================================
        # DEFAULT VALUES
        # ==================================================

        stable_prediction = "No Hand"
        stable_confidence = 0.0

        top_predictions = []


        # ==================================================
        # HAND DETECTED
        # ==================================================

        if results.multi_hand_landmarks:

            hand = results.multi_hand_landmarks[0]


            # --------------------------------------------------
            # DRAW LANDMARKS
            # --------------------------------------------------

            mp_draw.draw_landmarks(
                original_frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )


            # --------------------------------------------------
            # NORMALIZE LANDMARKS
            # --------------------------------------------------

            row = normalize_landmarks(hand)


            # --------------------------------------------------
            # MODEL PREDICTION
            # --------------------------------------------------

            probabilities = model.predict_proba(
                [row]
            )[0]


            # ==================================================
            # GET TOP 3
            # ==================================================

            sorted_indices = np.argsort(
                probabilities
            )[::-1]

            top_predictions = []

            for index in sorted_indices[:3]:

                label = model.classes_[index]

                confidence = (
                    probabilities[index] * 100
                )

                top_predictions.append(
                    (
                        label,
                        confidence
                    )
                )


            # ==================================================
            # BEST PREDICTION
            # ==================================================

            best_index = sorted_indices[0]

            current_prediction = (
                model.classes_[best_index]
            )

            current_confidence = (
                probabilities[best_index] * 100
            )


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
                        stable_prediction
                        != last_added_letter
                        and not letter_added
                    ):

                        sentence += (
                            stable_prediction
                        )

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

            top_predictions = []

            letter_added = False
            last_added_letter = None


        # ==================================================
        # MIRROR DISPLAY
        # ==================================================

        display_frame = cv2.flip(
            original_frame,
            1
        )


        # ==================================================
        # STABLE PREDICTION
        # ==================================================

        cv2.putText(
            display_frame,
            f"Prediction : {stable_prediction}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )


        # ==================================================
        # STABLE CONFIDENCE
        # ==================================================

        cv2.putText(
            display_frame,
            f"Confidence : {stable_confidence:.2f}%",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )


        # ==================================================
        # TOP 3 DIAGNOSTIC
        # ==================================================

        cv2.putText(
            display_frame,
            "Top 3:",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )


        y_position = 150

        for rank, (label, confidence) in enumerate(
            top_predictions,
            start=1
        ):

            text = (
                f"{rank}. {label} "
                f"{confidence:.1f}%"
            )

            cv2.putText(
                display_frame,
                text,
                (20, y_position),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            y_position += 30


        # ==================================================
        # SENTENCE
        # ==================================================

        cv2.putText(
            display_frame,
            f"Sentence : {sentence}",
            (20, 260),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )


        # ==================================================
        # DIAGNOSTIC MESSAGE
        # ==================================================

        cv2.putText(
            display_frame,
            "DIAGNOSTIC MODE",
            (20, 300),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 165, 255),
            2
        )


        # ==================================================
        # CONTROLS
        # ==================================================

        cv2.putText(
            display_frame,
            "SPACE: Space | BACKSPACE: Delete | C: Clear",
            (20, 430),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2
        )


        # ==================================================
        # ENCODE FRAME
        # ==================================================

        ret, buffer = cv2.imencode(
            ".jpg",
            display_frame
        )

        if not ret:
            continue

        frame_bytes = buffer.tobytes()


        # ==================================================
        # MJPEG STREAM
        # ==================================================

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + frame_bytes
            + b"\r\n"
        )


# ======================================================
# WEB STATUS FUNCTIONS
# ======================================================

def get_status():

    return {
        "prediction": stable_prediction,
        "confidence": float(
            stable_confidence
        ),
        "sentence": sentence,
        "camera": camera.isOpened()
    }


def add_space():

    global sentence

    if (
        sentence
        and not sentence.endswith(" ")
    ):
        sentence += " "


def delete_last():

    global sentence

    if sentence:
        sentence = sentence[:-1]


def clear_sentence():

    global sentence
    global last_added_letter
    global letter_added

    sentence = ""

    last_added_letter = None

    letter_added = False