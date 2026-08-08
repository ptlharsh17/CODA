import os
import csv
import cv2
import mediapipe as mp

from vision.utils.normalizer import normalize_landmarks

# ======================================================
# PATHS
# ======================================================

TRAIN_PATH = r"C:\CODA\datasets\asl-alphabets\asl_alphabet_train\asl_alphabet_train"
OUTPUT_PATH = "dataset"

os.makedirs(OUTPUT_PATH, exist_ok=True)

# ======================================================
# MEDIAPIPE
# ======================================================

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.5
)

# ======================================================
# PROCESS DATASET
# ======================================================

total_images = 0
successful = 0
failed = 0

for label in sorted(os.listdir(TRAIN_PATH)):

    label_folder = os.path.join(TRAIN_PATH, label)

    if not os.path.isdir(label_folder):
        continue

    print(f"\nProcessing {label}...")

    csv_path = os.path.join(OUTPUT_PATH, f"{label}.csv")

    with open(csv_path, "w", newline="") as csv_file:

        writer = csv.writer(csv_file)

        image_files = [
            f for f in os.listdir(label_folder)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        for index, image_name in enumerate(image_files, start=1):

            image_path = os.path.join(label_folder, image_name)

            image = cv2.imread(image_path)

            if image is None:
                failed += 1
                continue

            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            results = hands.process(rgb)

            total_images += 1

            if results.multi_hand_landmarks:

                landmarks = results.multi_hand_landmarks[0]

                row = normalize_landmarks(landmarks)

                writer.writerow(row)

                successful += 1

            else:

                failed += 1

            if index % 500 == 0 or index == len(image_files):
                print(f"   {index}/{len(image_files)} images")

hands.close()

print("\n==============================")
print("Dataset Extraction Finished")
print("==============================")
print(f"Total Images : {total_images}")
print(f"Successful   : {successful}")
print(f"Failed       : {failed}")

if total_images > 0:
    print(f"Success Rate : {(successful/total_images)*100:.2f}%")