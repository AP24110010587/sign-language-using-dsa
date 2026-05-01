import cv2
import mediapipe as mp
import numpy as np
import pickle
import os
from collections import deque, Counter

# ---------------- LOAD DATA ----------------
if not os.path.exists("gesture_db.pkl"):
    print("❌ Run collector.py first to create dataset")
    exit()

with open("gesture_db.pkl", "rb") as f:
    gesture_db = pickle.load(f)

print("Loaded dataset:")
for k, v in gesture_db.items():
    print(f"{k} → {len(v)} samples")

# ---------------- MEDIAPIPE ----------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
mp_draw = mp.solutions.drawing_utils

# ---------------- NORMALIZE ----------------
def normalize(hand):
    base_x = hand.landmark[0].x
    base_y = hand.landmark[0].y

    data = []
    for lm in hand.landmark:
        data.append(lm.x - base_x)
        data.append(lm.y - base_y)

    return data  # 42 values

# ---------------- KNN (SAFE + RELAXED) ----------------
def knn_predict(input_data, k=5):
    distances = []

    for label, samples in gesture_db.items():

        if len(samples) == 0:
            continue

        for sample in samples:

            if len(sample) != len(input_data):
                continue

            dist = np.linalg.norm(np.array(input_data) - np.array(sample))
            distances.append((dist, label))

    if len(distances) == 0:
        return "...", 999

    distances.sort(key=lambda x: x[0])

    top_k = distances[:k]
    labels = [l for _, l in top_k]

    final = Counter(labels).most_common(1)[0][0]

    return final, top_k[0][0]

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(0)

queue = deque(maxlen=5)   # faster response
word = ""
raw_pred = ""
distance = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        hand = result.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        data = normalize(hand)

        try:
            pred, dist = knn_predict(data)

            raw_pred = pred
            distance = dist

            # 🔥 RELAXED threshold (fix for empty words)
            if dist < 2.0:
                queue.append(pred)

            # 🔥 quicker stabilization
            if len(queue) >= 3:
                word = Counter(queue).most_common(1)[0][0]

            # DEBUG
            print("Pred:", pred, "Dist:", dist)

        except Exception as e:
            print("Error:", e)

    else:
        queue.clear()

    # ---------------- UI ----------------
    h, w = frame.shape[:2]

    cv2.rectangle(frame, (0, h-120), (w, h), (0,0,0), -1)

    cv2.putText(frame, f"Raw: {raw_pred}", (10, h-80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

    cv2.putText(frame, f"Word: {word}", (10, h-40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.putText(frame, f"Dist: {distance:.2f}", (250, h-40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    cv2.imshow("Sign Language DSA FINAL", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()