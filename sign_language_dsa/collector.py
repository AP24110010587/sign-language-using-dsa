import cv2
import mediapipe as mp
import pickle
from gesture_db import gesture_db

mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
mp_draw = mp.solutions.drawing_utils


def normalize(hand):
    base_x = hand.landmark[0].x
    base_y = hand.landmark[0].y

    data = []
    for lm in hand.landmark:
        data.append(lm.x - base_x)
        data.append(lm.y - base_y)

    return data  # 42 values


cap = cv2.VideoCapture(0)

label = input("Enter gesture name: ")

if label not in gesture_db:
    print("❌ Invalid label")
    exit()

print("Collecting... show your hand. Press Q to stop")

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
        gesture_db[label].append(data)

        cv2.putText(frame, f"Collecting {label}", (10,50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("Collector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# SAVE DATA
with open("gesture_db.pkl", "wb") as f:
    pickle.dump(gesture_db, f)

print("✅ Saved gesture_db.pkl")

cap.release()
cv2.destroyAllWindows()