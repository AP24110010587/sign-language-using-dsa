import numpy as np

gesture_db = {
    "hello": [],
    "thanks": [],
    "yes": [],
    "no": [],
    "iloveyou": []
}

np.save("gesture_db.npy", gesture_db)

print("✅ gesture_db.npy created correctly")