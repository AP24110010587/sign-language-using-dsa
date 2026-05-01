import numpy as np

class SignLanguageModel:
    def __init__(self, gesture_db):
        self.db = gesture_db  # HashMap: label → list of samples

    # Euclidean distance
    def distance(self, a, b):
        return np.linalg.norm(a - b)

    # Greedy nearest match
    def predict(self, sequence):
        current = np.mean(sequence, axis=0)

        best_label = None
        best_dist = float('inf')

        for label, samples in self.db.items():
            for sample in samples:
                dist = self.distance(current, sample)
                if dist < best_dist:
                    best_dist = dist
                    best_label = label

        confidence = max(0, 1 - best_dist)  # simple normalization
        return best_label, confidence