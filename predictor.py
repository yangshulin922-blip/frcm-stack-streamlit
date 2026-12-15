"""Prediction from the fitted three-learner ensemble in stage 06."""
from pathlib import Path
import joblib
import numpy as np
from scipy.special import softmax
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent

def gate(A, t, B):
    sc = StandardScaler().fit(A.mean(1, keepdims=True))
    F = sc.transform(A.mean(1, keepdims=True))
    V = sc.transform(B.mean(1, keepdims=True))
    k = softmax(-cdist(V, F, "sqeuclidean") / (2 * 0.035**2), axis=1)
    eff = 1 / (k * k).sum(1)
    L = k @ ((A - t[:, None]) ** 2)
    risk = (
        (eff / (eff + 20))[:, None]
        * (L - L.mean(1, keepdims=True))
        / (L.mean(1, keepdims=True) + 0.5)
    )
    w = softmax(-50 * risk, axis=1)
    return (B * w).sum(1), w



def predict_peak_load(artifact, rows):
    base_predictions = np.column_stack([
        model.predict(rows[:, features])
        for features, model in artifact["hist"]
    ])
    return gate(artifact["U"], artifact["t"], base_predictions)[0]
