"""Prediction from the fitted five-learner stacking ensemble."""
import numpy as np

def predict_peak_load(artifact, rows):
    weights = np.asarray(artifact['weights'])
    if len(artifact['models']) != 5 or weights.shape != (5,) or not np.isclose(weights.sum(), 1) or not np.all(weights >= 0):
        raise ValueError('Invalid ensemble configuration')
    return np.column_stack([model.predict(rows) for model in artifact['models']]) @ weights
