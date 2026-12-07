"""Inference-only definition of the archived FittedStack class.

The class and base-model order match the training implementation exactly.
No training data, model fitting, or data scaling is performed here.
"""
import numpy as np

BASES = ['ANN', 'SVR', 'LightGBM', 'XGBoost', 'CatBoost']

class FittedStack:
    def __init__(self,bases,meta):self.bases=bases;self.meta=meta
    def transform(self,x):return np.column_stack([self.bases[n].predict(x) for n in BASES])
    def predict(self,x):return self.meta.predict(self.transform(x))
