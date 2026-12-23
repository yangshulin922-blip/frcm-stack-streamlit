# FRCM–Concrete Bond Capacity Prediction

Run python -m streamlit run app.py with Python 3.12 and the packages in requirements.txt.
The model combines ANN, SVR, LightGBM, XGBoost and CatBoost with fixed weights.
The 510 records were randomly split into 357 training and 153 test records (seed 42).
Input limits and defaults are the training minima, maxima and medians.
Individual ranges do not guarantee that a combination is represented. Research use only.
