import os
import joblib

# SAVE MODEL


def save_model(model):

    os.makedirs('saved_models', exist_ok=True)

    joblib.dump(
        model,
        'saved_models/knn_model.pkl'
    )

    print("Model Saved Successfully")