from src.data_preprocessing import load_data
from src.data_preprocessing import preprocess_data

from src.feature_engineering import feature_engineering

from src.model_training import train_model

from src.evaluation import evaluate_model

from src.save_model import save_model



# LOAD DATASET


df = load_data('data/Iris.csv')


# PREPROCESS DATA


X, y = preprocess_data(df)

# FEATURE ENGINEERING


X = feature_engineering(X)


# TRAIN MODEL


model, y_test, y_pred = train_model(X, y)


# EVALUATE MODEL


evaluate_model(y_test, y_pred)


# SAVE MODEL


save_model(model)

print("\nKNN Pipeline Completed Successfully")