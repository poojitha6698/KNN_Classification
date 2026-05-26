import pandas as pd

# LOAD DATASET


def load_data(path):

    df = pd.read_csv(path)

    return df

# PREPROCESS DATA


def preprocess_data(df):

    # Drop unnecessary column
    df = df.drop('Id', axis=1)

    # Features
    X = df.drop('Species', axis=1)

    # Target
    y = df['Species']

    return X, y