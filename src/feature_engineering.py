from sklearn.preprocessing import StandardScaler

# FEATURE ENGINEERING

def feature_engineering(X):

    # Feature Scaling

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    return X_scaled