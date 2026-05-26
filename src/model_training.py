from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV

# TRAIN MODEL

def train_model(X, y):

    # Train Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Hyperparameter Tuning
    params = {
        'n_neighbors': [3,5,7,9],
        'weights': ['uniform', 'distance'],
        'metric': ['euclidean', 'manhattan']
    }

    knn = KNeighborsClassifier()

    grid_search = GridSearchCV(
        knn,
        params,
        cv=5,
        scoring='accuracy'
    )

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_

    y_pred = best_model.predict(X_test)

    print("Best Parameters:")
    print(grid_search.best_params_)

    return best_model, y_test, y_pred