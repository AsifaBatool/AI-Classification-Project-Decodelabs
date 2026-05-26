# model_training.py

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
import joblib

def train_model(X_train, y_train):

    model = KNeighborsClassifier(n_neighbors=5)

    model.fit(X_train, y_train)

    joblib.dump(model, "models/trained_model.pkl")

    return model