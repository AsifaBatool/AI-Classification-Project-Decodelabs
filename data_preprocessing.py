# data_preprocessing.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris

def load_and_preprocess_data():

    iris = load_iris()

    X = iris.data
    y = iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.4,
        random_state=42
    )

    return X_train, X_test, y_train, y_test