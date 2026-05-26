# main.py

from data_preprocessing import load_and_preprocess_data
from model_training import train_model
from model_testing import test_model

# Load data
X_train, X_test, y_train, y_test = load_and_preprocess_data()

# Train model
model = train_model(X_train, y_train)

# Test model
test_model(model, X_test, y_test)