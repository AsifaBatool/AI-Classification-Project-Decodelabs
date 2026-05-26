# AI Classification Project

## Overview

This project is a simple machine learning pipeline for classification using the Iris dataset. It demonstrates the end-to-end process of loading data, preprocessing it, training a model, and evaluating model performance.

The pipeline includes:

- loading and splitting data
- training a k-Nearest Neighbors (KNN) classifier
- saving the trained model
- evaluating the model on a test split

## Repository Structure

- `main.py` - Orchestrates the workflow: load data, train the model, and test the model.
- `data_preprocessing.py` - Loads the Iris dataset and splits it into training and testing sets.
- `model_training.py` - Trains a classification model and saves the trained model file.
- `model_testing.py` - Evaluates the trained model and prints accuracy and classification metrics.
- `dataset/` - Contains dataset files, including `iris_synthetic_data.csv`.
- `models/` - Stores the saved trained model file `trained_model.pkl`.

## Requirements

- Python 3.8+
- `pandas`
- `scikit-learn`
- `joblib`

## Installation

1. Create and activate a virtual environment (recommended):

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install pandas scikit-learn joblib
```

## Usage

Run the main script to execute the complete pipeline:

```bash
python main.py
```

This will:

- load the Iris dataset
- split it into training and test sets
- train a KNN classifier with `n_neighbors=5`
- save the trained model to `models/trained_model.pkl`
- print test accuracy and a classification report

## File Descriptions

### `main.py`

- Imports the functions for preprocessing, training, and testing.
- Executes the full pipeline in a single run.

### `data_preprocessing.py`

- Loads the Iris dataset using `sklearn.datasets.load_iris()`.
- Splits the data into training and test sets using `train_test_split()`.
- Returns `X_train`, `X_test`, `y_train`, and `y_test`.

### `model_training.py`

- Builds a `KNeighborsClassifier` with `n_neighbors=5`.
- Fits the model to training data.
- Saves the trained model with `joblib.dump()`.
- Returns the trained model instance.

### `model_testing.py`

- Uses the trained model to make predictions on the test set.
- Calculates accuracy with `accuracy_score()`.
- Prints a detailed classification report.

## Notes

- The current implementation uses `load_iris()` internally and does not read from `dataset/iris_synthetic_data.csv`.
- The saved model is stored in `models/trained_model.pkl`.

## Future Improvements

- Add support for reading from CSV files in `dataset/`.
- Add command-line arguments for choosing models, hyperparameters, or dataset sources.
- Add unit tests and logging to each module.
- Add better data preprocessing steps such as scaling, normalization, and feature selection.

## License

This project is provided as-is for educational purposes.
