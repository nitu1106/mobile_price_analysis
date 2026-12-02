# Mobile Price Analysis — Project Documentation

## 1. Project Purpose
The project predicts a mobile phone's price range from its specifications.
The target column is `price_range`, with classes 0, 1, 2, and 3.

## 2. Dataset
- Input file: train.csv
- Target column: price_range
- The id column is excluded from model features if present.
- The model uses the numeric mobile specification columns.

## 3. System Architecture
User / Browser
    |
Streamlit Interface
    |
Load Dataset
    |
Random Forest Model
    |
Prediction and Metrics
    |
Local Application Log

## 4. Data Flow
1. The application reads train.csv.
2. It separates the target from the input features.
3. It removes the id column if present.
4. The Random Forest model is trained or reused from cache.
5. User-entered specifications are arranged into a DataFrame.
6. The model predicts a price-range class.
7. The app displays the result and records timing information.

## 5. Model Explanation
The application uses RandomForestClassifier.
A Random Forest combines multiple decision trees to make a prediction.
The output is a price-range class, not an exact market price.

Feature importance describes how the fitted model uses features.
It does not prove that a feature causes a particular price.

## 6. Monitoring
Task 85 records:
- Dataset loading time
- Model training time
- Prediction time
- Application events

The log file is named mobile_price_app.log.

Training-data accuracy is not a reliable estimate of performance on unseen data.
This example does not provide centralized monitoring or cloud cost tracking.

## 7. Testing
Run:
    python task86_testing.py

The tests check:
- Dataset rows and features
- Number of target classes
- Model prediction output
- Train/test workflow
- 100 repeated predictions

The repeated-prediction check is not a full concurrent stress test.

## 8. Installation
Keep train.csv and the Python files in the same folder.

Install packages:
    pip install -r requirements.txt

Run the monitoring application:
    streamlit run task85_monitoring.py

Run tests:
    python task86_testing.py

## 9. Troubleshooting
- If train.csv is missing, place it in the working folder.
- If price_range is missing, use the expected dataset or update the code.
- If a package is missing, install requirements in the active Python environment.
- The first app run may take longer because the model is trained.
- The log file appears after the app records an event.

## 10. Security and Limitations
Do not write passwords or private user information to logs.
This is a learning project, not a production monitoring system.