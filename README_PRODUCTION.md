
# Mobile Price Analysis – Production Deployment

## Project Description
This application predicts mobile phone price categories using a Random Forest Classifier.

## Technologies Used
- Python
- Streamlit
- Pandas
- Scikit-learn
- SQLite
- Logging
- Docker

## Installation

Install the required libraries:

pip install -r requirements.txt

## Run the Application

Make sure train.csv is in the same folder as the Python file.

Run:

streamlit run task90_production_app.py

The application will open in your browser.

## Monitoring Features

1. Prediction count: Counts total predictions.
2. Error detection: Records failed predictions.
3. Performance monitoring: Measures prediction time.
4. Usage analytics: Records prediction activity in SQLite.
5. Logging: Saves application events and errors.
6. Session tracking: Uses a unique ID for each browser session.

## Database

The application automatically creates:

usage_analytics.db

It stores prediction activity and monitoring information.

## Log File

The application automatically creates:

production_app.log

It stores application startup events, successful predictions and errors.

## Docker Deployment

Build the Docker image:

docker build -t mobile-price-app .

Run the container:

docker run -p 8501:8501 mobile-price-app

Open:

http://localhost:8501

## Future Improvements

- Add user authentication.
- Use a persistent production database.
- Add centralized monitoring and alerts.
- Track model accuracy using newly labelled data.
- Deploy using a cloud hosting platform.
