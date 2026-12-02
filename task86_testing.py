import time
import unittest

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


def prepare_data():
    data = pd.read_csv("train.csv")

    if "price_range" not in data.columns:
        raise ValueError("train.csv must contain a price_range column.")

    X = data.drop(columns=["price_range", "id"], errors="ignore")
    X = X.select_dtypes(include="number")
    X = X.fillna(X.median())

    y = data["price_range"]

    return data, X, y


class MobilePriceTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.data, cls.X, cls.y = prepare_data()

        cls.model = RandomForestClassifier(
            n_estimators=40,
            random_state=42,
            n_jobs=-1
        )
        cls.model.fit(cls.X, cls.y)

    def test_dataset_has_rows_and_features(self):
        self.assertGreater(len(self.data), 0)
        self.assertGreater(self.X.shape[1], 0)

    def test_target_has_multiple_classes(self):
        self.assertGreaterEqual(self.y.nunique(), 2)

    def test_prediction_is_valid_class(self):
        prediction = self.model.predict(self.X.iloc[[0]])

        self.assertEqual(len(prediction), 1)
        self.assertIn(prediction[0], list(self.model.classes_))

    def test_train_test_workflow(self):
        X_train, X_test, y_train, y_test = train_test_split(
            self.X,
            self.y,
            test_size=0.2,
            random_state=42,
            stratify=self.y
        )

        model = RandomForestClassifier(
            n_estimators=25,
            random_state=42,
            n_jobs=-1
        )

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        score = accuracy_score(y_test, predictions)

        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)

    def test_100_repeated_predictions(self):
        start = time.perf_counter()

        for _ in range(100):
            self.model.predict(self.X.iloc[[0]])

        elapsed = time.perf_counter() - start

        print(f"100 repeated predictions: {elapsed:.4f} seconds")
        self.assertGreater(elapsed, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)