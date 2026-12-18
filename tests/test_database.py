import tempfile
import unittest
from pathlib import Path

from database import (
    calculate_calories,
    get_nutrition,
    get_recent_predictions,
    initialize_database,
    list_nutrition,
    record_prediction,
    update_nutrition,
)


class DatabaseTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "test.sqlite3"
        initialize_database(self.database_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_initialization_seeds_food101_and_produce_records(self):
        records = list_nutrition(self.database_path)
        self.assertEqual(len(records), 133)
        self.assertEqual(
            get_nutrition("Apple Pie", self.database_path)["food_label"], "apple_pie"
        )
        self.assertEqual(get_nutrition("apple", self.database_path)["food_label"], "apple")
        self.assertEqual(
            get_nutrition("cabbage", self.database_path)["kcal_per_100g"], 25
        )
        self.assertEqual(
            get_nutrition("cauliflower", self.database_path)["kcal_per_100g"], 25
        )
        self.assertEqual(
            get_nutrition("cucumber", self.database_path)["kcal_per_100g"], 15
        )
        self.assertEqual(
            get_nutrition("potato", self.database_path)["kcal_per_100g"], 77
        )
        apple_kcal = get_nutrition("apple", self.database_path)["kcal_per_100g"]
        self.assertEqual(calculate_calories(100, apple_kcal), 52.0)

    def test_calorie_estimation_uses_portion_weight(self):
        self.assertEqual(calculate_calories(250, 200), 500.0)

    def test_calorie_estimation_rejects_non_positive_inputs(self):
        with self.assertRaises(ValueError):
            calculate_calories(0, 200)
        with self.assertRaises(ValueError):
            calculate_calories(100, 0)

    def test_custom_nutrition_value_and_prediction_history_persist(self):
        update_nutrition("pizza", 275, self.database_path)
        self.assertEqual(get_nutrition("pizza", self.database_path)["kcal_per_100g"], 275)
        record_prediction("pizza", 0.91, 250, 687.5, self.database_path)
        history = get_recent_predictions(database_path=self.database_path)
        self.assertEqual(history[0]["food_label"], "pizza")
        self.assertEqual(history[0]["estimated_kcal"], 687.5)


if __name__ == "__main__":
    unittest.main()
