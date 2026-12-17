import unittest

from inference import select_food_predictions


class PredictionSelectionTests(unittest.TestCase):
    def test_known_produce_prediction_overrides_food101_dish_guess(self):
        selected, source = select_food_predictions(
            [("cheesecake", 0.37), ("apple_pie", 0.11)],
            [("Granny Smith", 0.82), ("banana", 0.07)],
        )

        self.assertEqual(selected, [("apple", 0.82)])
        self.assertEqual(source, "ImageNet produce check")

    def test_unknown_imagenet_class_keeps_food101_predictions(self):
        food101 = [("cheesecake", 0.37)]

        selected, source = select_food_predictions(
            food101, [("matchstick", 0.42), ("Granny Smith", 0.1)]
        )

        self.assertEqual(selected, food101)
        self.assertEqual(source, "Food-101 dish classifier")

    def test_low_confidence_produce_guess_does_not_override_food101(self):
        food101 = [("cheesecake", 0.37)]

        selected, source = select_food_predictions(
            food101, [("Granny Smith", 0.14)]
        )

        self.assertEqual(selected, food101)
        self.assertEqual(source, "Food-101 dish classifier")


if __name__ == "__main__":
    unittest.main()
