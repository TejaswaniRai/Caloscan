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
        food101 = [("cheesecake", 0.87), ("pizza", 0.08)]

        selected, source = select_food_predictions(
            food101, [("matchstick", 0.42), ("Granny Smith", 0.1)]
        )

        self.assertEqual(selected, food101)
        self.assertEqual(source, "Food-101 dish classifier")

    def test_low_confidence_produce_guess_does_not_override_food101(self):
        food101 = [("cheesecake", 0.87)]

        selected, source = select_food_predictions(
            food101, [("Granny Smith", 0.14)]
        )

        self.assertEqual(selected, food101)
        self.assertEqual(source, "Food-101 dish classifier")

    def test_low_food101_confidence_returns_unknown_instead_of_forced_guess(self):
        selected, source = select_food_predictions(
            [("cheesecake", 0.49), ("pizza", 0.3)],
            [("matchstick", 0.42)],
        )

        self.assertEqual(selected, [])
        self.assertEqual(source, "Unknown food")

    def test_strong_model_disagreement_returns_unknown(self):
        selected, source = select_food_predictions(
            [("escargots", 0.9), ("clam_chowder", 0.043), ("macarons", 0.018)],
            [("French Loaf", 0.694), ("Mortar", 0.07), ("Dough", 0.032)],
        )

        self.assertEqual(selected, [])
        self.assertEqual(source, "Unknown food")

    def test_matching_high_confidence_model_labels_keep_food101_prediction(self):
        selected, source = select_food_predictions(
            [("pizza", 0.9), ("hamburger", 0.04)],
            [("Pizza", 0.72), ("plate", 0.1)],
        )

        self.assertEqual(selected, [("pizza", 0.9), ("hamburger", 0.04)])
        self.assertEqual(source, "Food-101 dish classifier")

    def test_food101_confidence_threshold_is_inclusive(self):
        selected, source = select_food_predictions(
            [("cheesecake", 0.5)],
            [("matchstick", 0.42)],
        )

        self.assertEqual(selected, [("cheesecake", 0.5)])
        self.assertEqual(source, "Food-101 dish classifier")

    def test_potato_is_mapped_to_its_nutrition_label(self):
        selected, source = select_food_predictions(
            [("cheesecake", 0.87)],
            [("Potato", 0.8)],
        )

        self.assertEqual(selected, [("potato", 0.8)])
        self.assertEqual(source, "ImageNet produce check")

    def test_produce_in_imagenet_fourth_place_overrides_food101_dish_guess(self):
        selected, source = select_food_predictions(
            [("escargots", 0.91)],
            [
                ("matchstick", 0.3),
                ("corkscrew", 0.25),
                ("acorn", 0.2),
                ("potato", 0.18),
                ("bell pepper", 0.08),
            ],
        )

        self.assertEqual(selected, [("potato", 0.18)])
        self.assertEqual(source, "ImageNet produce check")

    def test_known_produce_mapping_returns_up_to_three_mapped_alternatives(self):
        selected, source = select_food_predictions(
            [("cheesecake", 0.87)],
            [
                ("Cucumber", 0.42),
                ("Head Cabbage", 0.3),
                ("Cauliflower", 0.2),
                ("matchstick", 0.05),
            ],
        )

        self.assertEqual(
            selected,
            [("cucumber", 0.42), ("cabbage", 0.3), ("cauliflower", 0.2)],
        )
        self.assertEqual(source, "ImageNet produce check")


if __name__ == "__main__":
    unittest.main()
