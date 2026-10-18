"""Small protocol regressions; full GPU equivalence is recorded in docs/detection.md."""

from pathlib import Path
import tempfile
import unittest

from cropvlm.detection.evaluation import evaluate_directories, inclusive_iou
from cropvlm.detection.postprocess import export_detections
from cropvlm.detection.prompts import TEMPLATES, cropvlm_prompts


class DetectionProtocolTests(unittest.TestCase):
    def evaluate(self, gt, detections):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "gt").mkdir()
            (root / "det").mkdir()
            for name, text in gt.items():
                (root / "gt" / (name + ".txt")).write_text(text)
            for name, text in detections.items():
                (root / "det" / (name + ".txt")).write_text(text)
            return evaluate_directories(root / "gt", root / "det")

    def test_nms_is_class_agnostic_and_export_is_quantized(self):
        predictions = [
            {"image_id": "fruit", "category_id": 1, "bbox": [0, 0, 10, 10], "score": 0.9123},
            {"image_id": "fruit", "category_id": 2, "bbox": [0, 0, 10, 10], "score": 0.8},
        ]
        groups = export_detections(predictions, ["dragon fruit", "banana"], image_ids=["empty"])
        self.assertEqual(groups["fruit"], ["dragon_fruit 0.91 0.00 0.00 10.00 10.00"])
        self.assertEqual(groups["empty"], [])

    def test_evaluator_counts_one_pixel_boxes(self):
        self.assertEqual(inclusive_iou([4, 4, 4, 4], [4, 4, 4, 4]), 1)
        result = self.evaluate({"a": "apple 4 4 4 4\n"}, {"a": "apple 0.50 4 4 4 4\n"})
        self.assertEqual([r["map_percent"] for r in result["results"]], [100, 100])

    def test_duplicate_predictions_and_score_ties(self):
        # Stable file order places the duplicated a-box ahead of the b true
        # positive at the same confidence. All-point AP is 5/6, not 1.
        result = self.evaluate(
            {"a": "apple 0 0 10 10\n", "b": "apple 0 0 10 10\n"},
            {"a": "apple 0.90 0 0 10 10\napple 0.50 0 0 10 10\n",
             "b": "apple 0.50 0 0 10 10\n"},
        )
        self.assertAlmostEqual(result["results"][0]["map_percent"], 100 * 5 / 6)

    def test_ground_truth_classes_without_predictions_contribute_zero(self):
        result = self.evaluate({"a": "apple 0 0 10 10\nbanana 20 20 30 30\n"},
                               {"a": "apple 0.90 0 0 10 10\n"})
        self.assertEqual(result["results"][0]["map_percent"], 50)

    def test_filename_extension_participates_in_score_tie_order(self):
        # 'a (1).txt' sorts before 'a.txt'; sorting bare stems reverses them.
        result = self.evaluate({"a": "apple 0 0 10 10\n", "a (1)": ""},
                               {"a": "apple 0.50 0 0 10 10\n",
                                "a (1)": "apple 0.50 0 0 10 10\n"})
        self.assertEqual(result["results"][0]["map_percent"], 50)

    def test_difficult_objects_do_not_create_false_positives(self):
        result = self.evaluate({"a": "apple 0 0 10 10 difficult\napple 20 20 30 30\n"},
                               {"a": "apple 0.99 0 0 10 10\napple 0.90 20 20 30 30\n"})
        self.assertEqual(result["results"][0]["map_percent"], 100)

    def test_missing_images_fail_instead_of_silently_evaluating_subset(self):
        with self.assertRaisesRegex(ValueError, "same nonempty image set"):
            self.evaluate({"a": "apple 0 0 10 10\n"}, {"b": ""})

    def test_invalid_category_and_path_are_rejected(self):
        for image_id, category in [("../escape", 1), ("a", 0), ("a", 2)]:
            with self.subTest(image_id=image_id, category=category), self.assertRaises(ValueError):
                export_detections([{"image_id": image_id, "category_id": category,
                                    "bbox": [0, 0, 10, 10], "score": 1}], ["apple"])

    def test_archived_prompt_punctuation_prefix_and_underscores(self):
        self.assertEqual(len(TEMPLATES), 63)
        prompts = cropvlm_prompts("snake_fruit")
        self.assertEqual(prompts[0], "There is snake_fruit in the scene.")
        self.assertEqual(prompts[2], "This is a photo of snake_fruit in the scene.")
        self.assertIn("This is an embroidered snake_fruit.", prompts)


if __name__ == "__main__":
    unittest.main()
