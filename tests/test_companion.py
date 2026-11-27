import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image
import torch
from torch.utils.data import DataLoader, TensorDataset

from data_split_manifest import save_data_split_manifest
from foldsem_api import FoldsemClient, FoldsemError, HTTP_API_URL
from label_filters import AnnotatedImage, label_rules, score_concepts
from predict import binary_features
from run_artifacts import SavedRun
from visualize_filters import Activation, first_class_filters, rank_activations


class CompanionTest(unittest.TestCase):
    def test_saved_training_split_is_sequential_with_zero_workers(self):
        with TemporaryDirectory() as directory:
            run = Path(directory)
            dataset = TensorDataset(torch.arange(4), torch.arange(4))
            shuffled = DataLoader(dataset, batch_size=2, shuffle=True)
            sequential = DataLoader(dataset, batch_size=2)
            save_data_split_manifest(run, shuffled, sequential, sequential)
            (run / "metrics.json").write_text("{}")
            (run / "config.json").write_text(json.dumps({
                "dataset_name": "custom", "params": {"batch_size": 2},
                "cli_args": {"num_workers": 0}, "seed": 42,
            }))
            with patch("run_artifacts.get_dataset_loaders", return_value=(
                shuffled, sequential, sequential, 4, None,
            )):
                loader = SavedRun(run).data()[0]
            self.assertEqual(torch.cat([images for images, _ in loader]).tolist(), [0, 1, 2, 3])

    def test_class_filter_uses_first_rule_and_skips_negative_literals(self):
        rules = ("512(X,'0') :- not 8(X), 3(X), 5(X).\n"
                 "512(X,'1') :- not 6(X).\n"
                 "512(X,'1') :- 7(X).")
        self.assertEqual(first_class_filters(rules, 512), {0: 3, 1: None})
        self.assertIn("not 8(X), filter_3_bed(X)", label_rules(rules, {3: "filter_3_bed"}))

    def test_rank_keeps_aligned_inputs_and_stable_ties(self):
        model = lambda inputs: (None, inputs[:, :1])
        dataset = TensorDataset(torch.tensor([0.0, 2.0, 1.0, 2.0]).view(4, 1, 1, 1), torch.zeros(4))
        ranked = rank_activations(model, DataLoader(dataset, batch_size=2), [0], 2, "cpu")[0]
        self.assertEqual([item.index for item in ranked], [1, 3])
        self.assertTrue(torch.equal(ranked[0].image[0], ranked[0].feature_map))

    def test_semantic_iou_respects_image_alignment(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            image, left, right = [root / f"{name}.png" for name in ("image", "left", "right")]
            Image.new("RGB", (2, 2)).save(image)
            for path, pixels in [(left, [255, 0, 255, 0]), (right, [0, 255, 0, 255])]:
                mask = Image.new("L", (2, 2))
                mask.putdata(pixels)
                mask.save(path)
            records = [AnnotatedImage(image, (("left", left), ("right", right)))]
            activation = Activation(1.0, 0, torch.zeros(3, 2, 2), torch.tensor([[1, 0], [1, 0]]))
            self.assertEqual(score_concepts(records, [activation]), [("left", 1.0)])

    def test_prediction_matches_ebp_and_sigmoid_equality_rules(self):
        features = torch.tensor([[[1.0]], [[2.0]]])
        base = {"threshold": [1, 2], "sigmoid_cutoff": 0.5}
        self.assertEqual(binary_features(features, {**base, "method": "ebp"}), [1, 1])
        self.assertEqual(binary_features(features, {**base, "method": "sigmoid"}), [0, 0])

    def test_http_opt_in_and_prediction_payload(self):
        credentials = {
            "FOLDSEM_API_URL": HTTP_API_URL, "FOLDSEM_USERNAME": "test", "FOLDSEM_PASSWORD": "test",
        }
        with patch.dict(os.environ, credentials, clear=True):
            with self.assertRaises(FoldsemError):
                FoldsemClient()
            os.environ["FOLDSEM_ALLOW_HTTP"] = "1"
            response = Mock(status_code=200, json=lambda: [{"error": None, "test_results": ["0"]}])
            with patch("foldsem_api.requests.post", return_value=response) as request:
                self.assertEqual(FoldsemClient().predict("{}", [1, 0]), "0")
                self.assertFalse(request.call_args.kwargs["allow_redirects"])
                frame = request.call_args.kwargs["json"]["test_data_frame_json_list"][0]
                self.assertEqual(json.loads(frame)["data"], [[1, 0, None]])
            os.environ["FOLDSEM_API_URL"] = "http://other.example.test"
            with self.assertRaises(FoldsemError):
                FoldsemClient()


if __name__ == "__main__":
    unittest.main()
