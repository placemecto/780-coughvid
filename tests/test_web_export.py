import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from utils.evaluation import ExperimentData, ModelResult, classification_metrics, export_research_results


class WebExportTest(unittest.TestCase):
    def test_synthetic_result_exports_every_chart_dataset(self):
        labels = np.array([0, 1, 0, 1], dtype=np.int8)
        data = ExperimentData(np.zeros((4, 2)), labels, pd.DataFrame({
            "known_label": ["healthy", "COVID-19", "healthy", "COVID-19"]
        }), np.array([0, 1]), np.array([0, 1, 2, 3]), np.array([0, 1, 2, 3]), .95)
        scores = np.array([.1, .8, .3, .6])
        result = ModelResult("Synthetic", None, None, {"C": 1}, .5, scores, scores,
                             labels, labels, classification_metrics(labels, scores, .5),
                             history=pd.DataFrame({"epoch": [0], "loss": [.4], "val_loss": [.5]}))
        with tempfile.TemporaryDirectory() as directory:
            path = export_research_results(data, {"model": result}, Path(directory) / "results.json")
            model = json.loads(path.read_text())["models"]["model"]
        self.assertEqual(model["confusion_matrix"], [[2, 0], [0, 2]])
        self.assertTrue(model["roc"] and model["precision_recall"])
        self.assertEqual(len(model["score_distribution"]), 2)
        self.assertTrue(model["threshold_curves"]["macro_f1"])
        self.assertEqual(model["history"]["epoch"], [1])

    def test_site_metrics_match_final_comparison(self):
        root = Path(__file__).resolve().parents[1]
        exported = json.loads((root / "webapp/public/data/results.json").read_text())
        comparison = pd.read_csv(root / "outputs/final_model_comparison.csv").set_index("model")
        names = {"logistic_regression": "Logistic regression", "svm": "RBF-SVM", "mlp": "Keras MLP"}
        for key, name in names.items():
            for metric, expected in comparison.loc[name].items():
                self.assertAlmostEqual(exported["models"][key]["metrics"][metric], expected, places=8)

    def test_both_embeddings_are_exported_for_every_classifier(self):
        root = Path(__file__).resolve().parents[1]
        exported = json.loads((root / "webapp/public/data/results.json").read_text())
        comparison = pd.read_csv(root / "outputs/embedding_model_comparison.csv")
        self.assertEqual(set(exported["embedding_comparisons"]), {"logistic_regression", "svm", "mlp"})
        for model, representations in exported["embedding_comparisons"].items():
            self.assertEqual(set(representations), {"hear", "wav2vec2"})
            for embedding, result in representations.items():
                label = "HeAR" if embedding == "hear" else "Wav2Vec2"
                expected = comparison[(comparison.model == model) & (comparison.embedding == label)].iloc[0]
                for metric in ("accuracy", "balanced_accuracy", "macro_f1", "roc_auc", "average_precision"):
                    self.assertAlmostEqual(result["metrics"][metric], expected[metric], places=8)


if __name__ == "__main__":
    unittest.main()
