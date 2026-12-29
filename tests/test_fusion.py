import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from experiments import retirbas_fusion as fusion


class RetirBasFusionTests(unittest.TestCase):
    def test_routes_text_and_qa_to_the_intended_model(self):
        text_model = MagicMock()
        text_model.info = SimpleNamespace(name="RetirBas 2.5")
        text_model.generate.return_value = {"text": "Lotatuna! ...", "new_text": "..."}
        with patch.object(fusion, "load_model", return_value=text_model) as loader:
            result = fusion.generate_text("Lotatuna", max_new_tokens=8)
        loader.assert_called_once_with("2.5", models_dir=fusion.MODELS_DIR)
        self.assertEqual(result["model"], "RetirBas 2.5")
        self.assertEqual(result["route"], "text")

        qa_model = MagicMock()
        qa_model.info = SimpleNamespace(name="RetirBas 3.9")
        qa_model.generate.return_value = {"new_text": "Aen - Xaći.\nQ: something"}
        with patch.object(fusion, "load_model", return_value=qa_model) as loader:
            result = fusion.answer_question("Naenu - utts?", context="K: test")
        loader.assert_called_once_with("3.9", models_dir=fusion.MODELS_DIR)
        self.assertEqual(result["model"], "RetirBas 3.9")
        self.assertEqual(result["route"], "qa")
        self.assertEqual(result["answer"], "Aen - Xaći.")
        self.assertEqual(qa_model.generate.call_args.kwargs["temperature"], 0.0)
        self.assertEqual(fusion.build_qa_prompt("Q?", "C"), "K: C\nQ: Q?\nA: ")


if __name__ == "__main__":
    unittest.main()
