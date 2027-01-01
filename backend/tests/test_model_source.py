"""Static regression checks for the from-scratch model definition."""
import ast
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
MODEL_SOURCE = ROOT / "backend" / "train_from_scratch.py"


class ModelSourceTests(unittest.TestCase):
    def test_embeddings_use_small_normal_initialization(self):
        tree = ast.parse(MODEL_SOURCE.read_text(encoding="utf-8"))
        model_class = next(
            node for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "TinyARULTransformer"
        )
        init_method = next(
            node for node in model_class.body
            if isinstance(node, ast.FunctionDef) and node.name == "__init__"
        )
        source = ast.get_source_segment(
            MODEL_SOURCE.read_text(encoding="utf-8"), init_method
        )
        self.assertIn("self.output.weight = self.token.weight", source)
        self.assertIn("nn.init.normal_(self.token.weight, mean=0.0, std=0.02)", source)
        self.assertIn("nn.init.normal_(self.position.weight, mean=0.0, std=0.02)", source)
        self.assertLess(
            source.index("self.output.weight = self.token.weight"),
            source.index("nn.init.normal_(self.token.weight"),
        )


if __name__ == "__main__":
    unittest.main()
