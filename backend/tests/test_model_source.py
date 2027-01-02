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

    def test_checkpoints_are_bound_to_training_corpus_hash(self):
        source = MODEL_SOURCE.read_text(encoding="utf-8")
        self.assertIn('corpus_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()', source)
        self.assertIn('and state.get("corpus_sha256") == corpus_sha256', source)
        self.assertIn('and previous_metrics.get("corpus_sha256") == corpus_sha256', source)
        self.assertIn('"corpus_sha256": corpus_sha256', source)

    def test_evaluator_counts_dedicated_special_tokens_in_vocab(self):
        source = (ROOT / "backend" / "evaluate.py").read_text(encoding="utf-8")
        self.assertIn("if tokenizer.vocab_size != int(config[\"vocab_size\"]):", source)
        self.assertNotIn("if len(tokenizer.tokens) != int(config[\"vocab_size\"]):", source)

    def test_evaluator_covers_test_stream_deterministically(self):
        source = (ROOT / "backend" / "evaluate.py").read_text(encoding="utf-8")
        self.assertIn("for start in range(0, len(ids) - 1, seq_len):", source)
        self.assertIn('"evaluated_tokens": total_tokens', source)
        self.assertNotIn("torch.randint", source)

    def test_training_cli_exposes_model_dimensions_and_validates_heads(self):
        source = MODEL_SOURCE.read_text(encoding="utf-8")
        for argument in ("--width", "--heads", "--layers", "--dropout"):
            self.assertIn(argument, source)
        self.assertIn("args.width % args.heads != 0", source)
        self.assertIn('"width": args.width', source)
        self.assertIn('"layers": args.layers', source)

    def test_checkpoint_files_are_replaced_atomically(self):
        source = MODEL_SOURCE.read_text(encoding="utf-8")
        self.assertIn("def atomic_copy(source: Path, destination: Path):", source)
        self.assertIn("os.replace(temporary, destination)", source)
        self.assertIn('temporary_checkpoint = out_dir / "latest.pt.tmp"', source)
        self.assertIn("os.replace(temporary_checkpoint, checkpoint)", source)
        self.assertIn('atomic_copy(checkpoint, best_path)', source)


if __name__ == "__main__":
    unittest.main()
