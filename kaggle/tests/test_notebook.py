"""Static checks for the private Kaggle notebook package."""
import ast
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "kaggle" / "ARUL_AI_Kaggle_Import.ipynb"
METADATA = ROOT / "kaggle" / "kernel-metadata.json"


class KaggleNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        cls.metadata = json.loads(METADATA.read_text(encoding="utf-8"))
        cls.cells = [
            "".join(cell.get("source", []))
            for cell in cls.notebook.get("cells", [])
            if cell.get("cell_type") == "code"
        ]

    def test_notebook_is_valid_jupyter_v4(self):
        self.assertEqual(self.notebook.get("nbformat"), 4)
        self.assertGreaterEqual(len(self.cells), 6)

    def test_kaggle_kernel_is_private_and_requests_gpu(self):
        self.assertEqual(self.metadata.get("id"), "msarulmurugan/notebookd775482817")
        self.assertEqual(self.metadata.get("is_private"), "true")
        self.assertEqual(self.metadata.get("enable_gpu"), "true")
        source = "\n".join(self.cells)
        self.assertIn("repo_branch = 'main'", source)

    def test_notebook_records_training_progress_and_final_report(self):
        source = "\\n".join(self.cells)
        for marker in (
            "arul_run_status.json",
            "arul_training.log",
            "arul_run_report.json",
            "arul_run_artifacts",
            "training_metrics",
            "corpus",
        ):
            self.assertIn(marker, source)

        # Permit either compact or conventional Python dictionary spacing.
        self.assertRegex(source, r"""['"]status['"]\s*:\s*['"]running['"]""")
        self.assertRegex(source, r"""['"]status['"]\s*:\s*['"]completed['"]""")
        self.assertRegex(source, r"""['"]status['"]\s*:\s*['"]failed['"]""")
        self.assertIn('TRAINING_MODE = "full"', source)
        self.assertIn("TRAINING_STEPS = 500", source)
        self.assertIn("TRAINING_ROUNDS = 10", source)
        self.assertIn("WIDTH = 256", source)
        self.assertIn("LAYERS = 6", source)
        self.assertIn("'--width'", source)
        self.assertIn("'--layers'", source)
        self.assertIn('TRAINING_MODE == "full" and not torch.cuda.is_available()', source)

        self.assertIn("tamil_qa_corpus.txt", source)
        self.assertIn("tamil_qa.jsonl", source)
        self.assertIn("backend/build_qa_corpus.py", source)
        self.assertIn("tamil_qa_test.jsonl", source)
        self.assertIn("backend/qa_evaluate.py", source)
        self.assertIn("evaluate_training_round", source)
        self.assertIn("arul_round_", source)
        self.assertIn("recommended_action", source)
        self.assertIn("remediation_safety", source)
        self.assertIn("tamil_qa_retention_test.jsonl", source)
        self.assertIn("change_from_first_round", source)
        self.assertIn("tamil_qa_remedial.jsonl", source)
        self.assertIn("tamil_qa_final_test.jsonl", source)
        self.assertIn("tamil_capability_test.jsonl", source)
        self.assertIn("backend/capability_evaluate.py", source)
        self.assertIn("capability_evaluation", source)
        self.assertIn("capability_lowest_score", source)
        self.assertIn("targeted_remediation_required", source)
        self.assertIn("arul_qa_final_evaluation.json", source)
        self.assertIn("awaiting_separate_reviewed_data", source)
        self.assertIn("backend/finetune_checkpoint.py", source)
        self.assertIn("arul_qa_evaluation.json", source)
        self.assertIn("Path('/kaggle/input')", source)
        self.assertEqual(source.count("subprocess.Popen"), 3)
        self.assertIn("backend/media_train.py", source)
        self.assertIn("arul_image_pairs", source)
        self.assertIn("arul_video_frames", source)
        self.assertIn("backend/still_video_train.py", source)
        self.assertIn("single_image_to_video", source)
        self.assertIn("arul_media_step_downloads", source)
        self.assertIn("held-out pixel metrics", source)
        self.assertIn("evaluation_epoch_", source)
        self.assertIn("arul_v17_chat.zip", source)
        self.assertIn("arul_v17.zip", source)
        self.assertIn("backend/finetune_checkpoint.py", source)
        self.assertIn("fine_tune_v17", source)
        self.assertIn("latest.pt", source)
        self.assertIn("tokenizer.json", source)


    def test_training_notebook_requires_verified_v17_checkpoint_by_default(self):
        source = "\\n".join(self.cells)
        self.assertIn("ALLOW_SCRATCH_TRAINING = False", source)
        self.assertIn("v17 checkpoint ZIP கிடைக்கவில்லை", source)
        self.assertIn("expected_v17_config", source)
        self.assertIn("'step', 0)) < 4900", source)
        self.assertIn("tokenizer fingerprint mismatch", source)
        self.assertIn("refusing accidental older model", source)

    def test_full_training_requires_held_out_tests_and_blocks_regression(self):
        source = "\\n".join(self.cells)
        self.assertIn('"new-learning held-out test": qa_test_path', source)
        self.assertIn('"old-topic retention test": retention_test_path', source)
        self.assertIn('action != "advance"', source)
        self.assertIn('float(retention_drop) < -0.03', source)
        self.assertIn("'promotion_blocked': True", source)
        self.assertIn("Existing verified checkpoint is preserved", source)

    def test_training_publishes_only_approved_resume_bundles(self):
        notebook = json.loads((ROOT / "kaggle" / "ARUL_AI_Kaggle_Import.ipynb").read_text(encoding="utf-8"))
        source = "\\n".join("".join(cell.get("source", [])) for cell in notebook.get("cells", []))
        self.assertIn("def publish_approved_checkpoint(round_number, evaluation)", source)
        self.assertIn("'status': 'approved_for_continuation'", source)
        self.assertIn("checkpoint_sha256", source)
        self.assertIn("tokenizer_sha256", source)
        self.assertIn("publish_approved_checkpoint(round_number, round_evaluation)", source)
        self.assertIn("approved_checkpoint_dir / 'latest.pt'", source)
        self.assertIn("arul_latest_approved_checkpoint.zip", source)

    def test_approved_checkpoint_is_uploaded_only_after_quality_gates(self):
        source = "\\n".join(self.cells)
        self.assertIn("ARUL_GPU_WORKER_TOKEN", source)
        self.assertIn("/v1/checkpoints/approved", source)
        self.assertIn("upload_response.ok", source)
        self.assertIn("local ZIP remains available", source)
        self.assertIn("arul_latest_approved_checkpoint.zip", source)

    def test_training_resumes_from_latest_durable_checkpoint_before_original_v17(self):
        source = "\\n".join(self.cells)
        self.assertIn("/v1/checkpoints/approved/latest", source)
        self.assertIn("durable_checkpoint_zip", source)
        self.assertIn("ARUL_GPU_WORKER_TOKEN", source)
        self.assertIn("original v17 ZIP", source)
        self.assertIn("mுந்தைய பயிற்சியில் தேர்ச்சி பெற்ற Checkpoint", source)

    def test_scheduled_training_workflow_is_gated_and_uses_private_gpu_kernel(self):
        workflow = (ROOT / ".github" / "workflows" / "kaggle-scheduled-training.yml").read_text(encoding="utf-8")
        self.assertIn("ARUL_KAGGLE_SCHEDULE_ENABLED", workflow)
        self.assertIn("KAGGLE_API_TOKEN", workflow)
        self.assertIn("dataset_sources", workflow)
        self.assertIn("is_private", workflow)
        self.assertIn("kaggle kernels push", workflow)
        self.assertIn("NvidiaTeslaT4", workflow)
        self.assertIn("workflow_dispatch", workflow)
        self.assertIn("20:00", workflow)

    def test_gpu_worker_notebook_is_private_setup_safe_and_valid(self):
        path = ROOT / "kaggle" / "ARUL_AI_GPU_Inference_Worker.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(notebook.get("nbformat"), 4)
        cells = notebook.get("cells", [])
        source = "\\n".join(
            "".join(cell.get("source", []))
            for cell in cells if cell.get("cell_type") == "code"
        )
        self.assertIn("torch.cuda.is_available()", source)
        self.assertIn("git', 'clone", source)
        self.assertIn("ARUL_GPU_WORKER_TOKEN", "".join(
            "".join(cell.get("source", []))
            for cell in cells if cell.get("cell_type") == "markdown"
        ))
        self.assertIn("gpu_inference_worker.py", source)
        self.assertNotIn("Authorization: Bearer", source)
        for index, cell in enumerate(cells):
            if cell.get("cell_type") == "code":
                ast.parse("".join(cell.get("source", [])), filename=f"gpu-worker-cell-{index}")

    def test_python_cells_compile_after_removing_ipython_magics(self):
        for index, cell in enumerate(self.notebook.get("cells", [])):
            if cell.get("cell_type") != "code":
                continue
            lines = []
            for line in cell.get("source", []):
                stripped = line.lstrip()
                if stripped.startswith("%") or stripped.startswith("!"):
                    lines.append(line[:len(line) - len(stripped)] + "pass\n")
                    continue
                lines.append(line)
            source = "".join(lines)
            if source.strip():
                try:
                    ast.parse(source, filename=f"notebook-cell-{index}")
                except SyntaxError as exc:
                    self.fail(f"Notebook cell {index} has invalid Python syntax: {exc}")

    def test_notebook_does_not_embed_credentials(self):
        source = "\\n".join(self.cells).lower()
        self.assertNotIn("kaggle.json", source)
        self.assertNotIn("authorization: bearer", source)
        self.assertNotIn("api_token =", source)


if __name__ == "__main__":
    unittest.main()
