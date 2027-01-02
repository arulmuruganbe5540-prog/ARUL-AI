"""HTTP-level smoke tests for the protected runtime API."""
import io
import json
import tempfile
import unittest
import zipfile

try:
    import torch
    from PIL import Image
except ImportError:
    torch = None
    Image = None
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend import runtime_api


class RuntimeHttpTests(unittest.TestCase):
    def setUp(self):
        self.token_patch = patch.object(runtime_api, "TOKEN", "test-secret")
        self.token_patch.start()
        self.client = TestClient(runtime_api.app)

    def tearDown(self):
        self.client.close()
        self.token_patch.stop()

    def test_root_route_explains_runtime_is_an_api(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["health"], "/health")
        self.assertFalse(response.json()["arbitrary_code_execution"])

    def test_health_is_public_and_reports_compute_availability(self):
        with patch.object(runtime_api, "_torch_runtime", return_value=None):
            response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["arbitrary_code_execution"])
        self.assertFalse(response.json()["capabilities"]["model_compute_available"])
        self.assertEqual(response.json()["capabilities"]["device"], "unavailable")

    def test_model_status_requires_bearer_token(self):
        response = self.client.get("/v1/model/status")
        self.assertEqual(response.status_code, 401)

    def test_model_status_reports_missing_checkpoint_and_torch(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(runtime_api, "OUTPUT", Path(tmp)), \
             patch.object(runtime_api, "V17_OUTPUT", Path(tmp) / "v17"), \
             patch.object(runtime_api, "_torch_runtime", return_value=None):
            response = self.client.get(
                "/v1/model/status", headers={"Authorization": "Bearer test-secret"}
            )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertFalse(data["checkpoint_present"])
        self.assertFalse(data["tokenizer_present"])
        self.assertFalse(data["pytorch_available"])
        self.assertFalse(data["inference_prerequisites_met"])
        self.assertIn("trained_checkpoint_missing", data["blockers"])
        self.assertIn("pytorch_not_installed", data["blockers"])

    def test_model_status_reports_prerequisites_without_claiming_inference_verified(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "best.pt").write_bytes(b"checkpoint")
            (root / "tokenizer.json").write_text("{}", encoding="utf-8")
            fake_torch = type("TorchStub", (), {"cuda": type("CudaStub", (), {"is_available": staticmethod(lambda: False)})})
            with patch.object(runtime_api, "OUTPUT", root), \
                 patch.object(runtime_api, "V17_OUTPUT", root / "v17"), \
                 patch.object(runtime_api, "_torch_runtime", return_value=fake_torch):
                response = self.client.get(
                    "/v1/model/status", headers={"Authorization": "Bearer test-secret"}
                )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["inference_prerequisites_met"])
        self.assertEqual(data["device"], "cpu")
        self.assertIn("real generation request", data["note"])

    def test_status_requires_bearer_token(self):
        response = self.client.get("/v1/training/status")
        self.assertEqual(response.status_code, 401)

    def test_status_rejects_wrong_bearer_token(self):
        response = self.client.get(
            "/v1/training/status", headers={"Authorization": "Bearer wrong-secret"}
        )
        self.assertEqual(response.status_code, 401)

    def test_status_accepts_correct_bearer_token(self):
        with patch.object(runtime_api, "_torch_runtime", return_value=None):
            response = self.client.get(
                "/v1/training/status", headers={"Authorization": "Bearer test-secret"}
            )
        self.assertEqual(response.status_code, 200)

    def test_training_start_fails_clearly_without_pytorch(self):
        with patch.object(runtime_api, "_torch_runtime", return_value=None), patch.object(runtime_api.subprocess, "Popen") as popen:
            response = self.client.post(
                "/v1/training/start",
                headers={"Authorization": "Bearer test-secret"},
                json={"steps": 1},
            )
        self.assertEqual(response.status_code, 400)
        self.assertIn("corpus", response.json()["detail"].lower())
        popen.assert_not_called()

    def test_v17_training_start_fails_clearly_without_pytorch(self):
        with patch.object(runtime_api, "_torch_runtime", return_value=None), patch.object(runtime_api.subprocess, "Popen") as popen:
            response = self.client.post(
                "/v1/training/v17/start",
                headers={"Authorization": "Bearer test-secret"},
                json={"steps": 1},
            )
        self.assertEqual(response.status_code, 400)
        self.assertIn("upload v17 model zip", response.json()["detail"].lower())
        popen.assert_not_called()

    def test_quality_endpoint_requires_token_and_returns_report(self):
        with patch.object(runtime_api, "inspect_corpus", return_value={
            "status": "review", "can_train": False, "errors": [], "warnings": ["Check sources."]
        }):
            denied = self.client.get("/v1/data/quality")
            allowed = self.client.get(
                "/v1/data/quality", headers={"Authorization": "Bearer test-secret"}
            )
        self.assertEqual(denied.status_code, 401)
        self.assertEqual(allowed.status_code, 200)
        self.assertEqual(allowed.json()["status"], "review")



    def test_runtime_qa_evaluation_rejects_training_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "training.txt"
            corpus.write_text(
                "<|user|>\nதமிழ் என்றால் என்ன?\n<|assistant|>\nதமிழ் ஒரு மொழி.\n",
                encoding="utf-8",
            )
            record = runtime_api.QARecord(
                question="  தமிழ்   என்றால் என்ன? ",
                expected_answer="தமிழ் ஒரு மொழி.",
            )
            with self.assertRaises(ValueError) as caught:
                runtime_api._validate_runtime_test_records([record], corpus)
            self.assertIn("leakage detected", str(caught.exception))

    def test_runtime_qa_evaluation_rejects_blank_normalized_question(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "training.txt"
            corpus.write_text(
                "<|user|>\nபூமி என்றால் என்ன?\n<|assistant|>\nகோள்.\n",
                encoding="utf-8",
            )
            record = runtime_api.QARecord(question=" !!! ", expected_answer="பதில்")
            with self.assertRaises(ValueError) as caught:
                runtime_api._validate_runtime_test_records([record], corpus)
            self.assertIn("readable text", str(caught.exception))

    def test_runtime_qa_evaluation_rejects_duplicate_questions(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "training.txt"
            corpus.write_text(
                "<|user|>\nபூமி என்றால் என்ன?\n<|assistant|>\nகோள்.\n",
                encoding="utf-8",
            )
            records = [
                runtime_api.QARecord(question="மழை என்றால் என்ன?", expected_answer="நீர்."),
                runtime_api.QARecord(question=" மழை   என்றால் என்ன? ", expected_answer="மழைநீர்."),
            ]
            with self.assertRaises(ValueError) as caught:
                runtime_api._validate_runtime_test_records(records, corpus)
            self.assertIn("duplicate questions", str(caught.exception))

    def test_runtime_qa_evaluation_fails_closed_for_plain_text_corpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "training.txt"
            corpus.write_text("இது சாதாரண தமிழ் பயிற்சி உரை.", encoding="utf-8")
            record = runtime_api.QARecord(question="மழை என்றால் என்ன?", expected_answer="நீர்.")
            with self.assertRaises(ValueError) as caught:
                runtime_api._validate_runtime_test_records([record], corpus)
            self.assertIn("cannot verify held-out test separation", str(caught.exception))

    def test_capability_evaluation_requires_token(self):
        response = self.client.post("/v1/model/evaluate/capabilities", json={
            "records": [{"task_type": "math", "question": "2+2?", "expected_answer": "4"}]
        })
        self.assertEqual(response.status_code, 401)

    def test_capability_evaluation_validates_task_type_and_record_count(self):
        headers = {"Authorization": "Bearer test-secret"}
        invalid_type = self.client.post("/v1/model/evaluate/capabilities", headers=headers, json={
            "records": [{"task_type": "shell", "question": "run", "expected_answer": "no"}]
        })
        too_many = self.client.post("/v1/model/evaluate/capabilities", headers=headers, json={
            "records": [{"task_type": "math", "question": "Q", "expected_answer": "A"}] * 101
        })
        self.assertEqual(invalid_type.status_code, 422)
        self.assertEqual(too_many.status_code, 422)

    def test_qa_evaluation_requires_token(self):
        response = self.client.post("/v1/model/evaluate", json={
            "records": [{"question": "வணக்கம்", "expected_answer": "வணக்கம்"}]
        })
        self.assertEqual(response.status_code, 401)

    def test_qa_evaluation_validates_record_fields_and_count(self):
        headers = {"Authorization": "Bearer test-secret"}
        missing_answer = self.client.post("/v1/model/evaluate", headers=headers, json={
            "records": [{"question": "வணக்கம்"}]
        })
        too_many = self.client.post("/v1/model/evaluate", headers=headers, json={
            "records": [{"question": "Q", "expected_answer": "A"}] * 101
        })
        self.assertEqual(missing_answer.status_code, 422)
        self.assertEqual(too_many.status_code, 422)

    def test_qa_evaluation_requires_a_trained_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(runtime_api, "OUTPUT", Path(tmp)):
            response = self.client.post(
                "/v1/model/evaluate",
                headers={"Authorization": "Bearer test-secret"},
                json={"records": [{"question": "வணக்கம்", "expected_answer": "வணக்கம்"}]},
            )
        self.assertEqual(response.status_code, 404)

    def test_v17_upload_accepts_expected_files_and_corpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "v17-source"
            corpus_path = root / "v17-finetune.txt"
            checkpoint_path = model_dir / "latest.pt"
            tokenizer_path = model_dir / "tokenizer.json"
            archive_buffer = io.BytesIO()
            with zipfile.ZipFile(archive_buffer, "w") as archive:
                archive.writestr("model/latest.pt", b"test-checkpoint")
                archive.writestr("model/tokenizer.json", json.dumps({"vocab": {}}))
            corpus = ("தமிழ் பயிற்சி உரை. இது ஒரு சோதனைப் பத்தி.\n\n" * 20).encode("utf-8")
            with (
                patch.object(runtime_api, "V17_INPUT", model_dir),
                patch.object(runtime_api, "V17_CHECKPOINT", checkpoint_path),
                patch.object(runtime_api, "V17_TOKENIZER", tokenizer_path),
                patch.object(runtime_api, "V17_CORPUS", corpus_path),
                patch.object(runtime_api, "_process", None),
            ):
                response = self.client.post(
                    "/v1/training/v17/upload",
                    headers={"Authorization": "Bearer test-secret"},
                    files={
                        "model_zip": ("arul-v17.zip", archive_buffer.getvalue(), "application/zip"),
                        "corpus_file": ("tamil.txt", corpus, "text/plain"),
                    },
                )
            self.assertEqual(response.status_code, 200, response.text)
            self.assertTrue(checkpoint_path.is_file())
            self.assertTrue(tokenizer_path.is_file())
            self.assertTrue(corpus_path.is_file())

    def test_v17_upload_rejects_zip_without_required_files(self):
        archive_buffer = io.BytesIO()
        with zipfile.ZipFile(archive_buffer, "w") as archive:
            archive.writestr("not-a-model.txt", "nope")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "v17-source"
            with (
                patch.object(runtime_api, "V17_INPUT", model_dir),
                patch.object(runtime_api, "V17_CHECKPOINT", model_dir / "latest.pt"),
                patch.object(runtime_api, "V17_TOKENIZER", model_dir / "tokenizer.json"),
                patch.object(runtime_api, "V17_CORPUS", root / "corpus.txt"),
                patch.object(runtime_api, "_process", None),
            ):
                response = self.client.post(
                    "/v1/training/v17/upload",
                    headers={"Authorization": "Bearer test-secret"},
                    files={
                        "model_zip": ("arul-v17.zip", archive_buffer.getvalue(), "application/zip"),
                        "corpus_file": ("tamil.txt", b"dummy"),
                    },
                )
        self.assertEqual(response.status_code, 400)
        self.assertIn("latest.pt", response.json()["detail"])

    def test_v17_finetune_route_requires_token(self):
        response = self.client.post("/v1/training/v17/start", json={"steps": 1})
        self.assertEqual(response.status_code, 401)

    def test_v17_finetune_route_requires_uploaded_inputs(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(runtime_api, "V17_TRAINER", Path(tmp) / "finetune.py"), patch.object(runtime_api, "V17_CHECKPOINT", Path(tmp) / "latest.pt"), patch.object(runtime_api, "V17_TOKENIZER", Path(tmp) / "tokenizer.json"), patch.object(runtime_api, "V17_CORPUS", Path(tmp) / "corpus.txt"), patch.object(runtime_api, "_process", None):
            response = self.client.post(
                "/v1/training/v17/start",
                headers={"Authorization": "Bearer test-secret"},
                json={"steps": 1},
            )
        self.assertEqual(response.status_code, 400)
        self.assertIn("Upload v17 model ZIP", response.json()["detail"])

    def test_media_checkpoint_upload_requires_token(self):
        response = self.client.post("/v1/media/image/upload", files={
            "model_zip": ("model.zip", b"not-used", "application/zip")
        })
        self.assertEqual(response.status_code, 401)

    @unittest.skipIf(torch is None, "PyTorch and Pillow are required for media API tests.")
    def test_media_upload_and_image_generation(self):
        from backend.media_train import ImageTranslationNet
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint_dir = root / "image-model"
            data_dir = root / "data"
            state = {
                "config": {"task": "image_to_image", "size": 32, "base_channels": 4},
                "architecture": "arul_original_scratch",
                "model": ImageTranslationNet(4).state_dict(),
                "epoch": 1,
            }
            checkpoint = root / "best.pt"
            torch.save(state, checkpoint)
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w") as archive:
                archive.write(checkpoint, "best.pt")
            with (
                patch.object(runtime_api, "MEDIA_IMAGE_OUTPUT", checkpoint_dir),
                patch.object(runtime_api, "DATA_DIR", data_dir),
            ):
                uploaded = self.client.post(
                    "/v1/media/image/upload",
                    headers={"Authorization": "Bearer test-secret"},
                    files={"model_zip": ("arul-image.zip", buffer.getvalue(), "application/zip")},
                )
                self.assertEqual(uploaded.status_code, 200, uploaded.text)
                source = io.BytesIO()
                Image.new("RGB", (40, 40), (80, 120, 160)).save(source, format="PNG")
                generated = self.client.post(
                    "/v1/media/image/generate",
                    headers={"Authorization": "Bearer test-secret"},
                    files={"source_image": ("source.png", source.getvalue(), "image/png")},
                )
                self.assertEqual(generated.status_code, 200, generated.text)
                self.assertEqual(generated.headers.get("content-type"), "image/png")
                result = Image.open(io.BytesIO(generated.content))
                self.assertEqual(result.size, (32, 32))

    @unittest.skipIf(torch is None, "PyTorch and Pillow are required for media API tests.")
    def test_still_video_upload_and_generation(self):
        from backend.still_video_train import StillImageVideoNet
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint_dir = root / "still-video-model"
            data_dir = root / "data"
            checkpoint = root / "best.pt"
            torch.save({
                "config": {"task": "single_image_to_video", "size": 32, "base_channels": 4},
                "architecture": "arul_original_scratch",
                "model": StillImageVideoNet(4).state_dict(),
                "epoch": 1,
            }, checkpoint)
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w") as archive:
                archive.write(checkpoint, "best.pt")
            with (
                patch.object(runtime_api, "MEDIA_STILL_VIDEO_OUTPUT", checkpoint_dir),
                patch.object(runtime_api, "DATA_DIR", data_dir),
            ):
                uploaded = self.client.post(
                    "/v1/media/still_video/upload",
                    headers={"Authorization": "Bearer test-secret"},
                    files={"model_zip": ("arul-still-video.zip", buffer.getvalue(), "application/zip")},
                )
                self.assertEqual(uploaded.status_code, 200, uploaded.text)
                source = io.BytesIO()
                Image.new("RGB", (40, 40), (80, 120, 160)).save(source, format="PNG")
                generated = self.client.post(
                    "/v1/media/still_video/generate?frames=3",
                    headers={"Authorization": "Bearer test-secret"},
                    files={"source_image": ("source.png", source.getvalue(), "image/png")},
                )
                self.assertEqual(generated.status_code, 200, generated.text)
                self.assertEqual(generated.headers.get("content-type"), "image/gif")
                result = Image.open(io.BytesIO(generated.content))
                self.assertGreaterEqual(result.n_frames, 2)

    @unittest.skipIf(torch is None, "PyTorch and Pillow are required for media API tests.")
    def test_media_upload_rejects_wrong_task_checkpoint(self):
        from backend.still_video_train import StillImageVideoNet
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "best.pt"
            torch.save({
                "config": {"task": "single_image_to_video", "size": 32, "base_channels": 4},
                "architecture": "arul_original_scratch",
                "model": StillImageVideoNet(4).state_dict(),
            }, checkpoint)
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w") as archive:
                archive.write(checkpoint, "best.pt")
            with patch.object(runtime_api, "MEDIA_IMAGE_OUTPUT", root / "installed"):
                response = self.client.post(
                    "/v1/media/image/upload",
                    headers={"Authorization": "Bearer test-secret"},
                    files={"model_zip": ("wrong.zip", buffer.getvalue(), "application/zip")},
                )
            self.assertEqual(response.status_code, 400)
            self.assertIn("does not match", response.json()["detail"])

    def test_training_http_route_blocks_unready_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "tamil_corpus.txt"
            trainer = root / "train_from_scratch.py"
            corpus.write_text("தமிழ் தரவு. " * 100, encoding="utf-8")
            trainer.write_text("# test trainer", encoding="utf-8")
            output = root / "output"
            with (
                patch.object(runtime_api, "CORPUS", corpus),
                patch.object(runtime_api, "TRAINER", trainer),
                patch.object(runtime_api, "OUTPUT", output),
                patch.object(runtime_api, "LOG_FILE", output / "runtime.log"),
                patch.object(runtime_api, "inspect_corpus", return_value={
                    "can_train": False, "errors": [], "warnings": ["Manifest file is missing."]
                }),
                patch.object(runtime_api, "_process", None),
                patch.object(runtime_api.subprocess, "Popen") as popen,
            ):
                response = self.client.post(
                    "/v1/training/start",
                    headers={"Authorization": "Bearer test-secret"},
                    json={"steps": 1},
                )
            self.assertEqual(response.status_code, 400)
            self.assertIn("data-readiness check", response.json()["detail"])
            popen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
