"""Serve the local experiment dashboard and generate text from saved checkpoints."""

from __future__ import annotations

import argparse
import codecs
import json
import logging
import os
import pickle
import platform
import posixpath
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
import yaml
from tokenizers import Tokenizer

from minidsv3.config import ExpConfig
from minidsv3.model.transformer import MiniDeepSeekV3

LOGGER = logging.getLogger("minidsv3.dashboard")
TOKENIZER_PATH = ROOT / "results" / "output_light" / "data" / "mini-dsv3-tinystories-v1" / "tokenizer.json"
MODEL_SPECS: dict[str, dict[str, str]] = {
    "exp01_aux_ntp": {
        "label": "EXP-01 · Auxiliary loss · NTP",
        "folder": "exp01_aux_ntp_s42",
    },
    "exp02_free_ntp": {
        "label": "EXP-02 · Loss-free bias · NTP",
        "folder": "exp02_free_ntp_s42",
    },
    "exp03_aux_mtp": {
        "label": "EXP-03 · Auxiliary loss · MTP",
        "folder": "exp03_aux_mtp_s42",
    },
    "exp04_free_mtp": {
        "label": "EXP-04 · Loss-free bias · MTP",
        "folder": "exp04_free_mtp_s42",
    },
}
MAX_REQUEST_BYTES = 32_768
MAX_PROMPT_CHARS = 5_000
MAX_NEW_TOKENS = 128


class ApiError(Exception):
    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


class ModelRuntime:
    """Loads one checkpoint at a time and serializes inference on the chosen device."""

    def __init__(self) -> None:
        if not TOKENIZER_PATH.is_file():
            raise FileNotFoundError(f"Tokenizer not found: {TOKENIZER_PATH}")
        self.tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.lock = threading.Lock()
        self.loaded_model_id: str | None = None
        self.model: MiniDeepSeekV3 | None = None
        self.config: ExpConfig | None = None
        self.eos_id = self.tokenizer.token_to_id("<eos>")
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

    def models(self) -> list[dict[str, Any]]:
        items = []
        for model_id, spec in MODEL_SPECS.items():
            run_dir = ROOT / "model" / spec["folder"] / spec["folder"]
            summary_path = run_dir / "summary.json"
            eval_path = run_dir / "eval_test.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
            evaluation = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.is_file() else {}
            items.append({
                "id": model_id,
                "label": spec["label"],
                "available": (run_dir / "best.pt").is_file(),
                "test_loss": evaluation.get("val_loss", summary.get("val_loss_best")),
                "test_ppl": evaluation.get("ppl", summary.get("val_ppl_best")),
                "mtp_depth": summary.get("param_counts", {}).get("mtp_train_only", 0) > 0,
            })
        return items

    def _checkpoint_path(self, model_id: str) -> Path:
        spec = MODEL_SPECS.get(model_id)
        if spec is None:
            raise ApiError("Experiment không hợp lệ.", 400)
        run_dir = ROOT / "model" / spec["folder"] / spec["folder"]
        checkpoint = run_dir / "best.pt"
        config_path = run_dir / "config.resolved.yaml"
        if not checkpoint.is_file() or not config_path.is_file():
            raise ApiError(f"Không tìm thấy checkpoint/config cho {model_id} trong thư mục model/.", 404)
        return checkpoint

    @staticmethod
    def _safe_checkpoint_globals() -> list[object]:
        numpy_core = getattr(np, "_core", None)
        if numpy_core is None:
            numpy_core = np.core
        multiarray = numpy_core.multiarray
        return [
            multiarray._reconstruct,
            np.ndarray,
            np.dtype,
            type(np.dtype(np.uint32)),
            codecs.encode,
        ]

    def _load_model(self, model_id: str) -> None:
        if self.loaded_model_id == model_id and self.model is not None:
            return

        checkpoint_path = self._checkpoint_path(model_id)
        spec = MODEL_SPECS[model_id]
        run_dir = checkpoint_path.parent
        config_path = run_dir / "config.resolved.yaml"
        config_raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        config = ExpConfig.from_dict(config_raw)

        try:
            with torch.serialization.safe_globals(self._safe_checkpoint_globals()):
                payload = torch.load(
                    checkpoint_path,
                    map_location="cpu",
                    weights_only=True,
                )
        except pickle.UnpicklingError as error:
            raise ApiError(
                "Checkpoint không vượt qua kiểm tra tải an toàn. Hãy xác nhận đây là checkpoint "
                "được tạo từ repository này và phiên bản PyTorch hỗ trợ weights_only.",
                422,
            ) from error

        state_dict = payload.get("model")
        if not isinstance(state_dict, dict):
            raise ApiError("Checkpoint thiếu model state_dict.", 422)

        model = MiniDeepSeekV3(config)
        model.load_state_dict(state_dict, strict=True)
        model.to(self.device)
        model.eval()

        self.model = model
        self.config = config
        self.loaded_model_id = model_id
        del payload, state_dict
        LOGGER.info("Loaded %s on %s from %s", model_id, self.device, checkpoint_path)

    def generate(
        self,
        model_id: str,
        prompt: str,
        *,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        seed: int,
    ) -> dict[str, Any]:
        self._validate_generation(model_id, prompt, max_new_tokens, temperature, top_k, seed)
        with self.lock:
            return self._generate_locked(
                model_id,
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                seed=seed,
            )

    def compare(
        self,
        prompt: str,
        *,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        seed: int,
    ) -> list[dict[str, Any]]:
        self._validate_generation("exp01_aux_ntp", prompt, max_new_tokens, temperature, top_k, seed)
        results = []
        with self.lock:
            for model_id in MODEL_SPECS:
                results.append(self._generate_locked(
                    model_id,
                    prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    seed=seed,
                ))
        return results

    @staticmethod
    def _validate_generation(
        model_id: str,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        seed: int,
    ) -> None:
        if model_id not in MODEL_SPECS:
            raise ApiError("Experiment không hợp lệ.", 400)
        if not prompt.strip():
            raise ApiError("Hãy nhập prompt trước khi sinh văn bản.", 400)
        if len(prompt) > MAX_PROMPT_CHARS:
            raise ApiError(f"Prompt tối đa {MAX_PROMPT_CHARS} ký tự.", 400)
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int):
            raise ApiError("Số token mới phải là số nguyên.", 400)
        if not 1 <= max_new_tokens <= MAX_NEW_TOKENS:
            raise ApiError(f"Số token mới phải nằm trong khoảng 1–{MAX_NEW_TOKENS}.", 400)
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
            raise ApiError("Temperature phải là một số.", 400)
        if not 0 <= temperature <= 1.5:
            raise ApiError("Temperature phải nằm trong khoảng 0–1.5.", 400)
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise ApiError("Top-K phải là số nguyên.", 400)
        if not 1 <= top_k <= 100:
            raise ApiError("Top-K phải nằm trong khoảng 1–100.", 400)
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ApiError("Seed phải là số nguyên.", 400)
        if not 0 <= seed <= 2**32 - 1:
            raise ApiError("Seed phải nằm trong khoảng 0–4294967295.", 400)

    def _generate_locked(
        self,
        model_id: str,
        prompt: str,
        *,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        seed: int,
    ) -> dict[str, Any]:
        load_started = time.perf_counter()
        self._load_model(model_id)
        load_seconds = time.perf_counter() - load_started
        assert self.model is not None and self.config is not None
        prompt_ids = self.tokenizer.encode(prompt).ids
        if not prompt_ids:
            raise ApiError("Prompt không tạo ra token hợp lệ.", 400)

        context_limit = self.config.model.max_seq_len
        context_ids = prompt_ids[-context_limit:]
        initial_context_len = len(context_ids)
        truncated = len(context_ids) < len(prompt_ids)
        generated_ids: list[int] = []
        generator = torch.Generator(device=self.device)
        generator.manual_seed(seed)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        cpu_started = time.process_time()
        started_at = time.perf_counter()

        with torch.inference_mode():
            for _ in range(max_new_tokens):
                input_ids = torch.tensor(
                    [context_ids[-context_limit:]],
                    dtype=torch.long,
                    device=self.device,
                )
                output = self.model(
                    input_ids,
                    seq_len=input_ids.size(1),
                    return_mtp=False,
                )
                logits = output.logits[0, -1].float()
                if temperature == 0:
                    next_id = int(torch.argmax(logits).item())
                else:
                    logits = logits / temperature
                    k = min(top_k, logits.numel())
                    top_values = torch.topk(logits, k).values
                    logits[logits < top_values[-1]] = -torch.inf
                    probabilities = torch.softmax(logits, dim=-1)
                    next_id = int(torch.multinomial(
                        probabilities,
                        num_samples=1,
                        generator=generator,
                    ).item())

                if self.eos_id is not None and next_id == self.eos_id:
                    break
                generated_ids.append(next_id)
                context_ids.append(next_id)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed = max(time.perf_counter() - started_at, 1e-6)
        cpu_seconds = time.process_time() - cpu_started
        decoded_all = self.tokenizer.decode(context_ids, skip_special_tokens=True)
        decoded_context = self.tokenizer.decode(
            context_ids[:initial_context_len],
            skip_special_tokens=True,
        )
        evaluation_path = self._checkpoint_path(model_id).parent / "eval_test.json"
        evaluation = json.loads(evaluation_path.read_text(encoding="utf-8")) if evaluation_path.is_file() else {}
        gpu_peak_mb = (
            torch.cuda.max_memory_allocated(self.device) / (1024**2)
            if self.device.type == "cuda"
            else None
        )
        return {
            "model_id": model_id,
            "model_label": MODEL_SPECS[model_id]["label"],
            "text": decoded_all[len(decoded_context):],
            "generated_tokens": len(generated_ids),
            "unique_token_ratio": len(set(generated_ids)) / max(1, len(generated_ids)),
            "elapsed_seconds": elapsed,
            "load_seconds": load_seconds,
            "total_seconds": load_seconds + elapsed,
            "tokens_per_second": len(generated_ids) / elapsed,
            "cpu_seconds": cpu_seconds,
            "cpu_cores_estimate": cpu_seconds / elapsed,
            "device": str(self.device),
            "device_name": (
                torch.cuda.get_device_name(self.device)
                if self.device.type == "cuda"
                else platform.processor() or platform.machine()
            ),
            "gpu_peak_mb": gpu_peak_mb,
            "test_loss": evaluation.get("val_loss"),
            "test_ppl": evaluation.get("ppl"),
            "context_truncated": truncated,
        }


RUNTIME = ModelRuntime()


class DashboardHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def translate_path(self, path: str) -> str:
        normalized = posixpath.normpath(unquote(urlsplit(path).path))
        parts = [part for part in normalized.split("/") if part and part != "."]
        allowed = parts[:1] == ["dashboard"] or parts[:2] == ["results", "output_light"]
        if not allowed or any(part == ".." for part in parts):
            return str(ROOT / "__dashboard_static_404__")
        return super().translate_path(path)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/":
            self.send_response(302)
            self.send_header("Location", "/dashboard/")
            self.end_headers()
            return
        if path == "/api/health":
            self._send_json(200, {
                "ok": True,
                "device": str(RUNTIME.device),
                "device_name": (
                    torch.cuda.get_device_name(RUNTIME.device)
                    if RUNTIME.device.type == "cuda"
                    else platform.processor() or platform.machine()
                ),
                "logical_cpus": os.cpu_count(),
                "tokenizer_available": TOKENIZER_PATH.is_file(),
                "models_available": sum(item["available"] for item in RUNTIME.models()),
                "loaded_model": RUNTIME.loaded_model_id,
            })
            return
        if path == "/api/models":
            self._send_json(200, {"models": RUNTIME.models()})
            return
        super().do_GET()

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        if path not in ("/api/generate", "/api/compare"):
            self._send_json(404, {"error": "API endpoint không tồn tại."})
            return

        try:
            content_length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._send_json(400, {"error": "Content-Length không hợp lệ."})
            return
        if content_length < 1 or content_length > MAX_REQUEST_BYTES:
            self._send_json(413, {"error": "Request rỗng hoặc vượt quá giới hạn kích thước."})
            return
        try:
            request = json.loads(self.rfile.read(content_length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(400, {"error": "Request phải là JSON UTF-8 hợp lệ."})
            return
        if not isinstance(request, dict):
            self._send_json(400, {"error": "Request body phải là một object JSON."})
            return

        try:
            prompt = request.get("prompt") if isinstance(request.get("prompt"), str) else ""
            options = {
                "max_new_tokens": request.get("max_new_tokens", 64),
                "temperature": request.get("temperature", 0.8),
                "top_k": request.get("top_k", 40),
                "seed": request.get("seed", 42),
            }
            if path == "/api/compare":
                compare_started = time.perf_counter()
                results = RUNTIME.compare(prompt, **options)
                result = {
                    "prompt": prompt,
                    "seed": options["seed"],
                    "total_seconds": time.perf_counter() - compare_started,
                    "results": results,
                }
            else:
                result = RUNTIME.generate(
                    request.get("model_id"),
                    prompt,
                    **options,
                )
        except ApiError as error:
            self._send_json(error.status, {"error": str(error)})
            return
        except (OSError, KeyError, RuntimeError, ValueError, pickle.UnpicklingError) as error:
            LOGGER.exception("Model inference failed")
            self._send_json(500, {"error": f"Inference thất bại: {error}"})
            return
        self._send_json(200, result)

    def log_message(self, format_string: str, *args: object) -> None:
        LOGGER.info("%s - %s", self.address_string(), format_string % args)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the local Mini DeepSeek-V3 dashboard")
    parser.add_argument("--port", type=int, default=8000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not 1 <= args.port <= 65535:
        raise ValueError(f"Port must be between 1 and 65535, got {args.port}")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), DashboardHandler)
    LOGGER.info("Dashboard: http://127.0.0.1:%s/dashboard/", args.port)
    LOGGER.info("Inference device: %s · available checkpoints: %s", RUNTIME.device, sum(
        item["available"] for item in RUNTIME.models()
    ))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        LOGGER.info("Stopping dashboard server")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
