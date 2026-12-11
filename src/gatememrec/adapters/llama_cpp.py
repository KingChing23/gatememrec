"""Local CPU llama.cpp backend used for the archived experiment."""

from __future__ import annotations

import hashlib
import http.client
import json
import socket
import subprocess
import tempfile
import time
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

from websocietysimulator.llm import LLMBase


CONTEXT_LIMIT = 32768
MAX_NEW_TOKENS = 384
REQUEST_TIMEOUT_SECONDS = 600
HOST = "127.0.0.1"


def _request(port: int, method: str, path: str, *, payload=None, timeout: int = 5):
    with closing(http.client.HTTPConnection(HOST, port, timeout=timeout)) as connection:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload else None
        connection.request(method, path, body=body, headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        return response.status, json.loads(response.read())


class GGUFChatLLM(LLMBase):
    """Pass the Agent's messages to the loopback server and return its raw response."""

    def __init__(self, model: str, port: int, request_timeout: int = REQUEST_TIMEOUT_SECONDS) -> None:
        super().__init__(model=model)
        self.port = port
        self.request_timeout = request_timeout
        self.call_records: list[dict[str, Any]] = []

    def count_prompt_tokens(self, prompt: str) -> int:
        status, template = _request(
            self.port, "POST", "/apply-template", timeout=30,
            payload={"messages": [{"role": "user", "content": prompt}]},
        )
        if status != 200:
            raise RuntimeError(f"apply-template returned HTTP {status}")
        status, tokenization = _request(
            self.port, "POST", "/tokenize", timeout=30,
            payload={"content": template["prompt"], "add_special": True, "parse_special": True},
        )
        if status != 200:
            raise RuntimeError(f"tokenize returned HTTP {status}")
        return len(tokenization["tokens"])

    def __call__(self, messages, *, temperature=0.0, max_tokens=1000) -> str:
        started_at = time.perf_counter()
        budget = min(max_tokens, MAX_NEW_TOKENS)
        record = {
            "prompt_sha256": hashlib.sha256(messages[0]["content"].encode()).hexdigest(),
            "input_tokens": None,
            "output_tokens": None,
            "max_new_tokens": budget,
            "finish_reason": "error",
        }
        try:
            status, response = _request(
                self.port, "POST", "/v1/chat/completions", timeout=self.request_timeout,
                payload={
                    "model": self.model, "messages": messages, "temperature": temperature,
                    "max_tokens": budget, "stream": False, "cache_prompt": False,
                },
            )
            if status != 200:
                raise RuntimeError(f"local llama-server returned HTTP {status}")
            choice = response["choices"][0]
            record["input_tokens"] = response["usage"]["prompt_tokens"]
            record["output_tokens"] = response["usage"]["completion_tokens"]
            content = choice["message"]["content"]
            if not isinstance(content, str):
                raise ValueError("local llama-server response did not contain text")
            record["finish_reason"] = choice["finish_reason"]
            return content
        finally:
            record["duration_ms"] = round((time.perf_counter() - started_at) * 1000, 3)
            self.call_records.append(record)


@contextmanager
def _start_server(
    exe: Path, weights: Path, threads: int, request_timeout: int = REQUEST_TIMEOUT_SECONDS,
):
    with socket.socket() as socket_for_port:
        socket_for_port.bind((HOST, 0))
        port = socket_for_port.getsockname()[1]
    command = [
        str(exe), "--model", str(weights), "--alias", weights.stem,
        "--host", HOST, "--port", str(port), "--no-webui", "--ctx-size", str(CONTEXT_LIMIT),
        "--parallel", "1", "--gpu-layers", "0", "--threads", str(threads),
        "--threads-batch", str(threads), "--jinja", "--no-context-shift", "--no-warmup",
    ]
    with tempfile.TemporaryFile() as log:
        with subprocess.Popen(
            command, cwd=exe.parent, stdout=log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ) as process:
            try:
                deadline = time.monotonic() + 90
                while time.monotonic() < deadline and process.poll() is None:
                    try:
                        status, _ = _request(port, "GET", "/health")
                    except (OSError, http.client.HTTPException):
                        status = None
                    if status == 200:
                        yield GGUFChatLLM(weights.stem, port, request_timeout)
                        return
                    time.sleep(0.5)
                size = log.seek(0, 2)
                log.seek(max(0, size - 4000))
                reason = log.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"llama-server failed to become ready:\n{reason}")
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait(timeout=10)


def _backend_config(exe: Path, weights: Path, threads: int, request_timeout: int) -> dict[str, Any]:
    with weights.open("rb") as file:
        weights_sha256 = hashlib.file_digest(file, "sha256").hexdigest()
    version = subprocess.run(
        [str(exe), "--version"], cwd=exe.parent, capture_output=True, text=True,
        encoding="utf-8", errors="replace", check=True, timeout=10,
    )
    return {
        "mode": "llama_cpp_gguf_greedy",
        "device": "cpu",
        "weights_file": weights.name,
        "weights_sha256": weights_sha256,
        "llama_cpp_version": (version.stdout + version.stderr).strip(),
        "context_limit": CONTEXT_LIMIT,
        "threads": threads,
        "request_timeout_seconds": request_timeout,
        "prompt_cache": False,
        "native_chat_template": True,
        "stop_on_backtick": False,
    }
