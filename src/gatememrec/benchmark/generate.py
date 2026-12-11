"""Resume local generation for the fixed T10 six- or sixty-task replay."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from gatememrec.benchmark.artifacts import _sha256
from gatememrec.adapters.llama_cpp import _backend_config, _start_server
from gatememrec.benchmark.preflight import ARMS
from gatememrec.benchmark.settings import PLAN
from gatememrec.adapters.agentrecbench.inputs import ReplayRequest, load_inference_inputs


@dataclass(frozen=True)
class PreparedPrompt:
    request: ReplayRequest
    arm: str
    prompt: str
    sha256: str
    input_tokens: int


def prepare_replay(
    inference: Path, preflight_path: Path, *, all_tasks: bool,
) -> tuple[object, list[PreparedPrompt], dict, dict]:
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    hashes = {path.name: _sha256(path) for path in sorted(inference.iterdir())}
    if _sha256(PLAN) != preflight["plan_sha256"] or hashes != preflight["inference_files_sha256"]:
        raise ValueError("the plan or inference files differ from preflight")

    tool, requests = load_inference_inputs(inference, window_days=plan["review_window_days"])
    locked = {row["task_key"]: row["arms"] for row in preflight["tasks"]}
    prepared = []
    for request in requests:
        if not all_tasks and request.index not in plan["first_run_indices_per_scenario"]:
            continue
        for arm in plan["ranking_arms"]:
            agent = ARMS[arm](None)
            agent.set_interaction_tool(tool)
            agent.insert_task(request.task)
            prompt, _, _ = agent.prepare_model_input()
            digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            expected = locked[request.key][arm]
            if digest != expected["prompt_sha256"]:
                raise ValueError(f"{request.key} {arm}: prompt differs from preflight")
            prepared.append(PreparedPrompt(request, arm, prompt, digest, expected["input_tokens"]))

    expected_tasks = preflight["task_count"] if all_tasks else 6
    prompt_count_key = "unique_prompts" if all_tasks else "first_run_unique_prompts"
    if len({entry.request.key for entry in prepared}) != expected_tasks:
        raise ValueError("task count differs from the selected replay scope")
    if len({entry.sha256 for entry in prepared}) != preflight[prompt_count_key]:
        raise ValueError("prompt count differs from preflight")
    return tool, prepared, plan, preflight


def prepare_smoke(inference: Path, preflight_path: Path) -> tuple[object, list[PreparedPrompt], dict, dict]:
    return prepare_replay(inference, preflight_path, all_tasks=False)


def save_json(path: Path, value: dict) -> None:
    """Publish a complete shard even if a process ends partway through writing."""
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        staged = Path(stream.name)
        try:
            json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
        except BaseException:
            stream.close()
            staged.unlink(missing_ok=True)
            raise
    try:
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


@contextmanager
def _writer_lock(path: Path):
    # The OS releases this lock if the process stops mid-run.
    with path.open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"\0")
            stream.flush()
        stream.seek(0)
        import os

        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def read_response(path: Path, prompt: PreparedPrompt, max_new_tokens: int) -> dict:
    response = json.loads(path.read_text(encoding="utf-8"))
    call = response["call"]
    if (
        call["prompt_sha256"] != prompt.sha256 or call["input_tokens"] != prompt.input_tokens
        or call["max_new_tokens"] != max_new_tokens or call["finish_reason"] == "error"
        or not isinstance(response["raw_output"], str)
    ):
        raise ValueError(f"response shard does not match the locked prompt: {path}")
    return response


def verify_reuse(
    source: Path, manifest: dict, prompts: dict[str, PreparedPrompt],
) -> dict[str, str]:
    source_path = source / "run_manifest.json"
    previous = json.loads(source_path.read_text(encoding="utf-8"))
    settings = (
        "preflight_sha256", "plan_sha256", "inference_files_sha256",
        "model", "temperature", "max_new_tokens", "backend",
    )
    if any(previous[key] != manifest[key] for key in settings):
        raise ValueError("reuse run has different input or backend settings")
    target_arms = {
        (entry["task_key"], entry["arm"]): entry["prompt_sha256"] for entry in manifest["arms"]
    }
    for row in previous["arms"]:
        if target_arms.get((row["task_key"], row["arm"])) != row["prompt_sha256"]:
            raise ValueError("reuse run has a task or prompt outside the selected scope")
    predictions = json.loads((source / "predictions.json").read_text(encoding="utf-8"))
    if predictions["run_manifest_sha256"] != _sha256(source_path):
        raise ValueError("reuse prediction artifact differs from its manifest")
    digests = {row["prompt_sha256"] for row in previous["arms"]}
    saved = predictions["responses_sha256"]
    if set(saved) != digests:
        raise ValueError("reuse prediction artifact has an unexpected response set")
    for digest, expected in saved.items():
        path = source / "responses" / f"{digest}.json"
        if _sha256(path) != expected:
            raise ValueError(f"reuse response changed: {path}")
        read_response(path, prompts[digest], manifest["max_new_tokens"])
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inference-dir", "preflight", "weights", "server-exe", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--all-tasks", action="store_true")
    parser.add_argument("--reuse-run", type=Path)
    parser.add_argument("--max-new-requests", type=int, help="limit new calls in this launch")
    args = parser.parse_args()
    if args.max_new_requests is not None and args.max_new_requests < 0:
        parser.error("--max-new-requests must be nonnegative")
    inference = args.inference_dir.resolve(strict=True)
    preflight_path = args.preflight.resolve(strict=True)
    _, prepared, plan, preflight = prepare_replay(inference, preflight_path, all_tasks=args.all_tasks)
    weights, exe = args.weights.resolve(strict=True), args.server_exe.resolve(strict=True)
    timeout = preflight["request_timeout_seconds"]
    backend = _backend_config(exe, weights, plan["threads"], timeout)
    if any(preflight.get(key) != value for key, value in backend.items()):
        raise ValueError("local backend differs from locked preflight")

    unique = {}
    for entry in prepared:
        unique.setdefault(entry.sha256, entry)
    run_manifest = {
        "preflight_sha256": _sha256(preflight_path),
        "plan_sha256": preflight["plan_sha256"],
        "inference_files_sha256": preflight["inference_files_sha256"],
        "model": plan["model"], "temperature": plan["temperature"],
        "max_new_tokens": plan["max_new_tokens"], "backend": backend,
        "arms": [
            {"task_key": entry.request.key, "arm": entry.arm, "prompt_sha256": entry.sha256}
            for entry in prepared
        ],
    }
    if args.all_tasks:
        run_manifest["scope"] = "full"
    output = args.output_dir.resolve()
    source = args.reuse_run.resolve(strict=True) if args.reuse_run is not None else None
    if source == output:
        parser.error("reuse source must be a different run directory")
    reused = verify_reuse(source, run_manifest, unique) if source is not None else {}
    if reused:
        run_manifest["reuse_run_manifest_sha256"] = _sha256(source / "run_manifest.json")
        run_manifest["reused_responses_sha256"] = reused

    output.mkdir(parents=True, exist_ok=True)
    with _writer_lock(output / "writer.lock"):
        shards = output / "responses"
        shards.mkdir(exist_ok=True)
        manifest_path = output / "run_manifest.json"
        if manifest_path.exists():
            if json.loads(manifest_path.read_text(encoding="utf-8")) != run_manifest:
                raise ValueError("existing run manifest differs")
        else:
            save_json(manifest_path, run_manifest)

        for digest, expected in reused.items():
            destination = shards / f"{digest}.json"
            if not destination.exists():
                source_path = source / "responses" / destination.name
                save_json(destination, read_response(source_path, unique[digest], plan["max_new_tokens"]))
            if _sha256(destination) != expected:
                raise ValueError(f"replayed shard differs from its verified source: {destination}")

        waiting = []
        for digest, entry in unique.items():
            path = shards / f"{digest}.json"
            if path.exists():
                read_response(path, entry, plan["max_new_tokens"])
            else:
                waiting.append(entry)
        if not waiting:
            print(f"All {len(unique)} responses are verified.", flush=True)
            return

        if reused:
            print(f"Verified {len(reused)} reused responses.", flush=True)
        remaining = len(waiting)
        if args.max_new_requests is not None:
            waiting = waiting[:args.max_new_requests]
        if not waiting:
            print(f"Verified {len(unique) - remaining}/{len(unique)} responses; {remaining} remain.", flush=True)
            return

        with _start_server(exe, weights, plan["threads"], timeout) as llm:
            completed = len(unique) - remaining
            for entry in waiting:
                print(f"Running {completed + 1}/{len(unique)} {entry.request.key} {entry.arm}", flush=True)
                try:
                    raw = llm(
                        messages=[{"role": "user", "content": entry.prompt}],
                        temperature=plan["temperature"], max_tokens=plan["max_new_tokens"],
                    )
                except Exception as error:
                    with (output / "backend_errors.jsonl").open("a", encoding="utf-8") as log:
                        log.write(json.dumps({
                            "prompt_sha256": entry.sha256, "error_type": type(error).__name__, "error": str(error),
                        }) + "\n")
                    raise
                call = llm.call_records[-1]
                if call["prompt_sha256"] != entry.sha256 or call["input_tokens"] != entry.input_tokens:
                    raise ValueError(f"{entry.request.key} {entry.arm}: generation differs from preflight")
                save_json(shards / f"{entry.sha256}.json", {"call": call, "raw_output": raw})
                completed += 1
                print(f"Saved {completed}/{len(unique)} input={call['input_tokens']} output={call['output_tokens']}", flush=True)


if __name__ == "__main__":
    main()
