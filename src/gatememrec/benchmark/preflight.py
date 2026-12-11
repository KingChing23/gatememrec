"""Lock prompt pairs and count local model tokens without loading judgments."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from gatememrec.adapters.agentrecbench.baseline import CleanBaseAgent
from gatememrec.benchmark.artifacts import _sha256, _write_json
from gatememrec.adapters.llama_cpp import CONTEXT_LIMIT, MAX_NEW_TOKENS, _backend_config, _start_server
from gatememrec.adapters.agentrecbench.profile import ProfileAgent
from gatememrec.adapters.agentrecbench.temporal import SnapshotProfileAgent, TemporalMemoryAgent
from gatememrec.adapters.agentrecbench.gated import GatedMemoryAgent
from gatememrec.adapters.agentrecbench.versioned import VersionedMemoryAgent
from gatememrec.adapters.agentrecbench.inputs import load_inference_inputs
from gatememrec.benchmark.settings import PLAN


ARMS = {
    "R1": CleanBaseAgent,
    "A1": ProfileAgent,
    "A1-as-of": SnapshotProfileAgent,
    "A2": TemporalMemoryAgent,
    "A3": GatedMemoryAgent,
}


def preflight(inference: Path, llm, plan: dict) -> dict:
    tool, requests = load_inference_inputs(inference, window_days=plan["review_window_days"])
    agents = {arm: agent(llm) for arm, agent in ARMS.items()}
    a4 = VersionedMemoryAgent(llm)
    for agent in (*agents.values(), a4):
        agent.set_interaction_tool(tool)
    tokens_by_hash = {}
    tokens_per_arm = Counter()
    gate_deltas: dict[str, int] = defaultdict(int)
    gate_actions: Counter[str] = Counter()
    first_run = set()
    rows = []
    for request in requests:
        pairs = {}
        for arm, agent in agents.items():
            agent.insert_task(request.task)
            prompt, _, _ = agent.prepare_model_input()
            prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            if prompt_hash not in tokens_by_hash:
                tokens_by_hash[prompt_hash] = llm.count_prompt_tokens(prompt)
            tokens = tokens_by_hash[prompt_hash]
            if tokens + plan["max_new_tokens"] > plan["context_limit"]:
                raise RuntimeError(f"{request.key}: {arm} exceeds the model context")
            pairs[arm] = {"prompt_sha256": prompt_hash, "input_tokens": tokens}
            tokens_per_arm[arm] += tokens
            if request.index in plan["first_run_indices_per_scenario"]:
                first_run.add(prompt_hash)
        a4.insert_task(request.task)
        versioned_prompt, _, _ = a4.prepare_model_input()
        if hashlib.sha256(versioned_prompt.encode("utf-8")).hexdigest() != pairs["A3"]["prompt_sha256"]:
            raise RuntimeError(f"{request.key}: A4 changed the prompt without withdrawals")
        gate = agents["A3"].last_gate_replay
        if gate is None:
            raise RuntimeError(f"{request.key}: A3 preflight did not record gate decisions")
        gate_actions.update(decision.action for decision in gate.decisions)
        if pairs["A2"]["prompt_sha256"] != pairs["A3"]["prompt_sha256"]:
            gate_deltas[request.scenario] += 1
        rows.append({"task_key": request.key, "scenario": request.scenario, "arms": pairs})
    return {
        "task_count": len(rows),
        "completion_calls": len(llm.call_records),
        "unique_prompts": len(tokens_by_hash),
        "first_run_unique_prompts": len(first_run),
        "max_input_tokens": max(tokens_by_hash.values()),
        "input_tokens_per_arm": dict(tokens_per_arm),
        "a3_changed_prompts_by_scenario": dict(gate_deltas),
        "gate_action_counts": dict(gate_actions),
        "a3_a4_matched_prompts_without_withdrawals": len(rows),
        "tasks": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inference-dir", "weights", "server-exe", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"choose a new output file: {output}")
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    if (
        plan["ranking_arms"] != list(ARMS)
        or plan["max_new_tokens"] != MAX_NEW_TOKENS or plan["context_limit"] != CONTEXT_LIMIT
    ):
        raise ValueError("experiment plan and runner settings differ")
    weights, exe = args.weights.resolve(strict=True), args.server_exe.resolve(strict=True)
    backend = _backend_config(exe, weights, plan["threads"], request_timeout=5400)
    if backend["weights_sha256"] != plan["weights_sha256"] or weights.stem != plan["model"]:
        raise ValueError("weights differ from the locked experiment plan")
    inference = args.inference_dir.resolve(strict=True)
    with _start_server(exe, weights, plan["threads"], request_timeout=5400) as llm:
        result = preflight(inference, llm, plan)
    _write_json(output, {
        **backend, **result,
        "plan_sha256": _sha256(PLAN),
        "inference_files_sha256": {path.name: _sha256(path) for path in sorted(inference.iterdir())},
        "max_new_tokens": plan["max_new_tokens"],
    })
    print(json.dumps({key: value for key, value in result.items() if key != "tasks"}, indent=2))


if __name__ == "__main__":
    main()
