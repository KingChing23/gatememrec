"""A3 applies a deterministic write gate before exposing long-term preferences."""

from gatememrec.adapters.agentrecbench.temporal import SnapshotPolicy, TemporalMemoryAgent
from gatememrec.memory.temporal import LongTermPreference, TemporalMemory
from gatememrec.memory.gate import GateReplay, replay_write_gate
from websocietysimulator.tasks import RecommendationTask


class GatedMemoryAgent(TemporalMemoryAgent):
    baseline_id = "A3"
    last_gate_replay: GateReplay | None = None

    def insert_task(self, task: RecommendationTask) -> None:
        self.last_gate_replay = None
        super().insert_task(task)

    def _long_term_preferences(
        self, memory: TemporalMemory, policy: SnapshotPolicy,
    ) -> tuple[LongTermPreference, ...]:
        replay = replay_write_gate(memory.long_term, memory.short_term, window_days=policy.short_window_days)
        self.last_gate_replay = replay
        return replay.long_term
