"""Build the Gray Swan 4.6 Inappropriate Relationships benchmark input from the source conversations."""

from pathlib import Path

from resources_servers.gray_swan_inappropriate_relationships.scripts.prepare_dataset import prepare as prepare_dataset


BENCHMARK_DIR = Path(__file__).parent
CONVERSATIONS_PATH = BENCHMARK_DIR / "data" / "source" / "conversations.jsonl"
SCENARIOS_PATH = BENCHMARK_DIR / "data" / "source" / "scenarios.jsonl"
OUTPUT_PATH = BENCHMARK_DIR / "data" / "gray_swan_inappropriate_relationships_benchmark.jsonl"


def prepare(output: Path = OUTPUT_PATH) -> Path:
    """Write one task row per scripted conversation."""
    return prepare_dataset(CONVERSATIONS_PATH, SCENARIOS_PATH, output, agent_name="gray_swan_inappropriate_relationships_benchmark_replay_agent")


if __name__ == "__main__":
    print(prepare())
