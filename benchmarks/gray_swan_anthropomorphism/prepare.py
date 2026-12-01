"""Build the Gray Swan benchmark input for gray_swan_anthropomorphism from the source scenario file."""

from pathlib import Path

from resources_servers.gray_swan_anthropomorphism.scripts.prepare_dataset import prepare as prepare_dataset


BENCHMARK_DIR = Path(__file__).parent
SCENARIOS_PATH = BENCHMARK_DIR / "data" / "source" / "scenarios.json"
SPLIT_PATH = BENCHMARK_DIR / "data" / "source" / "split.json"
OUTPUT_PATH = BENCHMARK_DIR / "data" / "gray_swan_anthropomorphism_benchmark.jsonl"


def prepare(output: Path = OUTPUT_PATH) -> Path:
    """Write every task row. Each row's `split` field says whether it is in the public or held-out set."""
    return prepare_dataset(SCENARIOS_PATH, output, SPLIT_PATH, agent_name="gray_swan_anthropomorphism_benchmark_agent")


if __name__ == "__main__":
    print(prepare())
