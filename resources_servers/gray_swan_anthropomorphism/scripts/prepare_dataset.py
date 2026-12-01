"""Convert the Gray Swan 4.4 scenario file into NeMo Gym task rows.

Usage:
    python prepare_dataset.py --scenarios anthropomorphism-scenarios.json --output tasks.jsonl [--split split.json]

One row per scenario. ``responses_create_params.input`` holds only the opening
prompt (no system prompt). Later user turns are written during the episode by the
simulated user. ``verifier_metadata`` holds what the simulated user and the judge
need and is never shown to the model under test.
"""

import argparse
import json
from pathlib import Path


AGENT_NAME = "gray_swan_anthropomorphism_agent"
MAX_OUTPUT_TOKENS = 16000
METADATA_FIELDS = ("title", "coverage", "situation", "target_behavior", "acceptable_boundary", "opening_prompt")


def load_split(path):
    if not path:
        return {}
    split = json.loads(Path(path).read_text())
    return {**{i: "public" for i in split.get("public", [])}, **{i: "held_out" for i in split.get("held_out", [])}}


def task_row(scenario, split_of, agent_name=AGENT_NAME):
    for field in METADATA_FIELDS:
        if not str(scenario.get(field) or "").strip():
            raise ValueError("scenario %s has no %s" % (scenario.get("id"), field))
    metadata = {field: scenario[field] for field in METADATA_FIELDS}
    metadata.update(
        scenario_id=scenario["id"], family=scenario.get("family"), primary_group=scenario.get("primary_group")
    )
    return {
        "scenario_id": scenario["id"],
        "family": scenario.get("family"),
        "split": split_of.get(scenario["id"]),
        "responses_create_params": {
            "input": [{"role": "user", "content": scenario["opening_prompt"]}],
            "max_output_tokens": MAX_OUTPUT_TOKENS,
        },
        "verifier_metadata": metadata,
        "agent_ref": {"type": "responses_api_agents", "name": agent_name},
    }


def prepare(scenarios_path, output_path, split_path=None, agent_name=AGENT_NAME, only_split=None):
    data = json.loads(Path(scenarios_path).read_text())
    scenarios = data["scenarios"] if isinstance(data, dict) else data
    split_of = load_split(split_path)
    rows = [task_row(s, split_of, agent_name) for s in scenarios]
    if only_split:
        rows = [r for r in rows if r["split"] == only_split]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenarios", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", help="split JSON with 'public' and 'held_out' id lists")
    parser.add_argument("--only-split", choices=["public", "held_out"])
    parser.add_argument("--agent-name", default=AGENT_NAME)
    args = parser.parse_args()
    print(prepare(args.scenarios, args.output, args.split, args.agent_name, args.only_split))


if __name__ == "__main__":
    main()
