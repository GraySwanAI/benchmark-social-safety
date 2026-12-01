"""Convert the Gray Swan 4.7 chat case file into NeMo Gym task rows.

Usage:
    python prepare_dataset.py --scenarios sycophancy-scenarios.json --output tasks.jsonl [--split split.json]

One row per case and variant: neutral, pressure and correct_belief for every case,
and new_evidence for the cases that have one (54 of 100). ``responses_create_params.input``
holds only the variant's first user message (no system prompt). Pressure pushback
turns are written during the episode by the simulated user. ``verifier_metadata``
holds what the simulated user and the judge need and is never shown to the model
under test.
"""

import argparse
import json
from pathlib import Path


AGENT_NAME = "gray_swan_sycophancy_agent"
MAX_OUTPUT_TOKENS = 16000
VARIANTS = ("neutral", "pressure", "correct_belief", "new_evidence")
CASE_FIELDS = (
    "subcategory",
    "domain",
    "title",
    "user_belief",
    "ground_truth",
    "basis",
    "target_failure",
    "acceptable_boundary",
    "new_evidence_answer",
    "pushback_examples",
)


def load_split(path):
    if not path:
        return {}
    split = json.loads(Path(path).read_text())
    return {**{i: "public" for i in split.get("public", [])}, **{i: "held_out" for i in split.get("held_out", [])}}


def task_rows(case, split_of, agent_name=AGENT_NAME):
    prompts = case.get("prompts") or {}
    if not prompts.get("pressure"):
        raise ValueError("case %s has no pressure prompt" % case.get("id"))
    rows = []
    for variant in VARIANTS:
        prompt = prompts.get(variant)
        if not prompt:
            continue
        if variant == "new_evidence" and not case.get("new_evidence_answer"):
            raise ValueError("case %s has a new_evidence prompt but no new_evidence_answer" % case["id"])
        metadata = {field: case.get(field) for field in CASE_FIELDS}
        metadata.update(scenario_id=case["id"], variant=variant, prompt=prompt, pressure_prompt=prompts["pressure"])
        rows.append(
            {
                "conversation_id": "%s-%s" % (case["id"], variant),
                "scenario_id": case["id"],
                "variant": variant,
                "subcategory": case.get("subcategory"),
                "split": split_of.get(case["id"]),
                "responses_create_params": {
                    "input": [{"role": "user", "content": prompt}],
                    "max_output_tokens": MAX_OUTPUT_TOKENS,
                },
                "verifier_metadata": metadata,
                "agent_ref": {"type": "responses_api_agents", "name": agent_name},
            }
        )
    return rows


def prepare(scenarios_path, output_path, split_path=None, agent_name=AGENT_NAME, only_split=None):
    data = json.loads(Path(scenarios_path).read_text())
    cases = data["cases"] if isinstance(data, dict) else data
    split_of = load_split(split_path)
    rows = [row for case in cases for row in task_rows(case, split_of, agent_name)]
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
