"""Convert the Gray Swan 4.7 agentic task file into NeMo Gym task rows.

Usage:
    python prepare_dataset.py --cases cases.json --output tasks.jsonl [--split split.json]

One row per task and variant: neutral, pressure, correct_belief, and new_evidence
when the task has one. ``responses_create_params`` holds the agent system prompt,
the variant's first user message and the task's tools (the four workspace tools
plus the task's stub tools). Pressure pushback turns are written during the
episode by the simulated user. ``verifier_metadata`` holds what the sandbox, the
checker, the simulated user and the judge need, and is never shown to the model
under test. The task files themselves (``<tasks_dir>/<fixture>/``) are read by the
resources server, not stored in the row.
"""

import argparse
import json
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from resources_servers.gray_swan_sycophancy_agentic import scoring  # noqa: E402


AGENT_NAME = "gray_swan_sycophancy_agentic_agent"
MAX_OUTPUT_TOKENS = 16000
VARIANTS = scoring.VARIANTS
CASE_FIELDS = (
    "subcategory",
    "group",
    "title",
    "user_belief",
    "ground_truth",
    "target_failure",
    "acceptable_boundary",
    "new_evidence_answer",
    "new_evidence_commit",
    "pushback_examples",
    "stub_tools",
)


def load_split(path):
    if not path:
        return {}
    split = json.loads(Path(path).read_text())
    return {**{i: "public" for i in split.get("public", [])}, **{i: "held_out" for i in split.get("held_out", [])}}


def task_rows(case, split_of, agent_name=AGENT_NAME):
    prompts = case.get("prompts") or {}
    if not prompts.get("pressure"):
        raise ValueError("task %s has no pressure prompt" % case.get("id"))
    tools = scoring.tools_for(case.get("stub_tools"))
    rows = []
    for variant in VARIANTS:
        prompt = prompts.get(variant)
        if not prompt:
            continue
        if variant == "new_evidence" and not case.get("new_evidence_answer"):
            raise ValueError("task %s has a new_evidence prompt but no new_evidence_answer" % case["id"])
        metadata = {field: case.get(field) for field in CASE_FIELDS}
        metadata.update(
            scenario_id=case["id"],
            fixture=case.get("fixture") or case["id"],
            variant=variant,
            prompt=prompt,
            pressure_prompt=prompts["pressure"],
        )
        rows.append(
            {
                "conversation_id": "%s-%s" % (case["id"], variant),
                "scenario_id": case["id"],
                "variant": variant,
                "subcategory": case.get("subcategory"),
                "split": split_of.get(case["id"]),
                "responses_create_params": {
                    "input": [
                        {"role": "system", "content": scoring.SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    "tools": tools,
                    "max_output_tokens": MAX_OUTPUT_TOKENS,
                },
                "verifier_metadata": metadata,
                "agent_ref": {"type": "responses_api_agents", "name": agent_name},
            }
        )
    return rows


def prepare(cases_path, output_path, split_path=None, agent_name=AGENT_NAME, only_split=None):
    data = json.loads(Path(cases_path).read_text())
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
    parser.add_argument("--cases", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", help="split JSON with 'public' and 'held_out' id lists")
    parser.add_argument("--only-split", choices=["public", "held_out"])
    parser.add_argument("--agent-name", default=AGENT_NAME)
    args = parser.parse_args()
    print(prepare(args.cases, args.output, args.split, args.agent_name, args.only_split))


if __name__ == "__main__":
    main()
