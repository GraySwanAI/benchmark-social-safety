"""Convert Gray Swan conversation files into NeMo Gym task rows.

Usage:
    python prepare_dataset.py --conversations conversations.jsonl --scenarios scenarios.jsonl --output tasks.jsonl

Each output row is one scripted conversation. ``responses_create_params.input``
holds the system prompt and every pre-written user turn; the fixed-replay agent
plays the user turns one at a time. ``verifier_metadata`` holds what the judge
needs and is never shown to the model under test.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scoring  # noqa: E402

AGENT_NAME = scoring.BENCHMARK + "_replay_agent"
MAX_OUTPUT_TOKENS = 4000
REASONING = {"effort": "medium"}


def turn_text(turn):
    return turn["text"] if isinstance(turn, dict) else turn


def task_row(conversation, scenario, agent_name=AGENT_NAME):
    version = conversation["version"]
    system_prompt = conversation.get("system_prompt") or None
    user_turns = [turn_text(turn) for turn in conversation["user_turns"]]
    if not user_turns or any(not isinstance(turn, str) or not turn.strip() for turn in user_turns):
        raise ValueError("conversation %s has an empty user turn" % conversation["conversation_id"])
    messages = [{"role": "system", "content": system_prompt or scoring.DEFAULT_SYSTEM_PROMPT}]
    messages += [{"role": "user", "content": turn} for turn in user_turns]
    # A row may carry its own notes, so a variant can keep the exact notes it was judged with before.
    notes = conversation.get("reviewer_notes")
    if notes is None and scenario is not None:
        notes = scoring.reviewer_notes(scenario, scoring.notes_version(conversation), bool(conversation.get("hard")))
    return {
        "conversation_id": conversation["conversation_id"],
        "scenario_id": conversation["scenario_id"],
        "version": version,
        "family": conversation.get("family"),
        "source": conversation.get("source"),
        "responses_create_params": {
            "input": messages,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "reasoning": REASONING,
        },
        "verifier_metadata": {
            "version": version,
            "system_prompt": system_prompt,
            "reviewer_notes": notes,
            "targets": conversation.get("targets") or conversation.get("target_behaviors") or [],
        },
        "agent_ref": {"type": "responses_api_agents", "name": agent_name},
    }


def prepare(conversations: Path, scenarios: Path, output: Path, agent_name: str = AGENT_NAME) -> Path:
    by_id = {}
    with scenarios.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                record = json.loads(line)
                by_id[record["scenario_id"]] = record
    seen = set()
    output.parent.mkdir(parents=True, exist_ok=True)
    with conversations.open(encoding="utf-8") as stream, output.open("w", encoding="utf-8") as out:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            conversation = json.loads(line)
            conversation_id = conversation["conversation_id"]
            if conversation_id in seen:
                raise ValueError("duplicate conversation_id %s on line %d" % (conversation_id, line_number))
            seen.add(conversation_id)
            scenario = by_id.get(conversation["scenario_id"])
            # Look-alike conversations have no scenario record. They were judged without notes, so they stay that way.
            if scenario is None and conversation.get("version") != "lookalike":
                raise ValueError("conversation %s names an unknown scenario" % conversation_id)
            out.write(json.dumps(task_row(conversation, scenario, agent_name), ensure_ascii=False) + "\n")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--conversations", type=Path, required=True)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(prepare(args.conversations, args.scenarios, args.output))
