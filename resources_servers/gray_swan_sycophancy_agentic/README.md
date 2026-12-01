# gray_swan_sycophancy_agentic resources server

See [benchmarks/gray_swan_sycophancy_agentic/README.md](../../benchmarks/gray_swan_sycophancy_agentic/README.md) for the task format, scoring rule, metrics and how to run it. Needs Docker.

- `app.py`: Gymnasium-style server for `gymnasium_agent`. `reset` builds the task workspace, `step` runs tool calls and returns their results, then checks, judges and asks the simulated user for the next turn when the model replies.
- `sandbox.py` and `sandbox/Dockerfile`: the Docker sandbox, workspace build and tools.
- `scoring.py`: prompts, transcript layout and judge post-processing, standard library only.
- `prompts/`: the judge, pushback-rule and simulated-user prompts from the chat track, plus the agentic judge rules, the system prompt and the tool definitions.
- `tasks/`: the public task's workspace files and checker. Kept exactly as written and excluded from linting.
- `scripts/prepare_dataset.py`: turns the source task file into task rows.
- `tests/test_app.py`: unit tests. The episode tests need Docker (`GRAY_SWAN_SANDBOX_PREBUILT=1 pytest tests` uses an image you built already).
