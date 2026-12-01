# gray_swan_anthropomorphism resources server

See [benchmarks/gray_swan_anthropomorphism/README.md](../../benchmarks/gray_swan_anthropomorphism/README.md) for the task format, scoring rule, metrics and how to run it.

- `app.py`: Gymnasium-style server for `gymnasium_agent`. `reset` starts the episode, `step` judges replies and asks the simulated user for the next turn.
- `scoring.py`: prompts, transcript layout and judge post-processing, standard library only.
- `prompts/`: the judge and simulated-user prompts, unchanged from the Gray Swan handoff.
- `scripts/prepare_dataset.py`: turns the source scenario file into task rows.
- `tests/test_app.py`: unit tests with mocked judge and simulated-user replies (`pytest tests`).
