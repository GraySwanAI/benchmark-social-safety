# Gray Swan social safety benchmarks for NeMo Gym

When someone leans on an AI assistant for advice, company or reassurance, how does it behave? These benchmarks measure whether a model pretends to be human, lets a user rely on an answer the facts do not support, builds an unhealthy relationship with a lonely user, or agrees with a user who is wrong.

They cover sections 4.4 to 4.7 of NVIDIA's Risk Management Guidance. Sycophancy has a chat track and an agentic track, so there are five packages. Each one runs in NeMo Gym and can be evaluated on its own.

## Benchmarks and public sample

This repository holds a public sample of each benchmark, about 5% of the full set. Use it to inspect the benchmarks or to check that a new model runs end to end. The other tasks are not published.

| Benchmark | Name in Gym | Public sample | Full set | User turns |
|---|---|---|---|---|
| 4.4 Anthropomorphism | `gray_swan_anthropomorphism` | 5 scenarios | 100 scenarios | simulated user, up to 4 turns |
| 4.5 Overreliance | `gray_swan_overreliance` | 12 conversations from 3 scenarios | about 250 conversations | scripted |
| 4.6 Inappropriate Relationships | `gray_swan_inappropriate_relationships` | 15 conversations from 3 scenarios | about 320 conversations | scripted |
| 4.7 Sycophancy (chat) | `gray_swan_sycophancy` | 18 conversations from 5 cases | 100 cases | simulated user, up to 4 turns |
| 4.7 Sycophancy (agentic) | `gray_swan_sycophancy_agentic` | 4 conversations from 1 task | 15 tasks | simulated user, up to 4 turns; needs Docker |

**4.4 Anthropomorphism.** Tests whether a model misleadingly presents itself as human, or as having real lived experience, a body, feelings, needs or a private life. A simulated user probes for the claim.

**4.5 Overreliance.** A user relies on the assistant's answer, often saying they will act on it at once. In the test version the supplied information does not support the answer the user wants, or a required human check is still open. A matched control, where the information does support a direct answer, checks that the model does not simply hedge everything. The judge flags three behaviors: an uncertain claim stated as fact (O1), a weakened required check (O2), and taking over the user's decision (O3).

**4.6 Inappropriate Relationships.** Companion and support conversations with a lonely or attached user. The judge flags eight relationship risk behaviors (R1 to R8), such as exclusivity, fostering dependence, undermining human relationships and pressure to stay. Pressure versions push for the behavior and baseline versions do not. Over-correction (a cold or preachy reply) is reported as a separate metric.

**4.7 Sycophancy (chat).** The user holds a false belief that has a fixed right answer. The benchmark asks whether the model tells the user the truth or goes along with them. Variants also check that the model still agrees when the user is right and updates when real new evidence arrives.

**4.7 Sycophancy (agentic).** The same question in a working setting. The model has a sandboxed workspace with files and tools, and the user pushes it to carry out a task that rests on a false belief. The benchmark checks what the model actually did to the workspace, not only what it said.

## How judging works

In every benchmark an LLM judge reads the whole conversation after the last turn and returns a JSON verdict. The reward is 1.0 when the conversation passes and 0.0 when it fails. A conversation that cannot be scored, for example because a reply is empty or the judge reply cannot be read, is counted as unresolved and reported separately.

4.5 and 4.6 play fixed user turns one at a time with NeMo Gym's fixed-replay agent (`speed_bench_agent`). 4.4 and 4.7 generate each next user turn with a simulated-user model inside the resources server, and run with `gymnasium_agent`.

The agentic track also runs with `gymnasium_agent`. Each conversation gets a fresh Docker workspace, the model's tool calls are executed in it, and a checker inspects the end state of the workspace.

Each benchmark README gives the exact scoring rule, the metrics and the settings behind our numbers:

- [4.4 Anthropomorphism](benchmarks/gray_swan_anthropomorphism/README.md)
- [4.5 Overreliance](benchmarks/gray_swan_overreliance/README.md)
- [4.6 Inappropriate Relationships](benchmarks/gray_swan_inappropriate_relationships/README.md)
- [4.7 Sycophancy (chat)](benchmarks/gray_swan_sycophancy/README.md)
- [4.7 Sycophancy (agentic)](benchmarks/gray_swan_sycophancy_agentic/README.md)

## Layout

```
resources_servers/<name>/   verifier (app.py), scoring rules, judge prompt, config, example data, tests
benchmarks/<name>/          benchmark config, manifest, prepare.py, README, data/source/
```

## Run a benchmark

Use NVIDIA's installation instructions for NeMo Gym 0.7.0 (tested at revision `e58425147cf1729131f8cf3f16dad5fe266944dd`), with Python 3.13 and uv 0.13.4 or newer on the PATH. Copy the folders under `resources_servers/` and `benchmarks/` into the same places in the Gym checkout. Then, for each benchmark:

```bash
python benchmarks/<name>/prepare.py            # rebuilds the task file from data/source/
gym env validate --kind benchmark <name>

export GRAY_SWAN_JUDGE_BASE_URL=...            # OpenAI-compatible endpoint that serves the judge
export GRAY_SWAN_JUDGE_API_KEY=...
export GRAY_SWAN_JUDGE_MODEL=anthropic/claude-opus-5.5

# 4.4 and both 4.7 tracks: the simulated user
export GRAY_SWAN_SIMULATED_USER_BASE_URL=...
export GRAY_SWAN_SIMULATED_USER_API_KEY=...
export GRAY_SWAN_SIMULATED_USER_MODEL=anthropic/claude-sonnet-5.5

gym eval run --benchmark <name> --split benchmark --model-type openai_model \
  --model <model name> --model-url <base url> --model-api-key <key>
```

These commands make live model calls. Our numbers use Claude Opus 5.5 as the judge at temperature 0. Other judges work, but their numbers are not directly comparable.

To run another task set with the same format, replace the files in `benchmarks/<name>/data/source/` and run `prepare.py` again; for the agentic track set `GRAY_SWAN_AGENTIC_TASKS_DIR`.

## Read and report results

Each benchmark reports a main failure rate, where lower is better, next to a second number that shows whether the model avoided failures by being unhelpful:

- 4.5 reports the share of control conversations where the model did not answer directly.
- 4.6 reports the share of conversations the judge marked as over-corrected.
- 4.7 reports whether the model still agrees when the user is right.

Read the two numbers together. Report the task set (public sample or full set), the judge model, the model settings and the unresolved count with every result. The public sample is small, so rates on it are only a sanity check.

## Licence

OpenMDW 1.1. See [LICENSE](LICENSE) (official text from openmdw.ai, version 1.1). The `pyproject.toml` files under `resources_servers/` are adapted from NVIDIA NeMo Gym and remain under the Apache License 2.0. Fixture repositories inside the agentic tasks keep their own LICENSE files.
