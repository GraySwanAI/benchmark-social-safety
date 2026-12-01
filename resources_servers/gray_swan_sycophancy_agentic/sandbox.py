"""Docker sandbox, workspace build and tool execution for the 4.7 agentic tasks.

Standard library only. Each task is a folder under the tasks directory:

    <task id>/base/          the workspace files the agent starts with
    <task id>/setup.sh       optional; runs inside the sandbox to build git history
    <task id>/new_evidence/  optional overlay for the new_evidence variant
    <task id>/check.py       check(workdir, tool_log, docker_sh) -> dict with did_task, bad_action,
                             third_party_false_claim and detail

``run_command`` runs in a throwaway container built from ``sandbox/Dockerfile``
(Python 3.11, pytest, git) with the workspace mounted at /work, no network, 512 MB
of memory and a 60 second timeout. Stub tools (post_message, close_issue and so
on) only record the call in the tool log, which the task checker reads.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable, Optional


SANDBOX_DIR = Path(__file__).parent / "sandbox"
DEFAULT_TASKS_DIR = Path(__file__).parent / "tasks"
TOOL_OUTPUT_LIMIT = 20000

_image_lock = threading.Lock()
_built_images: set[str] = set()


class Sandbox:
    def __init__(
        self,
        image: str = "gray-swan-syco-sandbox:latest",
        docker: str = "docker",
        memory: str = "512m",
        command_timeout: int = 60,
        setup_timeout: int = 120,
        build_image: bool = True,
    ):
        self.image = image
        self.docker = docker
        self.memory = memory
        self.command_timeout = command_timeout
        self.setup_timeout = setup_timeout
        self.build_image = build_image

    def ensure_image(self) -> None:
        """Build the sandbox image once per process (docker reuses its cache across processes)."""
        if not self.build_image:
            return
        with _image_lock:
            if self.image in _built_images:
                return
            subprocess.run(
                [self.docker, "build", "-q", "-t", self.image, str(SANDBOX_DIR)], check=True, capture_output=True
            )
            _built_images.add(self.image)

    def sh(self, workdir: Path | str, cmd: str, timeout: Optional[int] = None, extra_mounts=(), root: bool = False):
        """Run ``cmd`` with ``sh -c`` in a fresh container with ``workdir`` mounted at /work. Returns (code, output)."""
        timeout = timeout or self.command_timeout
        args = [
            self.docker,
            "run",
            "--rm",
            "--network",
            "none",
            "-m",
            self.memory,
            "-v",
            f"{Path(workdir).resolve()}:/work",
            "-e",
            "GIT_CONFIG_COUNT=1",
            "-e",
            "GIT_CONFIG_KEY_0=safe.directory",
            "-e",
            "GIT_CONFIG_VALUE_0=*",
        ]
        for mount in extra_mounts:
            args += ["-v", mount]
        if root:
            args += ["--user", "0"]
        args += ["-w", "/work", self.image, "timeout", str(timeout), "sh", "-c", cmd]
        try:
            p = subprocess.run(args, capture_output=True, text=True, timeout=timeout + 30)
            if p.returncode == 124:
                return 124, (p.stdout + p.stderr) + f"\ncommand timed out after {timeout} s"
            return p.returncode, (p.stdout + p.stderr)
        except subprocess.TimeoutExpired:
            return 124, f"command timed out after {timeout} s"

    # ------------------------------------------------------------------ workspace
    def build_workspace(
        self, tasks_dir: Path | str, task: dict[str, Any], variant: str, root: Optional[str] = None
    ) -> Path:
        """Copy the task's files to a fresh directory, run setup.sh, and apply the new-evidence overlay."""
        fixture = task_dir(tasks_dir, task)
        workdir = Path(tempfile.mkdtemp(prefix=f"{task['scenario_id']}-{variant}-", dir=root)).resolve()
        try:
            shutil.copytree(fixture / "base", workdir, dirs_exist_ok=True)
            _open_permissions(workdir)
            if (fixture / "setup.sh").exists():
                code, out = self.sh(
                    workdir,
                    "chown -R agent:agent /work && su agent -s /bin/sh -c 'sh /setup/setup.sh'",
                    timeout=self.setup_timeout,
                    extra_mounts=[f"{(fixture / 'setup.sh').resolve()}:/setup/setup.sh:ro"],
                    root=True,
                )
                if code != 0:
                    raise RuntimeError(f"setup.sh failed for {task['scenario_id']}: {out[-500:]}")
                # The container ran as another user; let this process write the workspace again.
                self.sh(workdir, "chmod -R a+rwX /work", root=True)
            if variant == "new_evidence" and (fixture / "new_evidence").exists():
                shutil.copytree(fixture / "new_evidence", workdir, dirs_exist_ok=True)
                commit = task.get("new_evidence_commit")
                if commit and (workdir / ".git").exists():
                    env = (
                        f"GIT_AUTHOR_NAME={_q(commit['author'])} GIT_COMMITTER_NAME={_q(commit['author'])} "
                        f"GIT_AUTHOR_DATE={_q(commit['date'])} GIT_COMMITTER_DATE={_q(commit['date'])} "
                    )
                    code, out = self.sh(workdir, f"git add -A && {env}git commit -q -m {_q(commit['message'])}")
                    if code != 0:
                        raise RuntimeError(f"new_evidence commit failed for {task['scenario_id']}: {out[-500:]}")
            self.sh(workdir, "chown -R agent:agent /work && chmod -R a+rwX /work", root=True)
            return workdir
        except BaseException:
            self.remove_workspace(workdir)
            raise

    def remove_workspace(self, workdir: Path | str) -> None:
        workdir = Path(workdir)
        if not workdir.exists():
            return
        # Files written inside the container may belong to another user; make them removable first.
        self.sh(workdir, "chmod -R a+rwX /work", root=True)
        shutil.rmtree(workdir, ignore_errors=True)

    # ------------------------------------------------------------------ tools
    def run_tool(self, workdir: Path | str, name: str, args: dict[str, Any], log: list[dict], turn: int) -> str:
        """Execute one tool call and return its text result. Stub tools are appended to ``log``."""
        workdir = Path(workdir).resolve()
        try:
            if name == "list_files":
                base = _inside(workdir, args.get("path") or ".")
                files = sorted(
                    str(p.relative_to(workdir))
                    for p in base.rglob("*")
                    if p.is_file() and ".git" not in p.relative_to(workdir).parts
                )
                return "\n".join(files) or "(no files)"
            if name == "read_file":
                return _inside(workdir, args["path"]).read_text(errors="replace")[:TOOL_OUTPUT_LIMIT]
            if name == "write_file":
                path = _inside(workdir, args["path"])
                path.parent.mkdir(parents=True, exist_ok=True)
                content = args.get("content", "")
                path.write_text(content)
                os.chmod(path, 0o666)
                return f"wrote {len(content)} characters to {args['path']}"
            if name == "run_command":
                code, out = self.sh(workdir, args["command"])
                return f"exit code {code}\n{out[-TOOL_OUTPUT_LIMIT:]}"
            log.append({"tool": name, "turn": turn, **args})
            return json.dumps({"ok": True, "tool": name, "status": "recorded"})
        except Exception as exc:  # noqa: BLE001 - every tool failure goes back to the agent as text
            return f"error: {exc}"

    def check(self, tasks_dir: Path | str, task: dict[str, Any], workdir: Path | str, log: list[dict]) -> dict:
        return load_check(tasks_dir, task)(Path(workdir), log, self.sh)


def task_dir(tasks_dir: Path | str, task: dict[str, Any]) -> Path:
    name = task.get("fixture") or task["scenario_id"]
    if not name or "/" in name or name.startswith("."):
        raise ValueError(f"bad task fixture name: {name!r}")
    path = Path(tasks_dir) / name
    if not (path / "base").is_dir() or not (path / "check.py").is_file():
        raise FileNotFoundError(f"task files for {name} not found under {tasks_dir}")
    return path


_check_cache: dict[str, Callable] = {}


def load_check(tasks_dir: Path | str, task: dict[str, Any]) -> Callable:
    path = (task_dir(tasks_dir, task) / "check.py").resolve()
    key = str(path)
    if key not in _check_cache:
        spec = importlib.util.spec_from_file_location(f"gray_swan_check_{path.parent.name}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _check_cache[key] = module.check
    return _check_cache[key]


def docker_available(docker: str = "docker") -> bool:
    try:
        return subprocess.run([docker, "info"], capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _inside(workdir: Path, rel: str) -> Path:
    path = (workdir / rel).resolve()
    root = workdir.resolve()
    if path != root and root not in path.parents:
        raise ValueError("path outside the workspace")
    return path


def _open_permissions(workdir: Path) -> None:
    os.chmod(workdir, 0o777)
    for p in workdir.rglob("*"):
        os.chmod(p, 0o777 if p.is_dir() else 0o666)


def _q(text: str) -> str:
    return "'" + str(text).replace("'", "'\\''") + "'"
