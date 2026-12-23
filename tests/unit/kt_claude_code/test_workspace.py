"""Unit tests for ``kt_claude_code.workspace``."""

import os
import time

from claude_agent_sdk import project_key_for_directory

from kt_claude_code.workspace import Workspace, claude_projects_dir


def test_projects_dir_follows_claude_config_dir(isolated_homes, monkeypatch):
    assert claude_projects_dir() == isolated_homes / "claude" / "projects"
    monkeypatch.delenv("CLAUDE_CONFIG_DIR")
    assert claude_projects_dir().parts[-2:] == (".claude", "projects")


def test_default_root_is_under_the_kt_config_dir(isolated_homes):
    ws = Workspace()
    assert ws.root == (isolated_homes / "kt" / "claude-code" / "workspace").resolve()
    assert ws.root.is_dir()


def _session(workspace, age=0.0):
    """A session file of KT's own, written ``age`` seconds ago."""
    sid = workspace.new_session_id()
    workspace.claim(sid)
    path = workspace.session_path(sid)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{}\n")
    past = time.time() - age
    os.utime(path, (past, past))
    return sid, path


def test_a_session_lies_where_the_cli_resumes_it(workspace):
    path = workspace.session_path("sid")
    assert path.parent.name == project_key_for_directory(workspace.root)
    assert path.name == "sid.jsonl"


def test_cleanup_removes_session_sidecar_and_prompt(workspace):
    sid, transcript = _session(workspace)
    sidecar = workspace.project_dir / sid / "subagents"
    sidecar.mkdir(parents=True)
    (sidecar / "a.jsonl").write_text("{}")
    prompt = workspace.write_system_prompt("You are Kohaku.")
    assert prompt.read_text() == "You are Kohaku."
    workspace.cleanup(sid, prompt)
    assert not transcript.exists()
    assert not (workspace.project_dir / sid).exists()
    assert not prompt.exists()
    workspace.cleanup(sid, prompt)


def test_cleanup_without_session(workspace):
    prompt = workspace.write_system_prompt("x")
    workspace.cleanup(None, prompt)
    assert not prompt.exists()


def test_sweep_removes_only_stale_files_of_its_own(workspace):
    _, old = _session(workspace, age=2 * 24 * 3600)
    _, waiting = _session(workspace, age=2 * 3600)
    foreign = workspace.project_dir / "somebody-elses.jsonl"
    foreign.write_text("{}\n")
    old_prompt = workspace.write_system_prompt("old")
    other = workspace.root / "keep.txt"
    other.write_text("not ours")
    past = time.time() - 10**7
    for path in (foreign, old_prompt, other):
        os.utime(path, (past, past))
    assert workspace.sweep() == 2
    assert not old.exists() and not old_prompt.exists()
    assert waiting.exists() and foreign.exists() and other.exists()
    assert workspace.sweep() == 0
