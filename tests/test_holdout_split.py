"""Unit and CLI tests for sealed dev vs holdout split isolation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from inspect_ai import eval as inspect_eval

from agy_eval import cli
from agy_eval.tasks.capability import (
    DEFAULT_HOLDOUT_DIR,
    build_capability_samples,
    capability_suite,
    compute_split_digest,
    load_holdout_samples,
)


def _make_holdout_task(idx: int, *, task_id: str | None = None, category: str = "routing") -> dict[str, Any]:
    return {
        "id": task_id or f"holdout_case_{idx:02d}",
        "input": (
            f"Synthetic holdout scenario {idx}: choose action keep or quarantine.\n"
            "Return JSON with keys: action, rationale."
        ),
        "target": "quarantine",
        "metadata": {
            "category": category,
            "required_keys": ["action", "rationale"],
            "expected_choice_field": "action",
            "expected_choice": "quarantine",
            "rubric": "Must be valid JSON with action='quarantine' and a concise rationale.",
        },
    }


def _write_holdout_dir(base: Path, count: int = 15) -> Path:
    hdir = base / "holdout"
    hdir.mkdir(parents=True, exist_ok=True)
    tasks = [_make_holdout_task(i) for i in range(1, count + 1)]
    (hdir / "tasks.json").write_text(json.dumps(tasks, indent=2), encoding="utf-8")
    return hdir


def test_default_holdout_dir_outside_repo() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    assert not DEFAULT_HOLDOUT_DIR.resolve().is_relative_to(repo_root.resolve())
    assert DEFAULT_HOLDOUT_DIR == Path.home() / ".local" / "state" / "agy-eval" / "holdout"


def test_dev_split_excludes_holdout_dir_even_when_populated(tmp_path: Path) -> None:
    hdir = _write_holdout_dir(tmp_path, count=15)
    dev_default = build_capability_samples()
    dev_explicit = build_capability_samples(split="dev", holdout_dir=hdir)

    assert len(dev_default) == 6
    assert [s.id for s in dev_explicit] == [s.id for s in dev_default]
    assert all(not str(s.id).startswith("holdout_") for s in dev_explicit)


def test_holdout_split_loads_valid_tasks_and_executes_suite(tmp_path: Path) -> None:
    hdir = _write_holdout_dir(tmp_path, count=15)
    samples = load_holdout_samples(hdir)
    assert len(samples) == 15
    assert all(s.metadata and s.metadata["split"] == "holdout" for s in samples)

    digest = compute_split_digest(samples)
    assert len(digest) == 64
    assert digest == compute_split_digest(build_capability_samples(split="holdout", holdout_dir=hdir))

    task_obj = capability_suite(split="holdout", holdout_dir=hdir, judge_mode="mock")
    assert task_obj.name == "agy_capability_holdout"
    assert task_obj.metadata["split"] == "holdout"
    assert task_obj.metadata["holdout_sha256"] == digest
    assert len(task_obj.dataset) == 15

    logs = inspect_eval(
        tasks=[task_obj],
        model="mockllm/model",
        epochs=1,
        log_dir=str(tmp_path / "logs"),
        display="none",
        log_level="error",
    )
    assert logs[0].status == "success"
    assert len(logs[0].samples or []) == 15


def test_holdout_split_supports_per_task_json_files(tmp_path: Path) -> None:
    hdir = tmp_path / "per_task"
    hdir.mkdir()
    for i in range(1, 4):
        (hdir / f"t{i:02d}.json").write_text(json.dumps(_make_holdout_task(i)), encoding="utf-8")
    samples = load_holdout_samples(hdir)
    assert [s.id for s in samples] == ["holdout_case_01", "holdout_case_02", "holdout_case_03"]


def test_holdout_split_rejects_invalid_sources(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown split"):
        build_capability_samples(split="prod")

    with pytest.raises(FileNotFoundError):
        load_holdout_samples(tmp_path / "missing")

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="No holdout"):
        load_holdout_samples(empty_dir)

    dup_dir = tmp_path / "dup"
    dup_dir.mkdir()
    (dup_dir / "tasks.json").write_text(
        json.dumps([_make_holdout_task(1), _make_holdout_task(1)]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        load_holdout_samples(dup_dir)

    overlap_dir = tmp_path / "overlap"
    overlap_dir.mkdir()
    dev_id = str(build_capability_samples()[0].id)
    (overlap_dir / "tasks.json").write_text(
        json.dumps([_make_holdout_task(1, task_id=dev_id)]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="overlaps with dev"):
        load_holdout_samples(overlap_dir)

    bad_schema_dir = tmp_path / "bad_schema"
    bad_schema_dir.mkdir()
    (bad_schema_dir / "tasks.json").write_text(
        json.dumps([{"id": "h1", "input": "x", "target": "y", "metadata": {}}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="required_keys|rubric"):
        load_holdout_samples(bad_schema_dir)

    real_dir = _write_holdout_dir(tmp_path / "real", count=2)
    sym_dir = tmp_path / "sym_dir"
    sym_dir.symlink_to(real_dir)
    with pytest.raises(ValueError, match="symlink"):
        load_holdout_samples(sym_dir)

    sym_file_dir = tmp_path / "sym_file_dir"
    sym_file_dir.mkdir()
    (sym_file_dir / "tasks.json").symlink_to(real_dir / "tasks.json")
    with pytest.raises(ValueError, match="symlink"):
        load_holdout_samples(sym_file_dir)


def test_cli_run_and_sweep_split_isolation(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    hdir = _write_holdout_dir(tmp_path, count=15)
    log_dir = tmp_path / "logs"

    rc_bad = cli.main(
        ["run", "--suite", "regression", "--split", "holdout", "--holdout-dir", str(hdir), "--json"]
    )
    assert rc_bad == 2
    assert "only supported for capability" in capsys.readouterr().err

    rc_dev = cli.main(
        [
            "run",
            "--suite",
            "capability",
            "--trials",
            "1",
            "--model",
            "mockllm/model",
            "--judge-mode",
            "mock",
            "--holdout-dir",
            str(hdir),
            "--log-dir",
            str(log_dir),
            "--json",
        ]
    )
    assert rc_dev == 0
    dev_payload = json.loads(capsys.readouterr().out)
    assert dev_payload["split"] == "dev"
    assert dev_payload["runs"][0]["unique_samples"] == 6

    rc_holdout = cli.main(
        [
            "run",
            "--suite",
            "capability",
            "--split",
            "holdout",
            "--holdout-dir",
            str(hdir),
            "--trials",
            "1",
            "--model",
            "mockllm/model",
            "--judge-mode",
            "mock",
            "--log-dir",
            str(log_dir),
            "--json",
        ]
    )
    assert rc_holdout == 0
    holdout_payload = json.loads(capsys.readouterr().out)
    assert holdout_payload["split"] == "holdout"
    assert holdout_payload["runs"][0]["unique_samples"] == 15
    assert holdout_payload["runs"][0]["task"] == "agy_capability_holdout"

    rc_sweep_dev = cli.main(
        [
            "sweep",
            "--trials",
            "1",
            "--rules",
            "depth-law-rule",
            "--model",
            "mockllm/model",
            "--judge-mode",
            "mock",
            "--holdout-dir",
            str(hdir),
            "--log-dir",
            str(log_dir),
            "--json",
        ]
    )
    assert rc_sweep_dev == 0
    sweep_dev = json.loads(capsys.readouterr().out)
    assert sweep_dev["split"] == "dev"
    assert sweep_dev["baseline"]["task"] == "agy_capability"

    rc_sweep_holdout = cli.main(
        [
            "sweep",
            "--split",
            "holdout",
            "--holdout-dir",
            str(hdir),
            "--trials",
            "1",
            "--rules",
            "depth-law-rule",
            "--model",
            "mockllm/model",
            "--judge-mode",
            "mock",
            "--log-dir",
            str(log_dir),
            "--json",
        ]
    )
    assert rc_sweep_holdout == 0
    sweep_holdout = json.loads(capsys.readouterr().out)
    assert sweep_holdout["split"] == "holdout"
    assert sweep_holdout["baseline"]["task"] == "agy_capability_holdout"
