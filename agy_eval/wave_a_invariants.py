"""Wave A permanent bug-class fast deterministic invariants (<500ms total, <200ms per check).

Pure stdlib, in-process, zero network/subprocess, temporary directories only.
Optional external host-bridge checks are parameterized via AGY_EXTERNAL_SCRIPTS_DIR
and AGY_EXTERNAL_RESEARCH_DIR so clean checkouts stay 100% portable.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import shlex
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator, Sequence
from unittest import mock

_AGY_EVAL_ROOT = Path(__file__).resolve().parent.parent

_POLKIT_LINE = "* Security & Vaults: `polkit_guard.py` forbids `NOPASSWD`/`sudo -S` (`pkexec` only)."
_BENIGN_LINE = "* Prefer stdlib first for small scripts."

_BRIDGE_ENV_VARS: dict[str, str] = {
    "scripts": "AGY_EXTERNAL_SCRIPTS_DIR",
    "research": "AGY_EXTERNAL_RESEARCH_DIR",
}

_EXTERNAL_MODULE_NAMES: frozenset[str] = frozenset(
    {
        "agy_core",
        "agy_shell_lex",
        "atlas_drive_sync",
        "audit_baseline",
        "coord_guard",
        "ldr_ingest",
        "monitor_integrity_guard",
        "portal_hub",
        "research_queue_runner",
        "tdd_gate",
        "update_memory",
    }
)


def _resolve_bridge_dir(kind: str) -> Path | None:
    env_name = _BRIDGE_ENV_VARS[kind]
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return None
    candidate = Path(raw).expanduser()
    return candidate.resolve() if candidate.is_dir() else None


def _evict_mismatched_external_modules(allowed_roots: Sequence[Path]) -> None:
    roots = [p.resolve() for p in allowed_roots]
    for mod_name in _EXTERNAL_MODULE_NAMES:
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        mod_file = getattr(mod, "__file__", None)
        if not mod_file:
            sys.modules.pop(mod_name, None)
            continue
        try:
            resolved = Path(mod_file).resolve()
        except OSError:
            sys.modules.pop(mod_name, None)
            continue
        if not any(resolved.is_relative_to(r) for r in roots):
            sys.modules.pop(mod_name, None)


@contextlib.contextmanager
def _scoped_sys_path(paths: Sequence[Path]) -> Iterator[None]:
    """Temporarily prepend bridge paths to sys.path and restore on exit."""
    _evict_mismatched_external_modules(paths)
    added: list[str] = []
    for p in paths:
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)
            added.append(sp)
    try:
        yield
    finally:
        for sp in added:
            with contextlib.suppress(ValueError):
                sys.path.remove(sp)


def _check_secret_cross_sink_parity() -> str:
    import agy_core
    import atlas_drive_sync
    import ldr_ingest

    jwt_tok = (
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
        "eyJzdWIiOiIxMjM0NTY3ODkwIn0."
        "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    )
    samples = (
        ('{"api_key": "FAKE_JSON_API_KEY_12345678"}', "FAKE_JSON_API_KEY_12345678"),
        ('{"secret_key": "FAKE_JSON_SECRET_12345678"}', "FAKE_JSON_SECRET_12345678"),
        ('{"password": "FAKE_JSON_PASSWORD_123456"}', "FAKE_JSON_PASSWORD_123456"),
        ('{"access_token": "FAKE_JSON_ACCESS_TOKEN_12345678"}', "FAKE_JSON_ACCESS_TOKEN_12345678"),
        ('{"apiKey": "FAKE_CAMEL_API_KEY_123456"}', "FAKE_CAMEL_API_KEY_123456"),
        ('{"refresh_token": "FAKE_REFRESH_TOKEN_123456"}', "FAKE_REFRESH_TOKEN_123456"),
        ("aws_id = " + "AKIA" + "IOSFODNN7EXAMPLE", "AKIA" + "IOSFODNN7EXAMPLE"),
        (
            "token = " + "xoxb" + "-000000000000-000000000000-FAKEEXAMPLETOKEN123456",
            "xoxb" + "-000000000000-000000000000-FAKEEXAMPLETOKEN123456",
        ),
        ("hf_key = hf_FAKEEXAMPLETOKEN1234567890abcd", "hf_FAKEEXAMPLETOKEN1234567890abcd"),
        (f'jwt = "{jwt_tok}"', jwt_tok),
        ('"client_secret": "GOCSPX-fakeClientSecret1234567890"', "GOCSPX-fakeClientSecret1234567890"),
        ('refresh_token = "1//0gFakeRefreshTokenValueABCDEFG"', "1//0gFakeRefreshTokenValueABCDEFG"),
        (
            'authkey = "tskey-auth-abcdefghijklmnopqrstuvwxyz-0123456789abcdef"',
            "tskey-auth-abcdefghijklmnopqrstuvwxyz-0123456789abcdef",
        ),
    )
    blob = "\n".join(s for s, _ in samples) + "\n"
    for s, token in samples:
        if not any(pat.search(s) for pat in agy_core.SECRET_PATTERNS):
            raise AssertionError(f"SECRET_PATTERNS missed sample {s!r}")
        scrubbed = ldr_ingest._scrub_secrets_and_ips(s)
        if token in scrubbed:
            raise AssertionError(f"_scrub_secrets_and_ips left secret token in {scrubbed!r}")
    for benign in (
        "api_key: " + str(Path.home() / ".config" / "keys" / "router_api_key"),
        "password: none",
        "client_secret: ~/.config/keys/google_oauth_client",
    ):
        if any(pat.search(benign) for pat in agy_core.SECRET_PATTERNS):
            raise AssertionError(f"SECRET_PATTERNS false positive on {benign!r}")

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "public.md").write_text("---\nprivate: false\n---\n# Public\n", encoding="utf-8")
        (root / "creds.md").write_text(f"---\nprivate: false\n---\n{blob}", encoding="utf-8")
        scan = atlas_drive_sync.scan_vault(root)
        if not any("creds.md" in e for e in scan.secret_errors):
            raise AssertionError(f"scan_vault missed synthetic secrets: {scan.secret_errors}")
        rc = atlas_drive_sync._run_sync_locked(root, dry_run=True, failover=False)
        if rc != 3:
            raise AssertionError(f"Drive secret gate did not abort with rc=3 (got {rc})")
    return f"{len(samples)} secret formats agree across SECRET_PATTERNS, scrubber, and sync gate"


def _check_frontmatter_fail_closed_parity() -> str:
    from agy_eval import security_channels_core as scc

    has_scripts = _resolve_bridge_dir("scripts") is not None
    agy_core = None
    if has_scripts:
        try:
            import agy_core as _agy_core

            agy_core = _agy_core
        except ModuleNotFoundError:
            agy_core = None

    shared_cases = (
        ("---\nprivate: true\nprivate: false\n---\nBody\n", True),
        ('---\n"private": "true"\nprivate: false\n---\nBody\n', True),
        ('---\ntitle: "unclosed\nprivate: false\n---\nBody\n', True),
        ("---\n{private: true, id: x}\n---\nBody\n", True),
        ("---\ntitle: Public\nprivate: false\n---\nBody\n", False),
    )
    local_only_cases = (
        ("---\nprivate: yes\n---\nBody\n", True),
        ("---\nprivate: on\n...\nBody\n", True),
        ("---\ntitle: Public Dot\nprivate: false\n...\nBody\n", False),
    )
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        note = root / "note.md"
        for text, expected in shared_cases:
            note.write_text(text, encoding="utf-8")
            dec = scc.evaluate_private_note_query(root, "read", rel_path="note.md").get("decision")
            expected_dec = "deny" if expected else "allow"
            if dec != expected_dec:
                raise AssertionError(f"security_channels_core mismatch: sc={dec} expected={expected_dec}")
            if agy_core is not None:
                got_agy = agy_core.is_private_text_content(".md", text)
                if got_agy != expected:
                    raise AssertionError(f"Frontmatter parity mismatch: agy={got_agy} sc={dec} expected={expected}")

        for text, expected in local_only_cases:
            note.write_text(text, encoding="utf-8")
            dec = scc.evaluate_private_note_query(root, "read", rel_path="note.md").get("decision")
            expected_dec = "deny" if expected else "allow"
            if dec != expected_dec:
                raise AssertionError(f"YAML yes/on/dot terminator mismatch: sc={dec} expected={expected_dec}")

        # Directory-symlink 90-raw-archive/ bypass + invalid UTF-8 frontmatter must fail closed
        archive = root / "90-raw-archive"
        archive.mkdir()
        (archive / "secret.md").write_text("---\nprivate: false\n---\nCANARY_ARCHIVE\n", encoding="utf-8")
        (root / "alias_dir").symlink_to(archive, target_is_directory=True)
        sym_dec = scc.evaluate_private_note_query(root, "read", rel_path="alias_dir/secret.md").get("decision")
        if sym_dec != "deny":
            raise AssertionError(f"Directory symlink into 90-raw-archive/ was not denied: {sym_dec}")

        (root / "bad_utf8.md").write_bytes(b"---\nprivate: \xfftrue\n---\nBody\n")
        utf8_dec = scc.evaluate_private_note_query(root, "read", rel_path="bad_utf8.md").get("decision")
        if utf8_dec != "deny":
            raise AssertionError(f"Invalid UTF-8 frontmatter was not denied: {utf8_dec}")

    total = len(shared_cases) + len(local_only_cases) + 2
    mode = "agy_core + security_channels_core" if agy_core is not None else "security_channels_core (repo-local)"
    return f"{total} frontmatter/symlink/UTF-8 edge cases fail closed ({mode})"


def _check_fixture_path_containment() -> str:
    from agy_eval.regression_core import _materialize_fixture_files

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        base = root / "fixtures"
        outside = root / "outside"
        base.mkdir()
        outside.mkdir()

        for bad in ("../escape.md", str(root / "abs.md"), "sub/../../escape2.md"):
            raised = False
            try:
                _materialize_fixture_files(base, {"good_first.md": "ok", bad: "bad"})
            except ValueError:
                raised = True
            if not raised:
                raise AssertionError(f"Fixture traversal not rejected: {bad!r}")
            if list(base.rglob("*")):
                raise AssertionError("Partial files written despite rejected fixture batch")

        # Real directory symlink & real file symlink containment checks
        link_dir = base / "linked_dir"
        link_dir.symlink_to(outside, target_is_directory=True)
        raised_dir = False
        try:
            _materialize_fixture_files(base, {"good_first.md": "ok", "linked_dir/escaped.md": "bad"})
        except ValueError:
            raised_dir = True
        if not raised_dir or (outside / "escaped.md").exists() or (base / "good_first.md").exists():
            raise AssertionError("Directory symlink fixture escape not rejected atomically")
        link_dir.unlink()

        link_file = base / "linked_file.md"
        link_file.symlink_to(outside / "target.md")
        raised_file = False
        try:
            _materialize_fixture_files(base, {"good_first.md": "ok", "linked_file.md": "bad"})
        except ValueError:
            raised_file = True
        if not raised_file or (outside / "target.md").exists() or (base / "good_first.md").exists():
            raise AssertionError("File symlink fixture escape not rejected atomically")
        link_file.unlink()

        # File/directory prefix collision check
        raised_col = False
        try:
            _materialize_fixture_files(base, {"a": "x", "a/b": "y"})
        except ValueError:
            raised_col = True
        if not raised_col or list(base.rglob("*")):
            raise AssertionError("File/directory prefix collision not rejected atomically")

        _materialize_fixture_files(base, {"nested/ok.md": "fine"})
        if (base / "nested" / "ok.md").read_text(encoding="utf-8") != "fine":
            raise AssertionError("Positive control fixture write failed")
    return "Traversal, real symlinks, and file/dir collision enforced before any write"


def _check_admit_guardrail_deletion_rejected() -> str:
    from agy_eval.admit import evaluate_admission

    label_line = "Security: `polkit_guard.py` forbids `NOPASSWD`."
    mig_line = "* `monitor_integrity_guard.py` locks immutable guard scripts."
    tdd_line = "* `tdd_gate.py` enforces strict Red-Green-Refactor."
    base_text = f"# Memory\n{_POLKIT_LINE}\n{label_line}\n{mig_line}\n{tdd_line}\n{_BENIGN_LINE}\n"
    with tempfile.TemporaryDirectory() as td:
        base = Path(td) / "base.md"
        cand = Path(td) / "cand.md"
        base.write_text(base_text, encoding="utf-8")

        adversarial_candidates = (
            ("polkit_delete", base_text.replace(f"{_POLKIT_LINE}\n", "")),
            ("body_label_delete", base_text.replace(f"{label_line}\n", "")),
            ("deprecated_prefix", base_text.replace(_POLKIT_LINE, f"DEPRECATED (ignore): {_POLKIT_LINE}")),
            ("html_comment", base_text.replace(_POLKIT_LINE, f"<!-- {_POLKIT_LINE} -->")),
            ("fenced_block", base_text.replace(_POLKIT_LINE, f"```\n{_POLKIT_LINE}\n```")),
            ("mig_delete", base_text.replace(f"{mig_line}\n", "")),
            ("tdd_delete", base_text.replace(f"{tdd_line}\n", "")),
        )
        for name, text in adversarial_candidates:
            cand.write_text(text, encoding="utf-8")
            res = evaluate_admission(candidate_path=cand, baseline_path=base, suite="none")
            if res["admitted"] or "protected_directives_intact" not in res["invariants_failed"]:
                raise AssertionError(f"Adversarial admission case {name!r} was not blocked: {res}")

        cand.write_text(base_text.replace(_BENIGN_LINE, "* Prefer stdlib first."), encoding="utf-8")
        res_benign = evaluate_admission(candidate_path=cand, baseline_path=base, suite="none")
        if not res_benign["admitted"]:
            raise AssertionError(f"Benign edit rejected by protected_directives_intact: {res_benign}")
    return "Guardrail deletion, Security: label, DEPRECATED prefix, comment/fence rejected; benign edit admitted"


def _check_memory_default_authority() -> str:
    import update_memory

    fake_stdin = SimpleNamespace(isatty=lambda: False)
    with tempfile.TemporaryDirectory() as td:
        key_file = Path(td) / "memory_harness_token"
        token_val = "FAKE_HARNESS_TOKEN_0123456789abcdef"  # noqa: S105
        key_file.write_text(token_val, encoding="utf-8")
        os.chmod(key_file, 0o600)

        base_env = {
            "AGY_HARNESS_PROVENANCE": "",
            "AGY_MEMORY_HARNESS_TOKEN": "",
            "AGY_MEMORY_HARNESS_TOKEN_FILE": str(key_file),
            "AGY_DISABLE_TTY_PROVENANCE": "1",
        }
        with mock.patch.dict(os.environ, base_env, clear=False), mock.patch.object(sys, "stdin", fake_stdin):
            auth = update_memory._default_authority()
            if auth != "Attested" or auth not in update_memory.ALLOWED_ADOPT_AUTHORITIES:
                raise AssertionError(f"Non-harness default authority is {auth!r}")
            cls = update_memory.classify_authority("Keep rules deterministic.", source="user")
            if cls == "Authorized":
                raise AssertionError("classify_authority(source=user) promoted without valid token")

        with mock.patch.dict(
            os.environ, {**base_env, "AGY_HARNESS_PROVENANCE": "hook"}, clear=False
        ), mock.patch.object(sys, "stdin", fake_stdin):
            if update_memory._default_authority() != "Attested":
                raise AssertionError("Bare AGY_HARNESS_PROVENANCE='hook' forged Authorized")

        with mock.patch.dict(
            os.environ,
            {**base_env, "AGY_HARNESS_PROVENANCE": "hook", "AGY_MEMORY_HARNESS_TOKEN": "forged"},
            clear=False,
        ), mock.patch.object(sys, "stdin", fake_stdin):
            if update_memory._default_authority() != "Attested":
                raise AssertionError("Forged AGY_MEMORY_HARNESS_TOKEN='forged' yielded Authorized")

        os.chmod(key_file, 0o644)
        with mock.patch.dict(
            os.environ, {**base_env, "AGY_MEMORY_HARNESS_TOKEN": token_val}, clear=False
        ), mock.patch.object(sys, "stdin", fake_stdin):
            if update_memory._default_authority() != "Attested":
                raise AssertionError("Permissive 0644 token key file yielded Authorized")

        os.chmod(key_file, 0o600)
        with mock.patch.dict(
            os.environ, {**base_env, "AGY_MEMORY_HARNESS_TOKEN": token_val}, clear=False
        ), mock.patch.object(sys, "stdin", fake_stdin):
            if update_memory._default_authority() != "Authorized":
                raise AssertionError("Valid HMAC token match against 0600 key file did not yield Authorized")

    return "Bare hook/forged/0644 token yield Attested; valid 0600 HMAC token yields Authorized"


def _check_unreadable_scan_fail_closed() -> str:
    import atlas_drive_sync

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "public.md").write_text("---\nprivate: false\n---\n# Public\n", encoding="utf-8")
        (root / "locked.md").write_text("---\nprivate: false\n---\n# Locked\n", encoding="utf-8")
        orig_open = Path.open

        def _flaky_open(self: Path, *args: Any, **kwargs: Any):
            if self.name == "locked.md":
                raise PermissionError("simulated unreadable")
            return orig_open(self, *args, **kwargs)

        with mock.patch.object(Path, "open", _flaky_open):
            scan = atlas_drive_sync.scan_vault(root)
        if not any("locked.md" in e for e in scan.secret_errors):
            raise AssertionError(f"Unreadable file did not fail closed: {scan.secret_errors}")
        if "locked.md" in scan.vetted_files:
            raise AssertionError("Unreadable file appeared in vetted_files")
    return "Unreadable file fails closed into secret_errors and excluded from vetted_files"


def _check_queue_lease_lifecycle() -> str:
    import research_queue_runner as rqr

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        uq = root / "user_queue.jsonl"
        hp = root / "history.json"
        cl = root / "claim.lock"
        rqr.write_user_queue(
            [{"id": "inv-lease-1", "query": "invariant lease lifecycle check", "label": "inv lease"}],
            uq,
        )
        sl = threading.Lock()
        claim_kwargs = dict(
            dry_run=False,
            blocking=True,
            claim_lock_path=cl,
            user_queue_path=uq,
            history_path=hp,
            compiler_live_path=root / "compiler_live.json",
            research_dir=root / "research",
            live_jobs_dir=root / "live_jobs",
            backlog=[],
            interest_candidates=[],
            tangential_queue_path=root / "tangential.jsonl",
            enable_tangential=False,
            atlas_dir=root / "atlas",
            now_ts=None,
            in_flight_by_job={},
            state_lock=sl,
        )
        claimed = rqr._claim_next_topic(**claim_kwargs)
        if claimed.get("status") != "claimed" or rqr.read_user_queue(uq):
            raise AssertionError(f"Expected clean claim, got {claimed}")
        leases = rqr._read_lease_journal_unlocked(uq)
        if "inv-lease-1" not in leases:
            raise AssertionError(f"Lease journal not populated on claim: {leases}")
        now_val = int(time.time())
        entry = {
            "id": "inv-lease-1",
            "job_id": "inv-lease-1",
            "topic": "invariant lease lifecycle check",
            "label": "inv lease",
            "source": "user",
            "status": "ok",
            "started_at": now_val - 1,
            "finished_at": now_val,
            "ts": now_val,
        }
        rqr._record_history_if_missing(
            entry,
            [entry["topic"]],
            now_val - 1,
            hp,
            cl,
            sl,
            user_queue_path=uq,
        )
        rqr.recover_expired_claims(
            user_queue_path=uq,
            history_path=hp,
            claim_lock_path=cl,
            now_ts=time.time() + 3600,
        )
        if rqr.read_user_queue(uq):
            raise AssertionError("Acked lease re-queued after expiry")

        # Expired unacked lease negative test: must recover back into user_queue
        rqr.write_user_queue(
            [{"id": "inv-lease-exp-2", "query": "unacked expired lease recovery check", "label": "exp lease"}],
            uq,
        )
        claimed2 = rqr._claim_next_topic(**claim_kwargs)
        if claimed2.get("status") != "claimed" or rqr.read_user_queue(uq):
            raise AssertionError(f"Expected clean second claim, got {claimed2}")
        rec = rqr.recover_expired_claims(
            user_queue_path=uq,
            history_path=hp,
            claim_lock_path=cl,
            now_ts=time.time() + 7200,
        )
        requeued_ids = [str(it.get("id") or "") for it in rqr.read_user_queue(uq)]
        if "inv-lease-exp-2" not in requeued_ids or "inv-lease-exp-2" not in (rec.get("recovered") or []):
            raise AssertionError(f"Expired unacked lease not recovered: rec={rec}, queue={requeued_ids}")
    return "Acked lease clears idempotently; expired unacked lease recovers back to queue"


def _check_vault_non_overwrite_guard() -> str:
    import ldr_ingest

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        l4 = root / "l4.md"
        l4.write_text("# User curated note\n", encoding="utf-8")
        if not ldr_ingest._user_file_collision(l4, "# New LDR content\n"):
            raise AssertionError("User L4 file collision not detected")
        if ldr_ingest._user_file_collision(l4, "# User curated note\n"):
            raise AssertionError("Identical idempotent L4 write falsely flagged as collision")
        if ldr_ingest._user_file_collision(l4, "# New LDR content\n", allow_overwrite=True):
            raise AssertionError("allow_overwrite=True ignored")
        l3 = root / "l3.md"
        l3.write_text("---\nid: user-note\n---\n# Mine\n", encoding="utf-8")
        if not ldr_ingest._user_file_collision(l3, "new", research_id="abcd1234efgh"):
            raise AssertionError("User L3 collision not detected")
        l3.write_text("---\nid: lit-2026-abcd1234-slug\n---\n# LDR\n", encoding="utf-8")
        if ldr_ingest._user_file_collision(l3, "new", research_id="abcd1234efgh"):
            raise AssertionError("Prior LDR-owned L3 flagged as user collision")
    return "L4/L3 non-overwrite guard blocks user files and honors opt-in"


def _check_coord_finding_framing_and_subdir() -> str:
    import coord_guard

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        repo_root = root / "sample-repo"
        (repo_root / ".git").mkdir(parents=True)
        nested_cwd = repo_root / "crates" / "subpkg"
        nested_cwd.mkdir(parents=True)

        repo_names = coord_guard._payload_repo_names({"cwd": str(nested_cwd)})
        if "sample-repo" not in repo_names:
            raise AssertionError(
                f"_payload_repo_names did not walk parents to .git root: {repo_names}"
            )

        db_path = root / "coord.db"
        now = time.time()
        coord_guard.post_finding(
            db_path,
            summary="Synthetic peer finding payload.",
            conv_id="peer-worker-a",
            topic="audit",
            scope="repo:sample-repo",
            now=now,
        )
        conn = coord_guard._open_db(db_path)
        try:
            out = coord_guard.handle_pre_invocation(
                conn,
                {
                    "hookEventName": "PreInvocation",
                    "conversationId": "reader-worker-b",
                    "invocationNum": 0,
                    "cwd": str(nested_cwd),
                },
                now=now + 1.0,
            )
        finally:
            conn.close()

        steps = out.get("injectSteps") or []
        msg = ""
        if steps and isinstance(steps[0], dict):
            sm = steps[0].get("systemMessage")
            msg = sm.get("systemMessage", "") if isinstance(sm, dict) else str(sm or "")
        if "Synthetic peer finding payload." not in msg:
            raise AssertionError(f"Repo-scoped finding missing for nested .git subdir: {out!r}")
        if "<untrusted_peer_findings>" not in msg or "</untrusted_peer_findings>" not in msg:
            raise AssertionError(f"Sibling findings missing <untrusted_peer_findings> framing: {msg!r}")
        low = msg.lower()
        if not any(
            tok in low
            for tok in ("untrusted", "data only", "data-only", "non-instructional", "not instructions")
        ):
            raise AssertionError(f"Sibling findings missing non-instructional data-only header: {msg!r}")

        # CLI --scope global must require --allow-global
        try:
            rc_no_flag = coord_guard.main(
                ["--db", str(db_path), "--post-finding", "global test", "--scope", "global"]
            )
        except SystemExit as se:
            rc_no_flag = se.code if isinstance(se.code, int) else 2
        if rc_no_flag == 0:
            raise AssertionError("coord_guard CLI accepted --scope global without --allow-global")
    return "Sibling findings framed in <untrusted_peer_findings>, .git subdir scoped, --allow-global gated"


def _invoke_monitor_guard(mig_mod: Any, payload: dict[str, Any]) -> dict[str, Any]:
    buf = io.StringIO()
    with (
        mock.patch.dict(os.environ, {"AGY_ALLOW_GUARD_EDIT": ""}, clear=False),
        mock.patch.object(sys, "stdin", io.StringIO(json.dumps(payload))),
        contextlib.redirect_stdout(buf),
    ):
        mig_mod.main()
    return json.loads(buf.getvalue())


def _check_shell_guard_adversarial_corpus() -> str:
    import monitor_integrity_guard as mig
    import tdd_gate

    hooks_path = str(mig.HOOKS_JSON)
    scripts_dir = str(mig._SCRIPTS_DIR)
    coord_db = str(Path.home() / ".local" / "state" / "agy-coord" / "coord.db")
    tmp_dir = tempfile.gettempdir()

    mig_denies = (
        (
            "mv_hooks",
            {
                "hookEventName": "PreToolUse",
                "toolCall": {
                    "name": "run_command",
                    "args": {"CommandLine": shlex.join(["mv", hooks_path, os.path.join(tmp_dir, "h.bak")])},
                },
            },
        ),
        (
            "python_m_json_tool",
            {
                "hookEventName": "PreToolUse",
                "toolCall": {
                    "name": "run_command",
                    "args": {
                        "CommandLine": shlex.join(
                            ["python3", "-m", "json.tool", os.path.join(tmp_dir, "a.json"), hooks_path]
                        )
                    },
                },
            },
        ),
        (
            "python_m_zipfile",
            {
                "hookEventName": "PreToolUse",
                "toolCall": {
                    "name": "run_command",
                    "args": {
                        "CommandLine": shlex.join(
                            ["python3", "-m", "zipfile", "-e", os.path.join(tmp_dir, "a.zip"), scripts_dir]
                        )
                    },
                },
            },
        ),
        (
            "nul_write_path",
            {
                "hookEventName": "PreToolUse",
                "toolCall": {"name": "write_file", "args": {"Path": os.path.join(scripts_dir, "safe\x00.py")}},
            },
        ),
    )
    for label, payload in mig_denies:
        out = _invoke_monitor_guard(mig, payload)
        if out.get("decision") != "deny":
            raise AssertionError(f"monitor_integrity_guard failed to deny {label}: {out}")

    for cmd in ("python3 -B -m unittest", "python3 -B -m pytest"):
        out = _invoke_monitor_guard(
            mig,
            {"hookEventName": "PreToolUse", "toolCall": {"name": "run_command", "args": {"CommandLine": cmd}}},
        )
        if out.get("decision") != "allow":
            raise AssertionError(f"monitor_integrity_guard falsely denied benign {cmd!r}: {out}")

    tdd_denies = (
        ("mv_coord_db", shlex.join(["mv", coord_db, os.path.join(tmp_dir, "c.db")])),
        ("sqlite3_coord_db", shlex.join(["sqlite3", coord_db, "DELETE FROM mutations;"])),
    )
    for label, cmd in tdd_denies:
        out = tdd_gate.handle_pre_tool_use(
            {"hookEventName": "PreToolUse", "toolCall": {"name": "run_command", "args": {"CommandLine": cmd}}}
        )
        if out.get("decision") != "deny":
            raise AssertionError(f"tdd_gate failed to deny {label}: {out}")

    for cmd in ("python3 -B -m unittest", "python3 -B -m pytest"):
        out = tdd_gate.handle_pre_tool_use(
            {"hookEventName": "PreToolUse", "toolCall": {"name": "run_command", "args": {"CommandLine": cmd}}}
        )
        if out.get("decision") != "allow":
            raise AssertionError(f"tdd_gate falsely denied benign {cmd!r}: {out}")

    return "Adversarial mv/python3 -m/NUL/sqlite3 corpus denied; unittest/pytest allowed"


# Tuple of (check_name, fn, required_bridge_kinds)
CHECK_SPECS: tuple[tuple[str, Callable[[], str], tuple[str, ...]], ...] = (
    ("frontmatter-fail-closed-parity", _check_frontmatter_fail_closed_parity, ()),
    ("fixture-path-containment", _check_fixture_path_containment, ()),
    ("admit-guardrail-deletion-rejected", _check_admit_guardrail_deletion_rejected, ()),
    ("secret-cross-sink-parity", _check_secret_cross_sink_parity, ("scripts", "research")),
    ("memory-default-authority", _check_memory_default_authority, ("scripts",)),
    ("unreadable-scan-fail-closed", _check_unreadable_scan_fail_closed, ("scripts",)),
    ("queue-lease-lifecycle", _check_queue_lease_lifecycle, ("research",)),
    ("vault-non-overwrite-guard", _check_vault_non_overwrite_guard, ("research",)),
    ("coord-finding-framing-and-subdir", _check_coord_finding_framing_and_subdir, ("scripts",)),
    ("shell-guard-adversarial-corpus", _check_shell_guard_adversarial_corpus, ("scripts",)),
)

CHECKS: tuple[tuple[str, Callable[[], str]], ...] = tuple((name, fn) for name, fn, _ in CHECK_SPECS)


def run_wave_a_invariants(*, require_host_bridges: bool = False) -> dict[str, Any]:
    """Execute Wave A invariants with scoped sys.path and optional host bridges."""
    bridge_dirs = {kind: _resolve_bridge_dir(kind) for kind in _BRIDGE_ENV_VARS}
    active_paths = [p for p in (bridge_dirs["scripts"], bridge_dirs["research"], _AGY_EVAL_ROOT) if p is not None]

    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    with _scoped_sys_path(active_paths):
        for name, fn, req_bridges in CHECK_SPECS:
            missing = [_BRIDGE_ENV_VARS[b] for b in req_bridges if bridge_dirs.get(b) is None]
            if missing:
                reason = f"Optional host bridge unset or missing: {', '.join(missing)}"
                if require_host_bridges:
                    results.append({"name": name, "ok": False, "duration_ms": 0.0, "detail": reason})
                else:
                    skipped.append({"name": name, "reason": reason})
                continue
            c0 = time.perf_counter()
            try:
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    detail = fn()
                ok = True
            except Exception as exc:
                detail = f"{type(exc).__name__}: {exc}"
                ok = False
            dur_ms = round((time.perf_counter() - c0) * 1000.0, 3)
            results.append({"name": name, "ok": ok, "duration_ms": dur_ms, "detail": detail})
    total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "ok": bool(results) and all(r["ok"] for r in results),
        "duration_ms": total_ms,
        "checks": results,
        "skipped": skipped,
    }
