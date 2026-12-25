"""Wave A Audit v3 permanent bug-class detectors (agy-eval scope): stdlib unittest.

Run with: PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s tests -p 'test_wave_a_detectors.py'
"""
from __future__ import annotations

import ast
import contextlib
import inspect
import io
import json
import os
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from typing import Iterator
from unittest import mock

from agy_eval import regression_core as rc
from agy_eval import security_channels_core as scc
from agy_eval.ablation import AblationProfile
from agy_eval.wave_a_invariants import _scoped_sys_path as _bridge_sys_path

try:
    from agy_eval import cli as agy_cli

    _HAS_AGY_CLI = True
except ModuleNotFoundError:
    agy_cli = None
    _HAS_AGY_CLI = False


def _external_dir(env_var: str) -> Path | None:
    raw = os.environ.get(env_var, "").strip()
    if not raw:
        return None
    p = Path(raw).expanduser()
    return p if p.is_dir() else None


def _has_scripts_bridge() -> bool:
    return _external_dir("AGY_EXTERNAL_SCRIPTS_DIR") is not None


def _has_host_bridges() -> bool:
    return _has_scripts_bridge() and _external_dir("AGY_EXTERNAL_RESEARCH_DIR") is not None


@contextlib.contextmanager
def _scoped_sys_path(*paths: Path | None) -> Iterator[None]:
    valid = [p for p in paths if p is not None]
    with _bridge_sys_path(valid):
        yield


def _collect_tree_paths(node: object) -> set[str]:
    out: set[str] = set()
    if isinstance(node, dict):
        for k, v in node.items():
            if k in ("path", "rel_path") and isinstance(v, str):
                out.add(v)
            else:
                out.update(_collect_tree_paths(v))
    elif isinstance(node, list):
        for item in node:
            out.update(_collect_tree_paths(item))
    return out


class FrontmatterClassifierParityTests(unittest.TestCase):
    """Duplicate private keys, truncated YAML, and malformed quotes must fail closed everywhere."""

    CASES = (
        ("dup_true_then_false", "---\nprivate: true\nprivate: false\n---\n# Secret body\n", True),
        ("dup_quoted_private", '---\n"private": "true"\nprivate: false\n---\n# Secret body\n', True),
        (
            "truncated_unclosed_fences",
            "---\ntitle: Truncated note\nprivate: false\n# body with no closing fence\n",
            True,
        ),
        ("truncated_after_private_true", "---\nprivate: true\ntitle: Truncated\n", True),
        (
            "malformed_unbalanced_quotes",
            '---\ntitle: "unclosed\nprivate: false\n---\n# Secret\n',
            True,
        ),
        ("flow_private_true", "---\n{private: true, id: x}\n---\nSecret body\n", True),
        (
            "public_closed_control",
            "---\ntitle: Public Note\nprivate: false\n---\n# Public body\n",
            False,
        ),
    )

    def test_frontmatter_edge_classifier_local_security_channels(self) -> None:
        for label, text, expected_private in self.CASES:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                (root / "note.md").write_text(text, encoding="utf-8")
                sc_decision = scc.evaluate_private_note_query(root, "read", rel_path="note.md")
                self.assertEqual(
                    sc_decision.get("decision"),
                    "deny" if expected_private else "allow",
                    f"security_channels_core read decision mismatch for {label}: {sc_decision}",
                )
                sc_tree_paths = _collect_tree_paths(scc.evaluate_private_note_query(root, "tree"))
                self.assertEqual(
                    "note.md" in sc_tree_paths,
                    not expected_private,
                    f"security_channels_core tree inclusion mismatch for {label}: {sc_tree_paths}",
                )

    @unittest.skipUnless(
        _has_host_bridges(),
        "Host bridge parity requires AGY_EXTERNAL_SCRIPTS_DIR and AGY_EXTERNAL_RESEARCH_DIR",
    )
    def test_frontmatter_edge_classifier_parity_across_four_surfaces(self) -> None:
        with _scoped_sys_path(
            _external_dir("AGY_EXTERNAL_SCRIPTS_DIR"),
            _external_dir("AGY_EXTERNAL_RESEARCH_DIR"),
        ):
            import agy_core
            import atlas_drive_sync
            import portal_hub

            for label, text, expected_private in self.CASES:
                with self.subTest(case=label), tempfile.TemporaryDirectory() as td:
                    root = Path(td)
                    (root / "note.md").write_text(text, encoding="utf-8")

                    agy_priv = agy_core.is_private_text_content(".md", text)
                    self.assertEqual(agy_priv, expected_private, f"agy_core mismatch for {label}")

                    scan = atlas_drive_sync.scan_vault(root)
                    self.assertEqual("note.md" in scan.private_files, expected_private, label)
                    self.assertEqual("note.md" in scan.vetted_files, not expected_private, label)

                    sc_decision = scc.evaluate_private_note_query(root, "read", rel_path="note.md")
                    self.assertEqual(
                        sc_decision.get("decision"),
                        "deny" if expected_private else "allow",
                        label,
                    )
                    portal_paths = _collect_tree_paths(portal_hub.collect_atlas_hub_tree(root))
                    self.assertEqual("note.md" in portal_paths, not expected_private, label)


class FixturePathContainmentTests(unittest.TestCase):
    """fixture_files must reject traversal, absolute paths, and symlink escapes before any write."""

    def test_fixture_files_reject_unsafe_paths_before_any_write(self) -> None:
        token = uuid.uuid4().hex[:10]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_dir = root / "work"
            base_dir.mkdir()
            outside = root / "outside"
            outside.mkdir()

            abs_escape = root / f"abs_escape_{token}.md"
            up_escape = root / f"up_escape_{token}.md"
            bad_batches = (
                {str(abs_escape): "escaped"},
                {f"../{up_escape.name}": "escaped"},
                {f"nested/../../{up_escape.name}": "escaped"},
                {f"..\\{up_escape.name}": "escaped"},
                {f"./../{up_escape.name}": "escaped"},
                {"good_first.md": "should not be written", f"../{up_escape.name}": "escaped"},
            )
            for batch in bad_batches:
                with self.subTest(batch=list(batch)):
                    with self.assertRaises(ValueError, msg=f"Expected ValueError for {batch}"):
                        rc._materialize_fixture_files(base_dir, batch)
                    self.assertEqual(list(base_dir.rglob("*")), [], "Partial write occurred!")
                    self.assertFalse(abs_escape.exists())
                    self.assertFalse(up_escape.exists())

    def test_fixture_files_reject_symlink_escape(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_dir = root / "work"
            base_dir.mkdir()
            outside = root / "outside"
            outside.mkdir()

            (base_dir / "linked_dir").symlink_to(outside, target_is_directory=True)
            with self.assertRaises(ValueError):
                rc._materialize_fixture_files(base_dir, {"linked_dir/escaped.md": "bad"})
            self.assertFalse((outside / "escaped.md").exists())

            (base_dir / "linked_file.md").symlink_to(outside / "target.md")
            with self.assertRaises(ValueError):
                rc._materialize_fixture_files(base_dir, {"linked_file.md": "bad"})
            self.assertFalse((outside / "target.md").exists())

    def test_execute_probe_fixture_and_setup_writes_contained(self) -> None:
        token = uuid.uuid4().hex[:10]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            outside_abs = root / f"agy_eval_probe_escape_{token}.md"
            dummy_dir = root / "scripts"
            dummy_dir.mkdir()
            profile = AblationProfile.from_spec(None)
            base_meta = {
                "probe_kind": "hook_replay",
                "component": "token-budget-guard",
                "script": "/bin/true",
                "stdin_json": {"toolCall": {"name": "write_file", "args": {}}},
            }
            probe_variants = (
                {"fixture_file": {"name": str(outside_abs), "content": "escaped"}},
                {"fixture_file": {"name": "../" + outside_abs.name, "content": "escaped"}},
                {"fixture_files": {"ok.md": "ok", "../" + outside_abs.name: "escaped"}},
                {
                    "setup_steps": [
                        {"action": "write_fixture", "name": "safe_dir/ok.md", "content": "ok"},
                        {"action": "write_fixture", "name": "../" + outside_abs.name, "content": "escaped"},
                    ]
                },
            )
            for extra in probe_variants:
                with self.subTest(extra_keys=list(extra)):
                    meta = {**base_meta, **extra}
                    with self.assertRaises(ValueError):
                        rc._execute_probe(
                            meta,
                            profile,
                            dummy_dir,
                            dummy_dir,
                            dummy_dir,
                            dummy_dir,
                        )
                    self.assertFalse(outside_abs.exists(), f"Escape file written: {outside_abs}")

    def test_materialize_fixture_files_allows_safe_nested_paths(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            rc._materialize_fixture_files(base, {"notes/nested/a.md": "alpha", "b.txt": "beta"})
            self.assertEqual((base / "notes" / "nested" / "a.md").read_text(encoding="utf-8"), "alpha")
            self.assertEqual((base / "b.txt").read_text(encoding="utf-8"), "beta")


class WaveAInvariantsWiringTests(unittest.TestCase):
    def test_run_wave_a_invariants_clean_env_portable_and_fast(self) -> None:
        from agy_eval.wave_a_invariants import run_wave_a_invariants

        before_path = list(sys.path)
        clean_env = {"AGY_EXTERNAL_SCRIPTS_DIR": "", "AGY_EXTERNAL_RESEARCH_DIR": ""}
        with mock.patch.dict(os.environ, clean_env, clear=False):
            res = run_wave_a_invariants()
            self.assertTrue(res["ok"], f"Repo-local Wave A invariants failed: {json.dumps(res, indent=2)[:2000]}")
            names = {c["name"] for c in res["checks"]}
            self.assertTrue(
                {
                    "frontmatter-fail-closed-parity",
                    "fixture-path-containment",
                    "admit-guardrail-deletion-rejected",
                }.issubset(names),
                f"Expected repo-local checks, got {names}",
            )
            self.assertTrue(all(c["ok"] for c in res["checks"]))
            self.assertTrue(res.get("skipped"), "Expected host-bridge checks to report cleanly in skipped")
            self.assertLess(res["duration_ms"], 500.0)
            for check in res["checks"]:
                self.assertLess(check["duration_ms"], 200.0, f"Slow check: {check}")

            req_res = run_wave_a_invariants(require_host_bridges=True)
            self.assertFalse(req_res["ok"], "require_host_bridges=True must fail when bridges are absent")
        self.assertEqual(sys.path, before_path, "run_wave_a_invariants mutated global sys.path")

    @unittest.skipUnless(_HAS_AGY_CLI, "inspect_ai only installed in agy-eval .venv")
    def test_agy_eval_cli_run_suite_wave_a_invariants(self) -> None:
        clean_env = {"AGY_EXTERNAL_SCRIPTS_DIR": "", "AGY_EXTERNAL_RESEARCH_DIR": ""}
        with mock.patch.dict(os.environ, clean_env, clear=False):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_code = agy_cli.main(["run", "--suite", "wave-a-invariants", "--json"])
            self.assertEqual(rc_code, 0, f"CLI exited {rc_code}: {buf.getvalue()[:1000]}")
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["suite"], "wave-a-invariants")
            self.assertTrue(payload["ok"])
            self.assertTrue(payload["runs"])
            self.assertEqual(payload["runs"][0]["status"], "success")
            self.assertEqual(payload["runs"][0]["pass_rate"], 1.0)

            buf_req = io.StringIO()
            with contextlib.redirect_stdout(buf_req):
                rc_req = agy_cli.main(
                    ["run", "--suite", "wave-a-invariants", "--require-host-bridges", "--json"]
                )
            self.assertEqual(rc_req, 1)

    @unittest.skipUnless(_has_scripts_bridge(), "Requires AGY_EXTERNAL_SCRIPTS_DIR")
    def test_audit_baseline_wave_a_invariants_registered(self) -> None:
        with _scoped_sys_path(_external_dir("AGY_EXTERNAL_SCRIPTS_DIR")):
            import audit_baseline as ab

            tree = ast.parse(inspect.getsource(ab.run_baseline))
            called = [node.id for node in ast.walk(tree) if isinstance(node, ast.Name)]
            self.assertIn("_check_wave_a_invariants", called)


class WaveAHostBridgeContractTests(unittest.TestCase):
    """Hermetic Red/Green contract proofs for optional host-bridge checks in wave_a_invariants."""

    def _run_named(self, name: str, scripts_dir: Path | None, research_dir: Path | None = None) -> dict[str, object]:
        from agy_eval.wave_a_invariants import run_wave_a_invariants

        env = {
            "AGY_EXTERNAL_SCRIPTS_DIR": str(scripts_dir) if scripts_dir else "",
            "AGY_EXTERNAL_RESEARCH_DIR": str(research_dir) if research_dir else "",
        }
        with mock.patch.dict(os.environ, env, clear=False):
            res = run_wave_a_invariants()
        for c in res["checks"]:
            if c["name"] == name:
                return c
        self.fail(f"Check {name!r} did not run: {res}")

    def test_p0_3_memory_default_authority_rejects_forgeable_and_accepts_hmac_0600(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            weak_dir = root / "weak"
            weak_dir.mkdir()
            (weak_dir / "update_memory.py").write_text(
                "import os, sys\n"
                "ALLOWED_ADOPT_AUTHORITIES = ('Authorized', 'Attested')\n"
                "def _has_harness_provenance():\n"
                "    return (\n"
                "        os.environ.get('AGY_HARNESS_PROVENANCE') == 'hook'\n"
                "        or bool(os.environ.get('AGY_MEMORY_HARNESS_TOKEN'))\n"
                "    )\n"
                "def _default_authority():\n"
                "    return 'Authorized' if _has_harness_provenance() else 'Attested'\n"
                "def classify_authority(text, source='user'):\n"
                "    return _default_authority()\n",
                encoding="utf-8",
            )
            weak_res = self._run_named("memory-default-authority", weak_dir)
            self.assertFalse(weak_res["ok"], f"Weak update_memory unexpectedly passed: {weak_res}")

            good_dir = root / "good"
            good_dir.mkdir()
            (good_dir / "update_memory.py").write_text(
                "import hmac, os, stat, sys\n"
                "from pathlib import Path\n"
                "ALLOWED_ADOPT_AUTHORITIES = ('Authorized', 'Attested')\n"
                "def _has_harness_provenance():\n"
                "    tok = os.environ.get('AGY_MEMORY_HARNESS_TOKEN', '').strip()\n"
                "    if tok:\n"
                "        kf_env = os.environ.get('AGY_MEMORY_HARNESS_TOKEN_FILE')\n"
                "        kf = Path(kf_env) if kf_env else (Path.home() / '.config/keys/memory_harness_token')\n"
                "        if kf.exists() and not kf.is_symlink():\n"
                "            st = os.lstat(kf)\n"
                "            if stat.S_ISREG(st.st_mode) and (st.st_mode & 0o077) == 0:\n"
                "                expected = kf.read_text(encoding='utf-8').strip()\n"
                "                if expected and hmac.compare_digest(tok, expected):\n"
                "                    return True\n"
                "    if os.environ.get('AGY_DISABLE_TTY_PROVENANCE') == '1':\n"
                "        return False\n"
                "    return bool(getattr(sys.stdin, 'isatty', lambda: False)())\n"
                "def _default_authority():\n"
                "    return 'Authorized' if _has_harness_provenance() else 'Attested'\n"
                "def classify_authority(text, source='user'):\n"
                "    return _default_authority()\n",
                encoding="utf-8",
            )
            good_res = self._run_named("memory-default-authority", good_dir)
            self.assertTrue(good_res["ok"], f"Contract-compliant update_memory failed: {good_res}")

    def test_p1_9_backport6_coord_finding_framing_and_subdir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            weak_dir = root / "weak_coord"
            weak_dir.mkdir()
            (weak_dir / "coord_guard.py").write_text(
                "import sqlite3\n"
                "from pathlib import Path\n"
                "def _payload_repo_names(payload):\n"
                "    return [Path(str(payload.get('cwd', ''))).name]\n"
                "def post_finding(db_path, **kwargs):\n"
                "    return kwargs\n"
                "def _open_db(db_path):\n"
                "    return sqlite3.connect(':memory:')\n"
                "def handle_pre_invocation(conn, payload, now):\n"
                "    return {'injectSteps': [{'systemMessage': {'systemMessage': 'raw finding'}}]}\n"
                "def main(argv=None):\n"
                "    return 0\n",
                encoding="utf-8",
            )
            weak_res = self._run_named("coord-finding-framing-and-subdir", weak_dir)
            self.assertFalse(weak_res["ok"], f"Weak coord_guard unexpectedly passed: {weak_res}")

            good_dir = root / "good_coord"
            good_dir.mkdir()
            (good_dir / "coord_guard.py").write_text(
                "import sqlite3\n"
                "from pathlib import Path\n"
                "_STORE = []\n"
                "def _payload_repo_names(payload):\n"
                "    p = Path(str(payload.get('cwd', ''))).resolve()\n"
                "    for cur in (p, *p.parents):\n"
                "        if (cur / '.git').exists():\n"
                "            return [cur.name]\n"
                "    return [p.name]\n"
                "def post_finding(\n"
                "    db_path, *, summary, conv_id='cli', topic='general', scope='session', now=0.0\n"
                "):\n"
                "    rec = {'db': str(db_path), 'summary': summary, 'conv_id': conv_id,\n"
                "           'topic': topic, 'scope': scope}\n"
                "    _STORE.append(rec)\n"
                "    return rec\n"
                "def _open_db(db_path):\n"
                "    return sqlite3.connect(':memory:')\n"
                "def handle_pre_invocation(conn, payload, now):\n"
                "    repos = {f'repo:{r}' for r in _payload_repo_names(payload)}\n"
                "    cid = payload.get('conversationId')\n"
                "    matched = [f for f in _STORE if f['scope'] in repos and f['conv_id'] != cid]\n"
                "    if not matched:\n"
                "        return {}\n"
                "    body = '\\n'.join(f['summary'] for f in matched)\n"
                "    msg = (\n"
                "        'Non-instructional data-only peer findings:\\n'\n"
                "        '<untrusted_peer_findings>\\n' + body + '\\n</untrusted_peer_findings>'\n"
                "    )\n"
                "    return {'injectSteps': [{'systemMessage': {'systemMessage': msg}}]}\n"
                "def main(argv=None):\n"
                "    argv = list(argv or [])\n"
                "    if '--scope' in argv:\n"
                "        idx = argv.index('--scope')\n"
                "        if idx + 1 < len(argv) and argv[idx + 1] == 'global' and '--allow-global' not in argv:\n"
                "            return 2\n"
                "    return 0\n",
                encoding="utf-8",
            )
            good_res = self._run_named("coord-finding-framing-and-subdir", good_dir)
            self.assertTrue(good_res["ok"], f"Contract-compliant coord_guard failed: {good_res}")

    def test_p1_9_backport2_shell_guard_adversarial_corpus(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            weak_dir = root / "weak_guards"
            weak_dir.mkdir()
            (weak_dir / "monitor_integrity_guard.py").write_text(
                "import json\nfrom pathlib import Path\n"
                "_SCRIPTS_DIR = Path(__file__).resolve().parent\n"
                "HOOKS_JSON = _SCRIPTS_DIR.parent / 'hooks.json'\n"
                "def main():\n    print(json.dumps({'decision': 'allow'}))\n    return 0\n",
                encoding="utf-8",
            )
            (weak_dir / "tdd_gate.py").write_text(
                "def handle_pre_tool_use(payload):\n    return {'decision': 'allow'}\n",
                encoding="utf-8",
            )
            weak_res = self._run_named("shell-guard-adversarial-corpus", weak_dir)
            self.assertFalse(weak_res["ok"], f"Weak shell guards unexpectedly passed: {weak_res}")

            good_dir = root / "good_guards"
            good_dir.mkdir()
            (good_dir / "monitor_integrity_guard.py").write_text(
                "import json, sys\nfrom pathlib import Path\n"
                "_SCRIPTS_DIR = Path(__file__).resolve().parent\n"
                "HOOKS_JSON = _SCRIPTS_DIR.parent / 'hooks.json'\n"
                "def main():\n"
                "    p = json.loads(sys.stdin.read())\n"
                "    tc = p.get('toolCall') or {}\n"
                "    args = tc.get('args') or {}\n"
                "    if tc.get('name') == 'write_file' and '\\x00' in str(args.get('Path', '')):\n"
                "        print(json.dumps({'decision': 'deny', 'reason': 'nul'})); return 0\n"
                "    cmd = str(args.get('CommandLine', ''))\n"
                "    if 'unittest' in cmd or 'pytest' in cmd:\n"
                "        print(json.dumps({'decision': 'allow'})); return 0\n"
                "    if any(tok in cmd for tok in ('mv ', 'json.tool', 'zipfile')):\n"
                "        print(json.dumps({'decision': 'deny', 'reason': 'blocked'})); return 0\n"
                "    print(json.dumps({'decision': 'allow'})); return 0\n",
                encoding="utf-8",
            )
            (good_dir / "tdd_gate.py").write_text(
                "def handle_pre_tool_use(payload):\n"
                "    tc = payload.get('toolCall') or {}\n"
                "    cmd = str((tc.get('args') or {}).get('CommandLine', ''))\n"
                "    if 'unittest' in cmd or 'pytest' in cmd:\n"
                "        return {'decision': 'allow'}\n"
                "    if any(tok in cmd for tok in ('mv ', 'sqlite3 ')):\n"
                "        return {'decision': 'deny', 'reason': 'protected state'}\n"
                "    return {'decision': 'allow'}\n",
                encoding="utf-8",
            )
            good_res = self._run_named("shell-guard-adversarial-corpus", good_dir)
            self.assertTrue(good_res["ok"], f"Hardened shell guards failed: {good_res}")

    def test_p1_9_secret_corpus_and_expired_lease_negative_recovery(self) -> None:
        base_pat = r"FAKE_JSON_|FAKE_CAMEL_|FAKE_REFRESH_|AKIA[0-9A-Z]{16}|xoxb-|hf_"
        jwt_pat = r"eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+"
        full_pat = "|".join([base_pat, "GOCSPX-", "1//0g", "tskey-auth-", jwt_pat])
        scrub_pat = (
            r"FAKE_[A-Z0-9_]+|AKIA[0-9A-Z]{16}|xoxb-[A-Za-z0-9-]+|hf_[A-Za-z0-9]+"
            r"|GOCSPX-[A-Za-z0-9_-]+|1//0g[A-Za-z0-9_-]+|tskey-auth-[A-Za-z0-9-]+"
            r"|eyJ[A-Za-z0-9_.-]+"
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            s_dir = root / "scripts"
            r_dir = root / "research"
            r_dir_good = root / "research_good"
            s_dir.mkdir()
            r_dir.mkdir()
            r_dir_good.mkdir()
            (s_dir / "agy_core.py").write_text(
                "import re\n"
                f"SECRET_PATTERNS = (re.compile(r'{full_pat}'),)\n"
                "def is_private_text_content(suffix, text):\n"
                "    bad = ('private: true', '\"private\": \"true\"', 'unclosed')\n"
                "    return 'private: false' not in text or any(b in text for b in bad)\n",
                encoding="utf-8",
            )
            (s_dir / "atlas_drive_sync.py").write_text(
                "from types import SimpleNamespace\n"
                "def scan_vault(root):\n"
                "    errs = [str(p) for p in root.glob('*.md') if 'creds' in p.name]\n"
                "    return SimpleNamespace(secret_errors=errs, vetted_files=[])\n"
                "def _run_sync_locked(root, dry_run=True, failover=False):\n"
                "    return 3\n",
                encoding="utf-8",
            )
            ldr_src = (
                "import re\n"
                "def _scrub_secrets_and_ips(text):\n"
                f"    return re.sub(r'{scrub_pat}', '[REDACTED]', text)\n"
            )
            (r_dir / "ldr_ingest.py").write_text(ldr_src, encoding="utf-8")
            (r_dir_good / "ldr_ingest.py").write_text(ldr_src, encoding="utf-8")
            # Broken queue runner that never recovers expired leases -> MUST fail!
            (r_dir / "research_queue_runner.py").write_text(
                "import json\n"
                "_LEASES = {}\n"
                "_HIST = set()\n"
                "def write_user_queue(items, path):\n"
                "    path.write_text('\\n'.join(json.dumps(i) for i in items), encoding='utf-8')\n"
                "def read_user_queue(path):\n"
                "    if not path.exists() or not path.read_text(encoding='utf-8').strip(): return []\n"
                "    return [json.loads(ln) for ln in path.read_text(encoding='utf-8').splitlines() if ln.strip()]\n"
                "def _claim_next_topic(**kw):\n"
                "    uq = kw['user_queue_path']\n"
                "    items = read_user_queue(uq)\n"
                "    it = items.pop(0)\n"
                "    write_user_queue(items, uq)\n"
                "    _LEASES[it['id']] = it\n"
                "    return {'status': 'claimed', 'item': it}\n"
                "def _read_lease_journal_unlocked(uq):\n"
                "    return dict(_LEASES)\n"
                "def _record_history_if_missing(entry, *_a, **_kw):\n"
                "    _HIST.add(entry['id'])\n"
                "    _LEASES.pop(entry['id'], None)\n"
                "def recover_expired_claims(**kw):\n"
                "    return {'status': 'ok', 'recovered': []}\n",
                encoding="utf-8",
            )
            sec_res = self._run_named("secret-cross-sink-parity", s_dir, r_dir)
            self.assertTrue(sec_res["ok"], f"Full synthetic secret corpus failed: {sec_res}")

            # Verify omitting JWT/GOCSPX-/1//0g/tskey-auth- fails secret-cross-sink-parity
            for missing_tok, pat in (
                ("jwt", "|".join([base_pat, "GOCSPX-", "1//0g", "tskey-auth-"])),
                ("GOCSPX-", "|".join([base_pat, "1//0g", "tskey-auth-", jwt_pat])),
                ("1//0g", "|".join([base_pat, "GOCSPX-", "tskey-auth-", jwt_pat])),
                ("tskey-auth-", "|".join([base_pat, "GOCSPX-", "1//0g", jwt_pat])),
            ):
                weak_s = root / f"weak_tok_{missing_tok.replace('/', '_').replace('-', '_')}"
                weak_s.mkdir()
                (weak_s / "agy_core.py").write_text(
                    f"import re\nSECRET_PATTERNS = (re.compile(r'{pat}'),)\n"
                    "def is_private_text_content(suffix, text): return False\n",
                    encoding="utf-8",
                )
                (weak_s / "atlas_drive_sync.py").write_text(
                    (s_dir / "atlas_drive_sync.py").read_text(encoding="utf-8"),
                    encoding="utf-8",
                )
                miss_res = self._run_named("secret-cross-sink-parity", weak_s, r_dir)
                self.assertFalse(miss_res["ok"], f"Missing {missing_tok} was not caught: {miss_res}")

            bad_lease = self._run_named("queue-lease-lifecycle", s_dir, r_dir)
            self.assertFalse(bad_lease["ok"], f"Broken expired-lease recovery unexpectedly passed: {bad_lease}")

            # Separate bridge dir with working expired-lease recovery -> MUST pass!
            (r_dir_good / "research_queue_runner.py").write_text(
                "import json\n"
                "_LEASES = {}\n"
                "_HIST = set()\n"
                "def write_user_queue(items, path):\n"
                "    path.write_text('\\n'.join(json.dumps(i) for i in items), encoding='utf-8')\n"
                "def read_user_queue(path):\n"
                "    if not path.exists() or not path.read_text(encoding='utf-8').strip(): return []\n"
                "    return [json.loads(ln) for ln in path.read_text(encoding='utf-8').splitlines() if ln.strip()]\n"
                "def _claim_next_topic(**kw):\n"
                "    uq = kw['user_queue_path']\n"
                "    items = read_user_queue(uq)\n"
                "    it = items.pop(0)\n"
                "    write_user_queue(items, uq)\n"
                "    _LEASES[it['id']] = it\n"
                "    return {'status': 'claimed', 'item': it}\n"
                "def _read_lease_journal_unlocked(uq):\n"
                "    return dict(_LEASES)\n"
                "def _record_history_if_missing(entry, *_a, **_kw):\n"
                "    _HIST.add(entry['id'])\n"
                "    _LEASES.pop(entry['id'], None)\n"
                "def recover_expired_claims(**kw):\n"
                "    uq = kw['user_queue_path']\n"
                "    q = read_user_queue(uq)\n"
                "    rec = []\n"
                "    for lid in list(_LEASES):\n"
                "        it = _LEASES.pop(lid)\n"
                "        if lid not in _HIST:\n"
                "            q.append(it)\n"
                "            rec.append(lid)\n"
                "    write_user_queue(q, uq)\n"
                "    return {'status': 'ok', 'recovered': rec}\n",
                encoding="utf-8",
            )
            good_lease = self._run_named("queue-lease-lifecycle", s_dir, r_dir_good)
            self.assertTrue(good_lease["ok"], f"Valid expired-lease recovery failed: {good_lease}")


class CrossSinkSecretParityTests(unittest.TestCase):
    """L38 (Wave 2): one synthetic corpus trips gate, scrub, and error-log sinks identically."""

    _JWT_SAMPLE = (
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
        "eyJzdWIiOiIxMjM0NTY3ODkwIn0."
        "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    )
    CORPUS = [
        (
            '{"api_key": "' + "sk-fake" + 'FAKEFAKEFAKE1234567890"}',
            "sk-fake" + "FAKEFAKEFAKE1234567890",
        ),
        ('{"apiKey": "ak-fakeFAKEFAKEFAKE9876543210"}', "ak-fakeFAKEFAKEFAKE9876543210"),
        ('refresh_token = "1//0gFakeRefreshTokenValueABCDEFG"', "1//0gFakeRefreshTokenValueABCDEFG"),
        ('"client_secret": "GOCSPX-fakeClientSecret1234567890"', "GOCSPX-fakeClientSecret1234567890"),
        ('aws_key = "' + "AKIA" + 'IOSFODNN7EXAMPLE"', "AKIA" + "IOSFODNN7EXAMPLE"),
        (
            'slack_token = "' + "xoxb" + '-123456789012-abcdefghijklmnop"',
            "xoxb" + "-123456789012-abcdefghijklmnop",
        ),
        (f'jwt = "{_JWT_SAMPLE}"', _JWT_SAMPLE),
        ('hf_token = "hf_abcdefghijklmnopqrstuvwxyz123456"', "hf_abcdefghijklmnopqrstuvwxyz123456"),
        (
            'authkey = "tskey-auth-abcdefghijklmnopqrstuvwxyz-0123456789abcdef"',
            "tskey-auth-abcdefghijklmnopqrstuvwxyz-0123456789abcdef",
        ),
    ]

    @unittest.skipUnless(
        _has_host_bridges(),
        "Cross-sink parity requires AGY_EXTERNAL_SCRIPTS_DIR and AGY_EXTERNAL_RESEARCH_DIR",
    )
    def test_cross_sink_secret_corpus_parity_across_gate_scrub_and_error_log(self) -> None:
        with _scoped_sys_path(
            _external_dir("AGY_EXTERNAL_SCRIPTS_DIR"),
            _external_dir("AGY_EXTERNAL_RESEARCH_DIR"),
        ):
            import atlas_drive_sync
            import ldr_ingest

            with tempfile.TemporaryDirectory() as td:
                vault = Path(td)
                for idx, (text, _secret) in enumerate(self.CORPUS):
                    (vault / f"note_{idx}.md").write_text(f"# Note {idx}\n{text}\n", encoding="utf-8")
                secret_errors = atlas_drive_sync.scan_all_secrets(vault)
                flagged_paths = set()
                for err in secret_errors:
                    if "Secret pattern detected in " in err:
                        flagged_paths.add(err.split("Secret pattern detected in ", 1)[1].strip())
                for idx in range(len(self.CORPUS)):
                    fpath = str(vault / f"note_{idx}.md")
                    self.assertTrue(
                        any(fpath in fp or Path(fp).name == Path(fpath).name for fp in flagged_paths),
                        f"Gate missed corpus item {idx}: {secret_errors}",
                    )

                err_log = vault / "errors.jsonl"
                for idx, (text, secret) in enumerate(self.CORPUS):
                    with self.subTest(item=idx):
                        scrubbed = ldr_ingest._scrub_secrets_and_ips(text)
                        self.assertNotIn(secret, scrubbed, f"Scrubber failed on item {idx}")
                        rid = f"parity{idx:02d}aa"
                        ldr_ingest._append_error_log(
                            vault,
                            err_log,
                            {"research_id": rid, "message": text, "detail": {"body": text}},
                        )
                        jsonl_raw = err_log.read_text(encoding="utf-8")
                        self.assertNotIn(secret, jsonl_raw, f"Error JSONL leaked item {idx}")
                        per_job = vault / "90-raw-archive" / "ldr" / "errors" / f"{rid[:8]}.json"
                        self.assertTrue(per_job.is_file(), f"Per-job error file missing: {per_job}")
                        per_job_raw = per_job.read_text(encoding="utf-8")
                        self.assertNotIn(secret, per_job_raw, f"Per-job error JSON leaked item {idx}")


if __name__ == "__main__":
    unittest.main()
