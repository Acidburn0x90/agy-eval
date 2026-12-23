# Security Policy

## Supported Versions

Security fixes are applied to the `main` branch of `Acidburn0x90/agy-eval`.

| Version | Supported |
| --- | --- |
| `main` (`0.1.x`) | Yes |
| Older commits | No |

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, report vulnerabilities privately through GitHub Security Advisories for this repository:

- Navigate to the repository **Security** tab and select **Report a vulnerability** (`https://github.com/Acidburn0x90/agy-eval/security/advisories/new`).

Please include:

- A clear description of the vulnerability and affected files or CLI paths.
- Minimal reproduction steps or a failing regression test.
- Any relevant threat model assumptions (e.g., local router Bearer auth handling, blind-judge fail-closed invariants, subprocess execution boundaries, or PII/secret leakage).

## Security Design Invariants

- **Fail-Closed Judging:** Malformed, non-finite (`NaN`/`Inf`), timeout, or HTTP `5xx` judge responses always fail closed (`passed=False`, `p_pass=0.0`) and are verified by automated mutation self-tests.
- **Optional Bearer Auth:** Local model endpoints load Bearer credentials strictly from environment variables (`AGY_LOCAL_LLM_KEY`, `AGY_LOCAL_LLM_KEY_FILE`) or `Path.home() / ".config/keys/router_api_key"` with no hardcoded credentials or user paths.
- **No Shell Interpolation:** Subprocess invocations use argument lists (`shell=False`) and zero bytecode pollution (`PYTHONDONTWRITEBYTECODE=1`).
- **Supply Chain:** GitHub Actions workflows pin actions to full 40-character commit SHAs and validate static tooling checksums.
