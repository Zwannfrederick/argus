# Security Policy

## Supported Versions

Security fixes are applied to the active development line targeting `v3.0.0` and the latest tagged release on `main`.

## Reporting a Vulnerability

**Do not open a public GitHub issue or pull request for security vulnerabilities.**

- **Preferred channel (once enabled):** GitHub Private Vulnerability Reporting under the repository **Security -> Advisories** tab *(note: pending activation by repository admin during repository setup)*.
- **Direct private contact:** Email `memineminm120@gmail.com` with subject `[SECURITY] zwaan-inference: <short summary>`.

Include:
- Affected component (e.g., GGUF parser, C99 ABI, `zwaand` HTTP gateway, CI workflow)
- Commit SHA or release tag
- Minimal reproduction steps or malformed input fixture
- Impact assessment

## Security Boundaries & Scope

Areas considered security-relevant:
- Memory safety, integer overflows, or out-of-bounds reads when parsing untrusted GGUF files (`engine/src/argus_gguf_loader.cpp`, `rust/crates/argus-core/src/gguf_reader.rs`)
- Remote bind authentication bypass, SSRF, or path traversal in `zwaand`
- Command injection or privilege escalation in scripts and GitHub Actions workflows

## Disclosure Expectations

- Initial acknowledgement target: within 72 hours (best-effort, single maintainer).
- Coordinated disclosure after a fix is verified and published.
