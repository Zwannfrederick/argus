# Governance

Zwaan Inference is an open-source project hosted under the [Zwaan Labs](https://github.com/zwaan-labs) GitHub organization.

## Current Structure

The project is currently maintained by its founder and primary maintainer:

- **Lead Maintainer:** Muhammed Emin Çelik (`@Zwannfrederick`)

We intentionally avoid inventing formal steering committees before the contributor base requires them. Governance scales with actual active maintainers.

## Decision-Making Process

- **Routine fixes, tests, and documentation:** Reviewed directly via Pull Request against CI checks (`ci-gate`).
- **Architectural, C99 ABI, or dependency changes:** Proposed through an Architecture RFC issue using [`docs/rfc/0000-template.md`](docs/rfc/0000-template.md) before implementation.
- **Performance and correctness standards:** Claims require reproducible evidence and differential verification (see [Benchmark Methodology](docs/benchmarks/methodology.md)).
- **Equal review standards & maintainer review rights:** Human-written, AI-assisted, and AI-generated PRs are evaluated under identical technical and verification criteria without automated AI detectors; maintainers may request changes or close unverified, unexplained, or non-compliant PRs per [AI_POLICY.md](AI_POLICY.md).

## Growing the Maintainer Team

Contributors who demonstrate sustained, high-quality technical contributions, constructive code reviews, and alignment with the project's correctness-first standards may be invited to **Triage** or **Maintainer** roles by the Lead Maintainer. Responsibilities and permissions will be documented in this file as roles are added.
