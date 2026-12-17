# AI-Assisted Development and Contributor Responsibility Policy

Zwaan Inference explicitly welcomes **AI-assisted development** and **AI-generated code**. Using AI tools is neither prohibited nor grounds for rejecting a pull request.

The goal of this policy is sustainable code quality, technical accountability, verifiable engineering claims, and manageable maintainer review load.

## 1. Equal Review Standard

- The same engineering, correctness, readability, and maintainability standards apply equally to human-written, AI-assisted, and AI-generated contributions.
- Neither the proportion of AI assistance, the model or tool used, nor the code-generation method is a quality evaluation criterion.
- **No artificial line-count or AI-usage limits:** A 10,000-line AI-assisted implementation is acceptable when it is necessary, well-structured, understood, verified, and maintainable. Line count alone is never grounds for rejection, blocking, or automatic deprioritization.
- **No automated AI-detection gates:** Maintainers will not use AI detectors or automated heuristics as rejection criteria, and no CI automation will penalize disclosed AI use. Decisions are based strictly on code quality and technical evidence.

## 2. Human Accountability

Every contributor remains fully responsible for every line they submit, regardless of how it was drafted.

By opening a pull request, you confirm that you:

- Know which files and functions were modified and why.
- Understand and can explain the algorithm, data flow, dependencies, and side effects.
- Can explain alternative approaches considered, engineering trade-offs, and relevant time/memory complexity.
- Verified the change locally — AI output is **never** accepted as proof of technical correctness.
- Can answer technical review questions directly in your own words (do not forward unexamined AI responses in place of review accountability) and can debug or fix your submission when issues are found.
- Verified license compatibility and third-party attribution for all submitted code.
- Did not send secrets, private credentials, or unauthorized proprietary data to external AI services.

Code submitted without understanding is not accepted.

## 3. AI Assistance Disclosure

Pull requests include a short, transparency-only disclosure checklist in [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md) with multi-select options:

- No AI assistance
- AI-assisted research or review
- AI-assisted implementation
- Substantially AI-generated implementation

Contributors are **not** required to disclose model names, prompts, private chat transcripts, paid tool subscriptions, or percentage estimates of AI usage.

## 4. Code Simplicity and Comments

- **Minimum necessary diff:** Match existing architecture and code style; avoid unrelated refactors, formatting churn, speculative abstractions, pass-through wrappers, unused frameworks/dependencies, or code added "just in case."
- **Avoid redundant duplication:** Reuse existing helpers and split functions along meaningful responsibility boundaries. No rigid function-length or LOC cap applies; justified exceptions are permitted for performance-critical CUDA and hot-path code.
- **Technical comments only (in English):**
  - Explain *why*, invariants, edge cases, memory ownership, synchronization rules, and hardware constraints.
  - Do not restate obvious code, leave AI conversation fragments/prompt artifacts, or add decorative dividers, emojis, artificial section banners, marketing copy, or unverified claims.
  - Preserve public API documentation, Rust `SAFETY` blocks, CUDA stream/event synchronization notes, and memory ownership comments. Never delete technically necessary comments merely to shorten a diff.

## 5. Inference Engine Engineering Responsibility

Changes touching model loading, memory planning, execution, kernels, or bindings must respect these invariants:

- **Dynamic hardware discovery:** Never hardcode GPU indices, fixed enumeration order, GPU marketing names, or model-name dispatch rules. Use dynamic PCI/capability discovery.
- **Memory & lifecycle safety:** Keep ownership and lifetime boundaries explicit; account for allocation failure, partial initialization rollback, stream synchronization, thread safety, cancellation, and cleanup.
- **API & ABI discipline:** Preserve `include/zwaan_engine.h` backend independence (`0` `llama_*`/`ggml_*` types) and check compatibility before changing public interfaces.
- **Measured claims only:** Verify numerical correctness on every performance optimization. Report model, quantization, context length, KV dtype, backend, hardware, baseline revision, and separate cold vs. warm runs. Never turn experimental results into general performance claims.
- **Honest platform boundaries:** Label untested platforms or hardware explicitly as `NOT TESTED`.
- **Test integrity:** Never weaken, skip, or delete tests solely to make CI pass.

## 6. Large Changesets

Large pull requests are welcome when warranted, though wider scope and regression surface naturally take longer to review (small, focused PRs can usually be reviewed faster).

For large changesets:

- Provide a concise architecture overview in the PR description.
- List affected components and observable behavior changes.
- Explain key algorithmic decisions and trade-offs.
- Attach concrete test and (where relevant) benchmark evidence.
- Split into logical, self-contained commits where practical, and avoid bundling unrelated features into one PR.

## 7. Maintainer Rights

Maintainers may request changes or close a pull request when it exhibits:

- Unexplained implementations or inability to answer technical review questions.
- Unreviewed bulk generated diffs with obvious defects or dead code.
- Fabricated or irreproducible test or benchmark results.
- Unnecessary architectural complexity or unverified APIs/dependencies.
- Repeated low-quality automated pull requests.
- Unresolved licensing or attribution problems.

All review decisions are grounded in technical merit and repository health. See [CONTRIBUTING.md](CONTRIBUTING.md), [AGENTS.md](AGENTS.md), and [GOVERNANCE.md](GOVERNANCE.md).
