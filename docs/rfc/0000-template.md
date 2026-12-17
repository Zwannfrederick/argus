# RFC-0000: <Short Descriptive Title>

- **Status:** Draft | Proposed | Accepted | Rejected | Superseded
- **Author(s):** `@github-handle`
- **Date:** YYYY-MM-DD
- **Tracking Issue:** `#<issue-number>`

## 1. Summary

One short paragraph describing the problem and proposed solution.

## 2. Motivation & Non-Goals

- Why does this change need to exist? (Evaluate YAGNI / minimal complexity first.)
- What is explicitly **out of scope**?

## 3. Proposed Design

Concrete data structures, API/ABI changes, ownership/lifetime rules, and memory/resource impact.

## 4. Alternatives Considered

Why simpler approaches were insufficient and what trade-offs exist.

## 5. Correctness, Resource Safety & Verification Plan

- Numerical parity / differential tests
- Memory safety, cancellation, and OOM/admission behavior
- Hardware & benchmark matrix (cold vs. warm, matched vs. best-supported)

## 6. Backward Compatibility & Migration Impact

Does this alter public C99 ABI (`include/zwaan_engine.h`), CLI flags, environment variables, or config schemas?

## 7. Open Questions

List unresolved questions that must be decided before implementation.
