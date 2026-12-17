# GitHub Administration Automation (`tools/github/`)

Idempotent, stdlib-only Python scripts wrapping `gh api` for managing the **Zwaan Labs** organization and **Zwaan Inference** repository.

## Safety Contracts

- **Dry-run by default:** Every mutating script runs read-only GETs and prints planned diffs unless `--apply` is passed explicitly.
- **No token leakage:** Scripts invoke `gh api` directly and never read, print, or store OAuth tokens.
- **Rollback snapshots:** Pass `--snapshot-out <path.json>` to capture pre-change API state before applying mutations.
- **Non-destructive labels:** `sync_labels.py` preserves existing labels unless `--prune` is explicitly provided.
- **Safe ruleset rollout:** `configure_rulesets.py` refuses to enforce `ci-gate` until workflow `ci` has actually succeeded on `main`.

## Recommended Execution Order (After Explicit Approval)

```bash
# 1. Read-only audit & snapshot
python3 tools/github/audit.py --snapshot-out scratch/gh-snapshot-before.json

# 2. Rename zwaan-labs/argus -> zwaan-labs/zwaan-inference (preserves history/stars/tags)
python3 tools/github/migrate_repository.py --apply

# 3. Organization profile & zwaan-labs/.github creation (note: org PATCH needs admin:org or Web UI)
python3 tools/github/configure_organization.py --apply

# 4. Repository metadata, topics, merge policy, private vulnerability reporting, Dependabot fixes
python3 tools/github/apply_settings.py --repo zwaan-labs/zwaan-inference --apply

# 5. Synchronize curated 37-label taxonomy (preserves existing defaults)
python3 tools/github/sync_labels.py --repo zwaan-labs/zwaan-inference --apply

# 6. After merging oss/zwaan-foundation into main and observing green ci-gate:
python3 tools/github/configure_rulesets.py --repo zwaan-labs/zwaan-inference --apply
```

## Remaining Manual GitHub Web UI Steps

1. Upload `assets/branding/social-preview.png` (1280×640) under **Repository Settings -> General -> Social preview**.
2. Upload `assets/branding/icon-512.png` as the **Zwaan Labs** organization avatar under **Organization Settings -> Profile**.
3. If not granting `admin:org` to `gh`, fix organization display name (`Zwann Labs` -> `Zwaan Labs`) and set description in **Organization Settings -> Profile**.
4. Optionally add custom Discussion categories (`Hardware Reports`, `Performance Research`, `Architecture RFCs`, `Contributor Coordination`) under **Discussions -> Categories**, then link them in `README.md` / `SUPPORT.md`.
5. Configure **PyPI Trusted Publishing** (OIDC) with distinct GitHub Environments before publishing `v0.1.0-alpha.1` (`0.1.0a1`):
   - `zwaan-inference` -> workflow `publish-pypi.yml`, environment `pypi`
   - `zwaan-inference-cuda` -> workflow `publish-pypi.yml`, environment `pypi-cuda`
