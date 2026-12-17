# Support

## Before Opening a Thread

1. Check the [Quickstart Guide](docs/getting-started/quickstart.md) and [Troubleshooting](docs/getting-started/troubleshooting.md).
2. Review the [Hardware Compatibility Matrix](docs/hardware/compatibility.md) and [Migration from ARGUS](docs/development/migration-from-argus.md).
3. Search existing [Issues](https://github.com/zwaan-labs/zwaan-inference/issues) and [Discussions](https://github.com/zwaan-labs/zwaan-inference/discussions).

## Where to Ask

| Need | Channel |
| --- | --- |
| Usage questions, build help, configuration tuning | [Discussions — Q&A](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/q-a) |
| Community hardware results & device benchmarks | [Discussions — Hardware Reports](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/hardware-reports) |
| Exploratory benchmarks, profiling & optimization studies | [Discussions — Performance Research](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/performance-research) |
| Early architectural / C99 ABI design proposals | [Discussions — Architecture RFCs](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/architecture-rfcs) |
| Active multi-PR planning & hardware testing requests | [Discussions — Contributor Coordination](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/contributor-coordination) |
| Prototypes & experimental inference ideas | [Discussions — Experimental Features](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/experimental-features) |
| Reproducible bug, crash, or correctness issue | [Issue Forms — Bug Report](https://github.com/zwaan-labs/zwaan-inference/issues/new/choose) |
| Performance regression with measurements | [Issue Forms — Performance Regression](https://github.com/zwaan-labs/zwaan-inference/issues/new/choose) |
| Tracked hardware compatibility defect | [Issue Forms — Hardware Compatibility Issue](https://github.com/zwaan-labs/zwaan-inference/issues/new/choose) |
| Security vulnerability | Follow [SECURITY.md](SECURITY.md) — **never open a public issue** |

## Helpful Diagnostic Output

When requesting help, attach anonymized output from:

```bash
zwaan doctor --json
```

Strip personal paths, tokens, or proprietary prompts before posting.
