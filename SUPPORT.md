# Support

## Before Opening a Thread

1. Check the [Quickstart Guide](docs/getting-started/quickstart.md) and [Troubleshooting](docs/getting-started/troubleshooting.md).
2. Review the [Hardware Compatibility Matrix](docs/hardware/compatibility.md) and [Migration from ARGUS](docs/development/migration-from-argus.md).
3. Search existing [Issues](https://github.com/zwaan-labs/zwaan-inference/issues) and [Discussions](https://github.com/zwaan-labs/zwaan-inference/discussions).

## Where to Ask

| Need | Channel |
| --- | --- |
| Usage questions, build help, configuration tuning | [GitHub Discussions — Q&A](https://github.com/zwaan-labs/zwaan-inference/discussions/categories/q-a) |
| General ideas, feature exploration, hardware sharing | [GitHub Discussions — General / Ideas / Show and tell](https://github.com/zwaan-labs/zwaan-inference/discussions) |
| Reproducible bug, crash, or correctness issue | [Issue Forms — Bug Report](https://github.com/zwaan-labs/zwaan-inference/issues/new/choose) |
| Performance regression with measurements | [Issue Forms — Performance Regression](https://github.com/zwaan-labs/zwaan-inference/issues/new/choose) |
| New hardware verification result | [Issue Forms — Hardware Compatibility Report](https://github.com/zwaan-labs/zwaan-inference/issues/new/choose) |
| Security vulnerability | Follow [SECURITY.md](SECURITY.md) — **never open a public issue** |

## Helpful Diagnostic Output

When requesting help, attach anonymized output from:

```bash
zwaan doctor --json
```

Strip personal paths, tokens, or proprietary prompts before posting.
