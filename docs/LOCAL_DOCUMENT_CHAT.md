# Local document chat prototype

Use the existing **+** attachment control in the embedded ARGUS WebUI, select one PDF,
XLSX or DOCX, then enter a question. This is a bounded text preview, not whole-document
retrieval. The UI warns when the attachment and document turns are memory-only. Remove
the attachment with ×; subsequent turns in the same chat remain private because prior
answers can quote it. An ordinary new chat can use Web as before.

- Requires a loopback-only ARGUS daemon with its managed loopback llama-server on the
  configured backend port. The document request uses a client with no proxy and no
  redirects. Web search is disabled and llama-server receives `cache_prompt: false`.
  This prevents prompt-cache reuse, not a guarantee of immediate GPU-memory erasure.
- 1 MiB original, one attachment in the UI; 256 ZIP parts, ≤2 MiB per part and
  ≤8 MiB declared expansion, with actual part reads bounded too. Extracted context is
  ≤12 KiB plus a fixed PDF preview note and framing. A preview stops at its text limit.
- PDF additionally requires a local Poppler `pdftotext` executable. It uses pipes,
  no temp document, at most 24 pages, 128 KiB stdout, a four-second wall limit and
  Linux process CPU/address-space limits. Text-only PDFs: no OCR.
- DOCX reads main-document text, identifies conventional title/heading styles and
  reports real paragraph numbers; page numbers cannot be derived from document XML.
- XLSX reads worksheet cells, records real names and cell ranges, and uses stored
  values only. It does not execute formulas, macros, or external relationships.
- Labels identify prompt excerpts, not independently verified answer citations. The
  model may still make mistakes, and answers can omit or invent labels.
- Office attachments are held in browser memory and request-scoped daemon memory only.
  Document turns are not serialized to localStorage or included in chat export.
  Engine/debug-log configurations still matter if a user deliberately enables logging.
- Not supported: giant/encrypted/image-only PDFs, legacy Office or macro formats,
  arbitrary archive paths, OCR, indexing, external tool calls or remote backends.

## Verification

```bash
cd rust
cargo test -p argusd --lib --test daemon_integration -- --test-threads=1
cd ..
node --check rust/crates/argusd/assets/app.js
node --test tests/webui_document.spec.cjs  # requires Playwright and Chromium
```
