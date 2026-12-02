import assert from "node:assert/strict";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { renderMarkdown, escapeHtml } = require("../rust/crates/argusd/assets/markdown.js");

// 1. Raw HTML / script / event handler injection must be escaped
const xssCases = [
  '<script>alert(1)</script>',
  '<img src=x onerror="alert(1)">',
  '<svg/onload=alert(1)>',
  '"><iframe src="javascript:alert(1)"></iframe>',
  'Hello **<img src=x onerror=alert(1)>** world',
  '| <script>x()</script> | col2 |\n| --- | --- |\n| <svg onload=1> | ok |',
  '> <img src=x onerror=alert(1)>',
  '```html\n<script>alert(1)</script>\n```',
];

for (const payload of xssCases) {
  const out = renderMarkdown(payload);
  assert.doesNotMatch(out, /<script\b/i, `Unescaped <script> in: ${out}`);
  assert.doesNotMatch(out, /<img\b/i, `Unescaped <img> in: ${out}`);
  assert.doesNotMatch(out, /<svg\b/i, `Unescaped <svg> in: ${out}`);
  assert.doesNotMatch(out, /<iframe\b/i, `Unescaped <iframe> in: ${out}`);
  assert.doesNotMatch(out, /<[^>]*\bon\w+\s*=/i, `Unescaped event handler attribute in: ${out}`);
}

// 2. Dangerous link schemes must NEVER render as <a href=...>
const badLinks = [
  '[click](javascript:alert(1))',
  '[click](JAVASCRIPT:alert(1))',
  '[click](data:text/html,<script>alert(1)</script>)',
  '[click](vbscript:msgbox(1))',
  '[click](//evil.example/x)',
  '[click](https://ok.com"onclick="alert(1))',
];

for (const link of badLinks) {
  const out = renderMarkdown(link);
  assert.doesNotMatch(out, /<a\s/i, `Dangerous link became anchor: ${out}`);
  assert.doesNotMatch(out, /href\s*=\s*"javascript:/i, `javascript href leaked: ${out}`);
}

// 3. Valid Markdown features render properly
const valid = renderMarkdown(
  "# Başlık\n\nMerhaba **ARGUS** ve *Hızlı* `K=2` [doküman](https://example.com/docs?a=1&b=2).\n\n- madde 1\n- madde 2\n\n| K | tok/s |\n| --- | --- |\n| 2 | 48.1 |\n\n```rust\nfn main() {}\n```"
);
assert.match(valid, /<h1>Başlık<\/h1>/);
assert.match(valid, /<strong>ARGUS<\/strong>/);
assert.match(valid, /<em>Hızlı<\/em>/);
assert.match(valid, /<code>K=2<\/code>/);
assert.match(valid, /<a href="https:\/\/example\.com\/docs\?a=1&amp;b=2" target="_blank" rel="noopener noreferrer">doküman<\/a>/);
assert.match(valid, /<ul><li>madde 1<\/li><li>madde 2<\/li><\/ul>/);
assert.match(valid, /<table><thead><tr><th>K<\/th><th>tok\/s<\/th><\/tr><\/thead>/);
assert.match(valid, /class="code-copy-btn"/);
assert.match(valid, /<span class="code-lang">rust<\/span>/);
assert.equal(escapeHtml(`<&>"'`), "&lt;&amp;&gt;&quot;&#39;");

console.log("PASS: webui markdown & XSS test suite (all assertions passed)");
