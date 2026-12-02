(() => {
"use strict";

function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

const TEX_SYMBOLS = {
  "\\alpha": "α", "\\beta": "β", "\\gamma": "γ", "\\delta": "δ", "\\epsilon": "ε",
  "\\varepsilon": "ε", "\\zeta": "ζ", "\\eta": "η", "\\theta": "θ", "\\iota": "ι",
  "\\kappa": "κ", "\\lambda": "λ", "\\mu": "μ", "\\nu": "ν", "\\xi": "ξ",
  "\\pi": "π", "\\rho": "ρ", "\\sigma": "σ", "\\tau": "τ", "\\upsilon": "υ",
  "\\phi": "φ", "\\varphi": "φ", "\\chi": "χ", "\\psi": "ψ", "\\omega": "ω",
  "\\Gamma": "Γ", "\\Delta": "Δ", "\\Theta": "Θ", "\\Lambda": "Λ", "\\Xi": "Ξ",
  "\\Pi": "Π", "\\Sigma": "Σ", "\\Phi": "Φ", "\\Psi": "Ψ", "\\Omega": "Ω",
  "\\infty": "∞", "\\partial": "∂", "\\nabla": "∇", "\\pm": "±", "\\mp": "∓",
  "\\times": "×", "\\cdot": "·", "\\div": "÷", "\\neq": "≠", "\\ne": "≠",
  "\\leq": "≤", "\\le": "≤", "\\geq": "≥", "\\ge": "≥", "\\approx": "≈",
  "\\equiv": "≡", "\\sim": "∼", "\\propto": "∝", "\\rightarrow": "→", "\\to": "→",
  "\\leftarrow": "←", "\\Rightarrow": "⇒", "\\Leftarrow": "⇐", "\\Leftrightarrow": "⇔",
  "\\iff": "⇔", "\\in": "∈", "\\notin": "∉", "\\subset": "⊂", "\\subseteq": "⊆",
  "\\cup": "∪", "\\cap": "∩", "\\forall": "∀", "\\exists": "∃", "\\sum": "∑",
  "\\prod": "∏", "\\int": "∫", "\\oint": "∮", "\\sqrt": "√", "\\degree": "°",
  "\\circ": "∘", "\\ell": "ℓ", "\\hbar": "ℏ", "\\ldots": "…", "\\cdots": "⋯",
};

function renderMathText(rawTex) {
  let s = String(rawTex || "").trim();
  s = s.replace(/\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}/g, "($1)/($2)");
  s = s.replace(/\\sqrt\s*\{([^{}]+)\}/g, "√($1)");
  s = s.replace(/\\text\s*\{([^{}]+)\}/g, "$1");
  s = s.replace(/\\mathrm\s*\{([^{}]+)\}/g, "$1");
  s = s.replace(/\\mathbf\s*\{([^{}]+)\}/g, "$1");
  s = s.replace(/\\left|\\right/g, "");
  s = s.replace(/\\[a-zA-Z]+/g, (m) => TEX_SYMBOLS[m] || m);
  let h = escapeHtml(s);
  h = h.replace(/\^\{([^{}]+)\}/g, "<sup>$1</sup>");
  h = h.replace(/_\{([^{}]+)\}/g, "<sub>$1</sub>");
  h = h.replace(/\^([a-zA-Z0-9+-])/g, "<sup>$1</sup>");
  h = h.replace(/_([a-zA-Z0-9+-])/g, "<sub>$1</sub>");
  return h;
}

function renderMarkdown(md) {
  if (!md) return "";
  const blocks = [];
  let text = String(md).replace(/\r\n/g, "\n");

  // Auto-close an unclosed streaming code fence cleanly so partial code renders smoothly
  const fenceMatches = text.match(/(^|\n)```/g);
  if (fenceMatches && fenceMatches.length % 2 === 1) {
    text += "\n```";
  }

  text = text.replace(/```([a-zA-Z0-9_+-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
    const idx = blocks.length;
    const safeLang = escapeHtml(lang || "text");
    const trimmed = code.replace(/\n$/, "");
    blocks.push(
      `<div class="code-wrap"><div class="code-bar"><span class="code-lang">${safeLang}</span>` +
      `<button type="button" class="code-copy-btn" data-copy="${encodeURIComponent(trimmed)}">Kopyala</button></div>` +
      `<pre><code>${escapeHtml(trimmed)}</code></pre></div>`
    );
    return `\u0000BLOCK_${idx}\u0000`;
  });

  // Display math blocks: $$...$$ and \[...\]
  text = text.replace(/\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]/g, (_, m1, m2) => {
    const idx = blocks.length;
    blocks.push(`<div class="math-block" role="math">${renderMathText(m1 !== undefined ? m1 : m2)}</div>`);
    return `\n\u0000BLOCK_${idx}\u0000\n`;
  });

  const formatInline = (s) => {
    const tokens = [];
    const stash = (html) => {
      const id = tokens.length;
      tokens.push(html);
      return `\u0000INL_${id}\u0000`;
    };

    // Protect inline code spans first so **, *, $ inside code are never mangled
    let work = String(s || "").replace(/`([^`\n]+)`/g, (_, code) => stash(`<code>${escapeHtml(code)}</code>`));

    // Protect inline math \(...\) and careful $...$ (avoids $100 currency false positives)
    work = work.replace(/\\\((.+?)\\\)/g, (_, m) => stash(`<span class="math-inline">${renderMathText(m)}</span>`));
    work = work.replace(/(^|[^\\$])\$([^\s$][^$\n]*?[^\s$]|[^\s$0-9])\$(?![0-9])/g, (full, pre, m) => {
      if (/^\d[\d.,\s]*$/.test(m.trim())) return full;
      return `${pre}${stash(`<span class="math-inline">${renderMathText(m)}</span>`)}`;
    });

    let h = escapeHtml(work);
    h = h.replace(/~~([^~\n]+)~~/g, "<del>$1</del>");
    h = h.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    h = h.replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, "$1<em>$2</em>");
    h = h.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
    return h.replace(/\u0000INL_(\d+)\u0000/g, (_, idx) => tokens[Number(idx)] || "");
  };

  const lines = text.split("\n");
  const out = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();
    if (trimmed.includes("\u0000BLOCK_")) { out.push(trimmed); i++; continue; }
    if (!trimmed) { i++; continue; }

    const hMatch = trimmed.match(/^(#{1,4})\s+(.*)$/);
    if (hMatch) {
      const lvl = hMatch[1].length;
      out.push(`<h${lvl}>${formatInline(hMatch[2])}</h${lvl}>`);
      i++;
      continue;
    }
    if (trimmed.startsWith("|") && i + 1 < lines.length && /^\|\s*[-:]+/.test(lines[i + 1].trim())) {
      const parseRow = (r) => r.trim().replace(/^\||\|$/g, "").split("|").map((c) => formatInline(c.trim()));
      const headers = parseRow(trimmed);
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].trim().startsWith("|")) { rows.push(parseRow(lines[i])); i++; }
      out.push(
        `<div class="table-scroll"><table><thead><tr>` +
        headers.map((h) => `<th>${h}</th>`).join("") +
        `</tr></thead><tbody>` +
        rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("") +
        `</tbody></table></div>`
      );
      continue;
    }
    if (/^>\s?/.test(trimmed)) {
      const qLines = [];
      while (i < lines.length && /^>\s?/.test(lines[i].trim())) {
        qLines.push(formatInline(lines[i].trim().replace(/^>\s?/, "")));
        i++;
      }
      out.push(`<blockquote>${qLines.join("<br/>")}</blockquote>`);
      continue;
    }
    if (/^\s*[-*]\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
        items.push(`<li>${formatInline(lines[i].replace(/^\s*[-*]\s+/, ""))}</li>`);
        i++;
      }
      out.push(`<ul>${items.join("")}</ul>`);
      continue;
    }
    if (/^\s*\d+\.\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(`<li>${formatInline(lines[i].replace(/^\s*\d+\.\s+/, ""))}</li>`);
        i++;
      }
      out.push(`<ol>${items.join("")}</ol>`);
      continue;
    }
    if (/^---+$/.test(trimmed)) { out.push("<hr/>"); i++; continue; }

    // Paragraph fallback: ALWAYS consume at least 1 line to prevent infinite loops on lone `|` etc.
    const pLines = [];
    while (i < lines.length) {
      const cur = lines[i];
      const ct = cur.trim();
      if (!ct || ct.includes("\u0000BLOCK_")) break;
      const startsNewBlock =
        /^(#{1,4}\s|>\s?|[-*]\s+|\d+\.\s+|---+$)/.test(ct) ||
        (ct.startsWith("|") && i + 1 < lines.length && /^\|\s*[-:]+/.test(lines[i + 1].trim()));
      if (pLines.length > 0 && startsNewBlock) break;
      pLines.push(formatInline(cur));
      i++;
    }
    out.push(`<p>${pLines.join("<br/>")}</p>`);
  }

  return out.join("\n").replace(/\u0000BLOCK_(\d+)\u0000/g, (_, idx) => blocks[Number(idx)] || "");
}

function renderDiffHtml(diffText) {
  if (!diffText) return "";
  return String(diffText)
    .split("\n")
    .map((ln) => {
      const safe = escapeHtml(ln);
      if (ln.startsWith("+") && !ln.startsWith("+++")) return `<span class="diff-add">${safe}</span>`;
      if (ln.startsWith("-") && !ln.startsWith("---")) return `<span class="diff-del">${safe}</span>`;
      return safe;
    })
    .join("\n");
}

window.ArgusMarkdown = { escapeHtml, renderMarkdown, renderDiffHtml };
})();
