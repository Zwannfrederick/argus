(function (root) {
  "use strict";

  function escapeHtml(value) {
    return String(value == null ? "" : value).replace(/[&<>"']/g, function (ch) {
      switch (ch) {
        case "&": return "&amp;";
        case "<": return "&lt;";
        case ">": return "&gt;";
        case "\"": return "&quot;";
        case "'": return "&#39;";
        default: return ch;
      }
    });
  }

  function sanitizeHref(rawEscapedUrl) {
    var url = String(rawEscapedUrl || "")
      .replace(/&quot;/g, "\"")
      .replace(/&#39;/g, "'")
      .replace(/&lt;/g, "<")
      .replace(/&gt;/g, ">")
      .replace(/&amp;/g, "&")
      .trim();
    if (!/^https?:\/\/[^\s<>"']+$/i.test(url)) {
      return null;
    }
    return escapeHtml(url);
  }

  function formatInline(rawText) {
    var codeTokens = [];
    var escaped = escapeHtml(rawText);
    escaped = escaped.replace(/`([^`\n]+)`/g, function (_, code) {
      var idx = codeTokens.length;
      codeTokens.push("<code>" + code + "</code>");
      return "\u0000CODE" + idx + "\u0000";
    });

    escaped = escaped.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, function (_, label, rawUrl) {
      var safe = sanitizeHref(rawUrl);
      if (!safe) {
        return label + " (" + rawUrl + ")";
      }
      return '<a href="' + safe + '" target="_blank" rel="noopener noreferrer">' + label + "</a>";
    });

    escaped = escaped.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    escaped = escaped.replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, "$1<em>$2</em>");

    return escaped.replace(/\u0000CODE(\d+)\u0000/g, function (_, idx) {
      return codeTokens[Number(idx)] || "";
    });
  }

  function splitTableRow(line) {
    var trimmed = line.trim();
    if (trimmed.startsWith("|")) trimmed = trimmed.slice(1);
    if (trimmed.endsWith("|")) trimmed = trimmed.slice(0, -1);
    return trimmed.split("|").map(function (cell) { return cell.trim(); });
  }

  function isTableSeparator(line) {
    return /^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$/.test(line);
  }

  function renderBlocks(plainText) {
    var lines = String(plainText || "").replace(/\r\n/g, "\n").split("\n");
    var out = [];
    var i = 0;

    while (i < lines.length) {
      var line = lines[i];
      if (!line.trim()) {
        i += 1;
        continue;
      }

      var heading = line.match(/^(#{1,4})\s+(.+)$/);
      if (heading) {
        var lvl = heading[1].length;
        out.push("<h" + lvl + ">" + formatInline(heading[2].trim()) + "</h" + lvl + ">");
        i += 1;
        continue;
      }

      if (/^\s*([-*_])\1{2,}\s*$/.test(line)) {
        out.push("<hr>");
        i += 1;
        continue;
      }

      if (line.indexOf("|") !== -1 && i + 1 < lines.length && isTableSeparator(lines[i + 1])) {
        var headers = splitTableRow(line);
        i += 2;
        var rows = [];
        while (i < lines.length && lines[i].trim() && lines[i].indexOf("|") !== -1) {
          rows.push(splitTableRow(lines[i]));
          i += 1;
        }
        var tbl = '<div class="table-wrap"><table><thead><tr>' +
          headers.map(function (h) { return "<th>" + formatInline(h) + "</th>"; }).join("") +
          "</tr></thead><tbody>" +
          rows.map(function (r) {
            return "<tr>" + headers.map(function (_, col) {
              return "<td>" + formatInline(r[col] || "") + "</td>";
            }).join("") + "</tr>";
          }).join("") +
          "</tbody></table></div>";
        out.push(tbl);
        continue;
      }

      if (/^\s*>\s?/.test(line)) {
        var qLines = [];
        while (i < lines.length && /^\s*>\s?/.test(lines[i])) {
          qLines.push(lines[i].replace(/^\s*>\s?/, ""));
          i += 1;
        }
        out.push("<blockquote>" + qLines.map(formatInline).join("<br>") + "</blockquote>");
        continue;
      }

      if (/^\s*[-*+]\s+/.test(line)) {
        var ulItems = [];
        while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i])) {
          ulItems.push("<li>" + formatInline(lines[i].replace(/^\s*[-*+]\s+/, "")) + "</li>");
          i += 1;
        }
        out.push("<ul>" + ulItems.join("") + "</ul>");
        continue;
      }

      if (/^\s*\d+\.\s+/.test(line)) {
        var olItems = [];
        while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
          olItems.push("<li>" + formatInline(lines[i].replace(/^\s*\d+\.\s+/, "")) + "</li>");
          i += 1;
        }
        out.push("<ol>" + olItems.join("") + "</ol>");
        continue;
      }

      var para = [];
      while (
        i < lines.length &&
        lines[i].trim() &&
        !/^(#{1,4})\s+/.test(lines[i]) &&
        !/^\s*([-*_])\1{2,}\s*$/.test(lines[i]) &&
        !/^\s*>\s?/.test(lines[i]) &&
        !/^\s*[-*+]\s+/.test(lines[i]) &&
        !/^\s*\d+\.\s+/.test(lines[i]) &&
        !(lines[i].indexOf("|") !== -1 && i + 1 < lines.length && isTableSeparator(lines[i + 1]))
      ) {
        para.push(formatInline(lines[i]));
        i += 1;
      }
      if (para.length) {
        out.push("<p>" + para.join("<br>") + "</p>");
      }
    }
    return out.join("");
  }

  function renderMarkdown(input) {
    var src = String(input == null ? "" : input).replace(/\r\n/g, "\n");
    var fenceRe = /```([a-zA-Z0-9_+-]*)\n?([\s\S]*?)(?:```|$)/g;
    var html = "";
    var lastIdx = 0;
    var m;

    while ((m = fenceRe.exec(src)) !== null) {
      if (m.index > lastIdx) {
        html += renderBlocks(src.slice(lastIdx, m.index));
      }
      var lang = (m[1] || "").replace(/[^a-zA-Z0-9_+-]/g, "");
      var codeText = m[2] || "";
      html +=
        '<div class="code-block">' +
        '<div class="code-head">' +
        '<span class="code-lang">' + (lang ? escapeHtml(lang) : "kod") + "</span>" +
        '<button type="button" class="code-copy-btn" aria-label="Kodu kopyala">Kopyala</button>' +
        "</div>" +
        "<pre><code>" + escapeHtml(codeText) + "</code></pre>" +
        "</div>";
      lastIdx = fenceRe.lastIndex;
    }

    if (lastIdx < src.length) {
      html += renderBlocks(src.slice(lastIdx));
    }
    return html;
  }

  var api = {
    escapeHtml: escapeHtml,
    renderMarkdown: renderMarkdown,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.ArgusMarkdown = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : window);
