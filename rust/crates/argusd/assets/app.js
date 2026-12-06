(() => {
  "use strict";

  const STORE_KEY = "argus_bare_chats_v2";
  const MD = window.ArgusMarkdown || {
    escapeHtml: (s) => String(s ?? "").replace(/[&<>"']/g, (m) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" }[m])),
    renderMarkdown: (s) => String(s ?? ""),
  };

  const el = {
    sidebar: document.getElementById("sidebar"),
    sidebarBackdrop: document.getElementById("sidebar-backdrop"),
    toggleSidebar: document.getElementById("toggle-sidebar"),
    newChat: document.getElementById("new-chat-btn"),
    exportChat: document.getElementById("export-chat-btn"),
    chatList: document.getElementById("chat-list"),
    modelSelect: document.getElementById("model-select"),
    routingSelect: document.getElementById("routing-select"),
    thinkSelect: document.getElementById("think-select"),
    loraSelect: document.getElementById("lora-select"),
    metricsBtn: document.getElementById("metrics-btn"),
    statusDot: document.getElementById("status-dot"),
    metricsStrip: document.getElementById("metrics-strip"),
    popover: document.getElementById("telemetry-popover"),
    popoverClose: document.getElementById("popover-close"),
    vramProfileSelect: document.getElementById("vram-profile-select"),
    applyProfileBtn: document.getElementById("apply-profile-btn"),
    telemetryDetails: document.getElementById("telemetry-details"),
    profilerSection: document.getElementById("profiler-section"),
    profilerDetails: document.getElementById("profiler-details"),
    resetProfileBtn: document.getElementById("reset-profile-btn"),
    errorBanner: document.getElementById("error-banner"),
    errorBannerText: document.getElementById("error-banner-text"),
    errorBannerClose: document.getElementById("error-banner-close"),
    messages: document.getElementById("messages"),
    emptyState: document.getElementById("empty-state"),
    emptySub: document.getElementById("empty-sub"),
    composer: document.getElementById("composer"),
    webBtn: document.getElementById("web-btn"),
    prompt: document.getElementById("prompt"),
    sendBtn: document.getElementById("send-btn"),
    imgBtn: document.getElementById("img-btn"),
    imgInput: document.getElementById("img-input"),
    pendingImages: document.getElementById("pending-images"),
    imageStorageNote: document.getElementById("image-storage-note"),
  };

  const PREFS_KEY = "argus_ui_prefs_v1";
  let chats = loadChats();
  let activeId = chats[0]?.id || null;
  let pendingImgs = [];
  let activeDocument = null;
  let visionEnabled = false;
  const DOCUMENT_EXTENSIONS = ".pdf,.xlsx,.docx";
  const MAX_DOCUMENT_BYTES = 1024 * 1024;
  let streaming = false;
  let liveTurn = null;
  let statusInFlight = false;
  let loadedLoras = [];
  let activeModelPath = "";
  let storageWarned = false;
  let webSearchOn = true;

  function loadPrefs() {
    try {
      const p = JSON.parse(localStorage.getItem(PREFS_KEY) || "{}");
      if (p && typeof p === "object") {
        if (typeof p.think === "string" && ["off", "low", "high"].includes(p.think) && el.thinkSelect) {
          el.thinkSelect.value = p.think;
        }
        if (typeof p.web === "boolean") {
          webSearchOn = p.web;
        }
      }
    } catch {}
    syncWebBtn();
  }

  function savePrefs() {
    try {
      localStorage.setItem(PREFS_KEY, JSON.stringify({
        think: el.thinkSelect ? el.thinkSelect.value : "low",
        web: webSearchOn,
      }));
    } catch {}
  }

  function syncWebBtn() {
    if (!el.webBtn) return;
    const chat = chats.find((c) => c.id === activeId);
    const local = chat ? isDocumentChat(chat) : false;
    el.webBtn.disabled = local;
    el.webBtn.classList.toggle("active", webSearchOn && !local);
    el.webBtn.setAttribute("aria-pressed", webSearchOn && !local ? "true" : "false");
    if (local) {
      el.webBtn.title = "Belge sohbeti yereldir; web araçları kapalı.";
      return;
    }
    el.webBtn.title = webSearchOn
      ? "Web araçları AÇIK (model gerekirse web/GitHub arar ve sayfa okur)"
      : "Web araçları KAPALI (yalnızca yerel model)";
  }

  function showError(msg) {
    if (!msg) return;
    el.errorBannerText.textContent = String(msg);
    el.errorBanner.classList.remove("hidden");
  }

  function clearError() {
    el.errorBanner.classList.add("hidden");
    el.errorBannerText.textContent = "";
  }

  function loadChats() {
    try {
      const raw = JSON.parse(localStorage.getItem(STORE_KEY) || "[]");
      if (!Array.isArray(raw)) return [];
      return raw
        .filter((c) => c && typeof c === "object" && typeof c.id === "string" && c.id.length > 0)
        .map((c) => ({
          id: c.id,
          title: typeof c.title === "string" && c.title ? c.title : "Yeni Sohbet",
          messages: Array.isArray(c.messages)
            ? c.messages.filter((m) => m && typeof m === "object" && typeof m.role === "string")
            : [],
        }));
    } catch {
      return [];
    }
  }

  function serializeForStorage(list) {
    return list.map((chat) => ({
      id: chat.id,
      title: chat.title,
      messages: (chat.messages || []).filter((m) => !m.documentLocal).map((m) => {
        const imgCount = Array.isArray(m.images) ? m.images.length : Number(m.omittedImages || 0);
        const copy = { role: m.role, text: m.text || "" };
        if (m.thinking) copy.thinking = m.thinking;
        if (m.meta && Object.keys(m.meta).length) copy.meta = m.meta;
        if (imgCount > 0) copy.omittedImages = imgCount;
        return copy;
      }),
    }));
  }

  function saveChats() {
    const trimmed = serializeForStorage(chats.slice(0, 40));
    for (let limit = trimmed.length; limit >= 1; limit = Math.floor(limit / 2)) {
      try {
        localStorage.setItem(STORE_KEY, JSON.stringify(trimmed.slice(0, limit)));
        return;
      } catch {
        if (limit === 1) break;
      }
    }
    if (!storageWarned) {
      storageWarned = true;
      showError("Tarayıcı depolama kotası dolu veya kapalı; sohbet geçmişi bu oturumda yalnızca bellekte tutuluyor.");
    }
  }

  function createChat() {
    const c = { id: "c_" + Date.now().toString(36), title: "Yeni Sohbet", messages: [] };
    chats.unshift(c);
    activeId = c.id;
    saveChats();
    renderChatList();
    renderMessages();
    renderPendingImages();
    syncWebBtn();
    return c;
  }

  function currentChat() {
    return chats.find((c) => c.id === activeId) || createChat();
  }

  function closeMobileSidebar() {
    if (window.innerWidth <= 760) {
      el.sidebar.classList.add("collapsed");
      el.sidebarBackdrop.classList.add("hidden");
    }
  }

  function renderChatList() {
    el.chatList.innerHTML = "";
    for (const c of chats) {
      const row = document.createElement("div");
      row.className = "chat-item" + (c.id === activeId ? " active" : "");
      row.innerHTML = `<span class="chat-item-title">${MD.escapeHtml(c.title)}</span><button class="chat-del" type="button" title="Sil" aria-label="Sohbeti sil">×</button>`;
      row.addEventListener("click", (e) => {
        if (e.target.classList.contains("chat-del")) {
          if (activeDocument?.chatId === c.id) activeDocument = null;
          chats = chats.filter((x) => x.id !== c.id);
          if (!chats.length) createChat();
          else if (activeId === c.id) activeId = chats[0].id;
          saveChats();
          renderChatList();
          renderMessages();
          renderPendingImages();
          syncWebBtn();
          return;
        }
        activeId = c.id;
        renderChatList();
        renderMessages();
        renderPendingImages();
        syncWebBtn();
        closeMobileSidebar();
      });
      el.chatList.appendChild(row);
    }
  }

  function formatMeta(m) {
    if (!m) return "";
    const parts = [];
    if (m.tool_status) {
      parts.push(`<span class="k-tag">${MD.escapeHtml(m.tool_status)}</span>`);
    } else if (m.web_searching) {
      parts.push('<span class="k-tag">Web\'de aranıyor…</span>');
    } else if (Array.isArray(m.web_sources) && m.web_sources.length) {
      parts.push(`<span class="k-tag">Web (${m.web_sources.length} kaynak)</span>`);
    } else if (m.web_error) {
      parts.push("Web kapalı/hata");
    }
    if (m.reasoning_effort && m.reasoning_effort !== "off") {
      parts.push(`Think:${MD.escapeHtml(m.reasoning_effort)}`);
    }
    if (m.lora) parts.push(MD.escapeHtml(m.lora));
    if (m.moe_top_k_layers) parts.push(`<span class="k-tag">K=${MD.escapeHtml(m.moe_top_k_layers)}</span>`);
    else if (m.moe_top_k) parts.push(`<span class="k-tag">K=${Number(m.moe_top_k)}</span>`);
    if (typeof m.voc === "number") parts.push(`VoC ${m.voc.toFixed(2)}`);
    if (m.kv_preserved) parts.push("KV-reuse");
    if (m.tok_s) parts.push(`${Number(m.tok_s).toFixed(1)} tok/s`);
    if (m.cached_n) parts.push(`cache ${Number(m.cached_n)}`);
    return parts.join(" · ");
  }

  function renderWebSourcesInto(container, sources) {
    container.innerHTML = "";
    if (!Array.isArray(sources) || !sources.length) {
      container.classList.add("hidden");
      return;
    }
    let added = 0;
    for (const s of sources) {
      const url = typeof s?.url === "string" ? s.url.trim() : "";
      if (!/^https?:\/\/[^\s<>"']+$/i.test(url)) continue;
      const a = document.createElement("a");
      a.className = "web-source-link";
      a.href = url;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      a.textContent = s.title || url;
      a.title = `${s.title || ""}\n${url}`.trim();
      container.appendChild(a);
      added += 1;
    }
    container.classList.toggle("hidden", added === 0);
  }

  function buildTurnNode(msg, isLastAssistant) {
    const wrap = document.createElement("div");
    wrap.className = "turn " + (msg.role === "user" ? "turn-user" : "turn-assistant");
    if (msg.role === "user") {
      if (msg.images?.length) {
        for (const src of msg.images) {
          const im = document.createElement("img");
          im.src = src;
          im.alt = "Eklenen görsel";
          im.className = "thumb";
          wrap.appendChild(im);
        }
      } else if (msg.omittedImages) {
        const note = document.createElement("div");
        note.className = "img-omitted-note";
        note.textContent = `[${msg.omittedImages} görsel yalnızca önceki oturumda tutuldu]`;
        wrap.appendChild(note);
      }
      const b = document.createElement("div");
      b.className = "bubble";
      b.textContent = msg.text || "";
      wrap.appendChild(b);
    } else {
      if (msg.thinking) {
        const det = document.createElement("details");
        det.className = "think-box";
        det.innerHTML = `<summary>Düşünme</summary><div class="think-body">${MD.escapeHtml(msg.thinking)}</div>`;
        wrap.appendChild(det);
      }
      const body = document.createElement("div");
      body.className = "body";
      body.innerHTML = MD.renderMarkdown(msg.text || "");
      wrap.appendChild(body);

      const sourcesWrap = document.createElement("div");
      sourcesWrap.className = "web-sources hidden";
      renderWebSourcesInto(sourcesWrap, msg.meta?.web_sources);
      wrap.appendChild(sourcesWrap);

      const footer = document.createElement("div");
      footer.className = "turn-footer";
      const meta = document.createElement("div");
      meta.className = "turn-meta";
      meta.innerHTML = formatMeta(msg.meta);
      footer.appendChild(meta);

      if (isLastAssistant) {
        const regen = document.createElement("button");
        regen.type = "button";
        regen.className = "regen-btn";
        regen.textContent = "↻ Yeniden Üret";
        regen.onclick = () => regenerateLast();
        regen.disabled = streaming;
        footer.appendChild(regen);
      }
      wrap.appendChild(footer);
    }
    return wrap;
  }

  function renderMessages() {
    const chat = currentChat();
    el.messages.innerHTML = "";
    if (!chat.messages.length) {
      el.messages.appendChild(el.emptyState);
      el.emptyState.classList.remove("hidden");
      return;
    }
    const lastIdx = chat.messages.length - 1;
    chat.messages.forEach((m, idx) => {
      const isLastAssistant = idx === lastIdx && m.role === "assistant";
      if (liveTurn?.message === m) {
        el.messages.appendChild(liveTurn.node);
        liveTurn.paint();
      } else {
        el.messages.appendChild(buildTurnNode(m, isLastAssistant));
      }
    });
    el.messages.scrollTop = el.messages.scrollHeight;
  }

  function documentFor(chatId) {
    return activeDocument?.chatId === chatId ? activeDocument.file : null;
  }
  function isDocumentChat(chat) {
    return Boolean(documentFor(chat.id)) || chat.messages.some((m) => m.documentLocal);
  }

  function buildApiMessages(chat) {
    const textOnly = isDocumentChat(chat);
    return chat.messages.map((m) => {
      if (!textOnly && m.role === "user" && m.images?.length) {
        const parts = m.images.map((url) => ({ type: "image_url", image_url: { url } }));
        if (m.text) parts.push({ type: "text", text: m.text });
        return { role: "user", content: parts };
      }
      return { role: m.role, content: m.text || "" };
    });
  }

  function renderPendingImages() {
    el.pendingImages.innerHTML = "";
    const doc = documentFor(activeId);
    const hasImgs = !doc && pendingImgs.length > 0;
    el.pendingImages.classList.toggle("hidden", !hasImgs && !doc);
    el.imageStorageNote.classList.toggle("hidden", !hasImgs && !doc);
    el.imageStorageNote.textContent = doc
      ? "Belge ve bu belgeyle yapılan konuşma geçmişe kaydedilmez."
      : "Görseller yalnızca bu oturumda tutulur; tarayıcı sohbet geçmişine kaydedilmez.";
    if (doc) {
      const chip = document.createElement("div");
      chip.className = "pending-chip";
      const name = document.createElement("span");
      name.textContent = doc.name;
      const del = document.createElement("button");
      del.type = "button";
      del.textContent = "×";
      del.setAttribute("aria-label", "Belgeyi kaldır");
      del.onclick = () => {
        activeDocument = null;
        renderPendingImages();
        syncWebBtn();
      };
      chip.appendChild(name);
      chip.appendChild(del);
      el.pendingImages.appendChild(chip);
      return;
    }
    pendingImgs.forEach((src, idx) => {
      const chip = document.createElement("div");
      chip.className = "pending-chip";
      const img = document.createElement("img");
      img.src = src;
      img.alt = "ek";
      const del = document.createElement("button");
      del.type = "button";
      del.textContent = "×";
      del.setAttribute("aria-label", "Görseli kaldır");
      del.onclick = () => {
        pendingImgs.splice(idx, 1);
        renderPendingImages();
      };
      chip.appendChild(img);
      chip.appendChild(del);
      el.pendingImages.appendChild(chip);
    });
  }

  function setStreaming(on) {
    streaming = on;
    el.sendBtn.textContent = on ? "■" : "↑";
    el.sendBtn.classList.toggle("stop", on);
    el.sendBtn.title = on ? "Durdur" : "Gönder";
    el.sendBtn.setAttribute("aria-label", on ? "Durdur" : "Gönder");
    el.messages.querySelectorAll(".regen-btn").forEach((button) => { button.disabled = on; });
  }

  async function stopStreaming() {
    try {
      const resp = await fetch("/api/chat/stop", { method: "POST" });
      if (!resp.ok && streaming) showError(`Durdurma isteği başarısız (HTTP ${resp.status}).`);
    } catch (err) {
      if (streaming) showError(`Durdurma isteği başarısız: ${err.message}`);
    }
  }

  async function streamAssistantTurn(chat, apiMessages) {
    clearError();
    if (el.emptyState.parentElement === el.messages) {
      el.emptyState.remove();
    }
    // Remove previous regen button without re-rendering prior turns.
    el.messages.querySelectorAll(".regen-btn").forEach((b) => b.remove());

    const file = documentFor(chat.id);
    const local = isDocumentChat(chat);
    const assistantMsg = { role: "assistant", text: "", thinking: "", meta: {}, documentLocal: local };
    chat.messages.push(assistantMsg);
    const turnEl = buildTurnNode(assistantMsg, false);
    el.messages.appendChild(turnEl);
    el.messages.scrollTop = el.messages.scrollHeight;

    const bodyEl = turnEl.querySelector(".body");
    const sourcesEl = turnEl.querySelector(".web-sources");
    const footerEl = turnEl.querySelector(".turn-footer");
    const metaEl = turnEl.querySelector(".turn-meta");
    let thinkEl = null;
    const plainText = document.createTextNode("");
    bodyEl.textContent = "";
    bodyEl.style.whiteSpace = "pre-wrap";
    bodyEl.style.overflowWrap = "anywhere";
    bodyEl.appendChild(plainText);
    let paintedLength = 0;

    const thinkVal = el.thinkSelect ? el.thinkSelect.value : "low";
    const reqBody = {
      messages: apiMessages,
      routing: el.routingSelect.value,
      reasoning_effort: thinkVal,
      enable_thinking: thinkVal !== "off",
      web_search: webSearchOn && !local,
      document_local: local,
      think_k: 4,
      temperature: 0.6,
      max_tokens: 4096,
    };
    if (loadedLoras.length) {
      reqBody.lora_id = Number(el.loraSelect.value);
    }

    // Coalesce SSE chunks into one text append per frame; format Markdown once at EOF.
    let dirtyText = false;
    let dirtyThink = false;
    let dirtyMeta = false;
    let rafId = 0;

    function flushRender(final = false) {
      if (rafId) {
        cancelAnimationFrame(rafId);
        rafId = 0;
      }
      const visible = turnEl.parentElement === el.messages;
      if (!visible && !final) return;
      if (!dirtyText && !dirtyThink && !dirtyMeta && !final) return;
      const nearBottom = visible &&
        el.messages.scrollHeight - el.messages.scrollTop - el.messages.clientHeight < 120;

      if (dirtyMeta) {
        metaEl.innerHTML = formatMeta(assistantMsg.meta);
        renderWebSourcesInto(sourcesEl, assistantMsg.meta.web_sources);
        dirtyMeta = false;
      }
      if (dirtyThink) {
        if (!thinkEl) {
          const det = document.createElement("details");
          det.className = "think-box";
          det.open = true;
          det.innerHTML = `<summary>Düşünme</summary><div class="think-body"></div>`;
          turnEl.insertBefore(det, bodyEl);
          thinkEl = det.querySelector(".think-body");
        }
        thinkEl.textContent = assistantMsg.thinking;
        dirtyThink = false;
      }
      if (final && visible) {
        bodyEl.style.whiteSpace = "";
        bodyEl.style.overflowWrap = "";
        bodyEl.innerHTML = MD.renderMarkdown(assistantMsg.text);
      } else if (dirtyText && visible) {
        plainText.appendData(assistantMsg.text.slice(paintedLength));
        paintedLength = assistantMsg.text.length;
      }
      dirtyText = false;
      if (nearBottom) {
        el.messages.scrollTop = el.messages.scrollHeight;
      }
    }

    function scheduleRender() {
      if (!rafId && turnEl.parentElement === el.messages) {
        rafId = requestAnimationFrame(() => {
          rafId = 0;
          flushRender(false);
        });
      }
    }

    liveTurn = { message: assistantMsg, node: turnEl, paint: () => flushRender() };
    setStreaming(true);
    try {
      if (file) {
        // At most 1 MiB; neither the File nor this temporary payload is in persisted chat state.
        const bytes = new Uint8Array(await file.arrayBuffer());
        let binary = "";
        for (let i = 0; i < bytes.length; i += 8192) {
          binary += String.fromCharCode(...bytes.subarray(i, i + 8192));
        }
        reqBody.document = { name: file.name, base64: btoa(binary) };
      }
      const resp = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(reqBody),
      });
      if (!resp.ok || !resp.body) {
        const errText = await resp.text().catch(() => "");
        const friendly = resp.status === 429 || resp.status === 503
          ? "Sunucu şu an yoğun (kuyruk dolu); lütfen birkaç saniye sonra tekrar deneyin."
          : `İstek başarısız (HTTP ${resp.status}): ${errText.slice(0, 260) || "Bilinmeyen hata"}`;
        assistantMsg.text = `[${friendly}]`;
        dirtyText = true;
        if (activeId === chat.id) showError(friendly);
        return;
      }

      const reader = resp.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      let evName = "message";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const lines = buf.split("\n");
        buf = lines.pop() || "";
        let hadUpdate = false;
        for (const rawLine of lines) {
          const line = rawLine.endsWith("\r") ? rawLine.slice(0, -1) : rawLine;
          if (!line) {
            evName = "message";
            continue;
          }
          if (line.startsWith("event:")) {
            evName = line.slice(6).trim();
          } else if (line.startsWith("data:")) {
            let data = {};
            try { data = JSON.parse(line.slice(5).trim()); } catch { continue; }
            if (evName === "meta") {
              Object.assign(assistantMsg.meta, data);
              dirtyMeta = true;
              hadUpdate = true;
            } else if (evName === "thinking") {
              assistantMsg.thinking += data.text || "";
              dirtyThink = true;
              hadUpdate = true;
            } else if (evName === "token") {
              assistantMsg.text += data.text || "";
              dirtyText = true;
              hadUpdate = true;
            } else if (evName === "done") {
              Object.assign(assistantMsg.meta, data);
              delete assistantMsg.meta.web_searching;
              delete assistantMsg.meta.tool_status;
              dirtyMeta = true;
              if (thinkEl) thinkEl.parentElement.open = false;
              hadUpdate = true;
            } else if (evName === "error") {
              const em = data.message || "bilinmiyor";
              assistantMsg.text += `\n\n[Hata: ${em}]`;
              dirtyText = true;
              if (activeId === chat.id) showError(em);
              hadUpdate = true;
            }
          }
        }
        if (hadUpdate) scheduleRender();
      }
    } catch (err) {
      const msg = `Bağlantı hatası: ${err.message}`;
      assistantMsg.text += `\n\n[${msg}]`;
      dirtyText = true;
      if (activeId === chat.id) showError(msg);
    } finally {
      delete assistantMsg.meta.web_searching;
      delete assistantMsg.meta.tool_status;
      dirtyMeta = true;
      flushRender(true);
      setStreaming(false);
      liveTurn = null;
      if (thinkEl) thinkEl.parentElement.open = false;
      const regen = document.createElement("button");
      regen.type = "button";
      regen.className = "regen-btn";
      regen.textContent = "↻ Yeniden Üret";
      regen.onclick = () => regenerateLast();
      footerEl.appendChild(regen);
      saveChats();
      refreshStatus();
    }
  }

  async function sendMessage() {
    if (streaming) return;
    const text = el.prompt.value.trim();
    const chat = currentChat();
    const local = isDocumentChat(chat);
    if (!text && (local || !pendingImgs.length)) return;
    if (!chat.messages.length && text && !local) {
      chat.title = text.slice(0, 42);
      renderChatList();
    }
    const userMsg = { role: "user", text, images: local ? [] : pendingImgs.slice(), documentLocal: local };
    chat.messages.push(userMsg);
    if (el.emptyState.parentElement === el.messages) {
      el.emptyState.remove();
    }
    el.messages.appendChild(buildTurnNode(userMsg, false));
    const apiMessages = buildApiMessages(chat);

    pendingImgs = [];
    el.prompt.value = "";
    el.prompt.style.height = "auto";
    renderPendingImages();

    await streamAssistantTurn(chat, apiMessages);
  }

  async function regenerateLast() {
    if (streaming) return;
    const chat = currentChat();
    if (!chat.messages.length) return;
    if (chat.messages[chat.messages.length - 1].role === "assistant") {
      chat.messages.pop();
      if (el.messages.lastElementChild?.classList.contains("turn-assistant")) {
        el.messages.lastElementChild.remove();
      }
    }
    if (!chat.messages.length) return;
    const apiMessages = buildApiMessages(chat);
    await streamAssistantTurn(chat, apiMessages);
  }

  function exportActiveChatMarkdown() {
    const chat = currentChat();
    const lines = [`# ${chat.title || "ARGUS Sohbet"}`, ""];
    for (const m of chat.messages.filter((m) => !m.documentLocal)) {
      lines.push(m.role === "user" ? "## Kullanıcı" : "## ARGUS");
      lines.push("");
      if (m.thinking) {
        lines.push("<details><summary>Düşünme</summary>");
        lines.push("");
        lines.push(m.thinking);
        lines.push("");
        lines.push("</details>");
        lines.push("");
      }
      lines.push(m.text || "");
      lines.push("");
    }
    const blob = new Blob([lines.join("\n")], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${(chat.title || "argus-chat").replace(/[^a-zA-Z0-9_-]+/g, "_").slice(0, 40)}.md`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function renderTelemetryPopover(st) {
    const mc = st.model_capabilities;
    const rows = [
      ["Model", st.model_name || "Yüklü değil"],
      ["Mimari", mc?.architecture_class || "—"],
      ["Bağlam", st.context_length ? `${st.context_length}` : "—"],
      ["VRAM", st.vram?.total_mib ? `${st.vram.used_mib} / ${st.vram.total_mib} MiB` : "Uyku / CPU"],
      ["RAM", st.ram?.total_gib ? `${st.ram.used_gib} / ${st.ram.total_gib} GiB` : "—"],
      ["Kalibrasyon", st.calibrated ? "Aktif" : "Safe"],
    ];
    if (st.supervisor?.launch_summary) {
      rows.push(["Yerleşim", st.supervisor.launch_summary]);
    }
    if (st.argus) {
      const a = st.argus;
      if (a.p3_ready || (a.p3_buffers_active ?? 0) > 0) {
        rows.push(["P3 Tampon", `${a.p3_buffers_active ?? (a.p3_ready ? 1 : 0)} (ov=${a.p3_dma_overlapped_layers ?? 0})`]);
      }
      if (a.ram_pinned_layers != null) {
        rows.push(["RAM Katman", `${a.ram_pinned_layers} pin · ${a.ram_reclaimed_mib ?? 0} MiB geri`]);
      }
      if (a.kv_mirror_layers != null && a.kv_mirror_layers > 0) {
        rows.push(["KV Mirror", `${a.kv_mirror_layers} katman`]);
      }
    }
    el.telemetryDetails.innerHTML = rows
      .map(([k, v]) => `<dt>${MD.escapeHtml(k)}</dt><dd>${MD.escapeHtml(v)}</dd>`)
      .join("");

    const prof = st.argus?.profile || st.argus?.decode_profile;
    if (prof && (prof.enabled || Number(prof.level ?? 0) > 0)) {
      el.profilerSection.classList.remove("hidden");
      const pRows = [
        ["Token", String(prof.decode_tokens ?? prof.tokens ?? 0)],
        ["Wall / tok", `${Number(prof.decode_wall_ms ?? 0).toFixed(2)} ms`],
        ["CPU Split", `${Number(prof.cpu_split_ms ?? 0).toFixed(2)} ms`],
        ["GPU Pre HW", `${Number(prof.gpu_pre_hw_ms ?? 0).toFixed(2)} ms`],
        ["Split / tok", Number(prof.splits_per_tok ?? 0).toFixed(1)],
        ["Overlap / tok", Number(prof.overlap_launches_per_tok ?? 0).toFixed(1)],
      ];
      const mmCalls = Number(prof.cpu_mm_calls_per_tok ?? prof.cpu_mm_calls ?? 0);
      if (mmCalls > 0 || Number(prof.cpu_mm_compute_ms ?? 0) > 0) {
        pRows.push([
          "CPU MatMul",
          `${Number(prof.cpu_mm_compute_ms ?? 0).toFixed(2)} ms (${mmCalls.toFixed(1)}/tok)`,
        ]);
      }
      el.profilerDetails.innerHTML = pRows
        .map(([k, v]) => `<dt>${MD.escapeHtml(k)}</dt><dd>${MD.escapeHtml(v)}</dd>`)
        .join("");
    } else {
      el.profilerSection.classList.add("hidden");
    }

    if (st.vram_profile && document.activeElement !== el.vramProfileSelect) {
      el.vramProfileSelect.value = st.vram_profile;
    }
  }

  async function refreshModels() {
    try {
      const r = await fetch("/api/models");
      const data = await r.json();
      el.modelSelect.innerHTML = "";
      const models = data.models || [];
      if (!models.length) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "Model bulunamadı";
        opt.disabled = true;
        opt.selected = true;
        el.modelSelect.appendChild(opt);
        return;
      }
      for (const m of models) {
        const opt = document.createElement("option");
        opt.value = m.path;
        opt.textContent = `${m.name} (${m.size_gib}G)`;
        opt.selected = !!m.active;
        if (m.active) activeModelPath = m.path;
        el.modelSelect.appendChild(opt);
      }
      if (!activeModelPath && models[0]) activeModelPath = models[0].path;
    } catch {}
  }

  async function refreshStatus() {
    if (statusInFlight) return;
    statusInFlight = true;
    try {
      const r = await fetch("/api/status");
      const st = await r.json();
      el.statusDot.className = "dot " + (st.backend_ok ? "online" : "offline");
      visionEnabled = Boolean(st.vision_enabled);
      el.imgInput.accept = DOCUMENT_EXTENSIONS + (visionEnabled ? ",image/*" : "");
      const isNonMoe = !!(st.model_capabilities && !st.model_capabilities.has_routed_moe);
      el.routingSelect.classList.toggle("hidden", isNonMoe);
      if (st.model_path) activeModelPath = st.model_path;

      const parts = [];
      if (st.vram?.total_mib) parts.push(`VRAM ${st.vram.used_mib}/${st.vram.total_mib}M`);
      if (st.ram?.total_gib) parts.push(`RAM ${st.ram.used_gib}/${st.ram.total_gib}G`);
      if (!isNonMoe && st.argus?.moe_top_k) parts.push(`K=${st.argus.moe_top_k}`);
      else if (!isNonMoe && st.argus?.p3_ready) parts.push(`P3×${st.argus.p3_buffers_active || 1}`);
      else if (st.model_capabilities?.architecture_class) parts.push(st.model_capabilities.architecture_class);
      el.metricsStrip.textContent = st.backend_ok ? (parts.join(" · ") || "Hazır") : "Motor kapalı";
      el.emptySub.textContent = st.backend_ok
        ? `${st.model_name}${st.vram_profile ? ` · ${st.vram_profile}` : ""}`
        : "Backend kapalı — argus start";

      renderTelemetryPopover(st);

      const loras = st.loras || [];
      loadedLoras = loras;
      if (loras.length) {
        const activeEntry = loras.find((a) => Number(a.scale) > 0);
        const curVal = activeEntry ? String(activeEntry.id) : "-1";
        if (document.activeElement !== el.loraSelect) {
          el.loraSelect.innerHTML = "";
          const baseOpt = document.createElement("option");
          baseOpt.value = "-1";
          baseOpt.textContent = "Base (LoRA yok)";
          baseOpt.selected = curVal === "-1";
          el.loraSelect.appendChild(baseOpt);
          for (const a of loras) {
            const opt = document.createElement("option");
            opt.value = String(a.id);
            opt.textContent = a.name || `lora-${a.id}`;
            opt.selected = String(a.id) === curVal;
            el.loraSelect.appendChild(opt);
          }
        }
        el.loraSelect.classList.remove("hidden");
      } else {
        el.loraSelect.classList.add("hidden");
      }
    } catch {
      el.statusDot.className = "dot offline";
      el.metricsStrip.textContent = "Bağlantı yok";
    } finally {
      statusInFlight = false;
    }
  }

  async function switchModelOrProfile(modelPath, vramProfile) {
    const targetPath = modelPath || el.modelSelect.value || activeModelPath;
    if (!targetPath) {
      showError("Değiştirilecek geçerli bir GGUF modeli seçili değil.");
      return;
    }
    clearError();
    el.modelSelect.disabled = true;
    el.applyProfileBtn.disabled = true;
    el.metricsStrip.textContent = "Model yükleniyor…";
    try {
      const r = await fetch("/api/models/switch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model_path: targetPath,
          enable_vision: true,
          vram_profile: vramProfile || el.vramProfileSelect.value || "balanced",
        }),
      });
      if (!r.ok) {
        const detail = await r.text().catch(() => "");
        showError(`Model/profil değiştirilemedi (HTTP ${r.status}): ${detail.slice(0, 220)}`);
      }
    } catch (err) {
      showError(`Model değiştirme bağlantı hatası: ${err.message}`);
    } finally {
      el.modelSelect.disabled = false;
      el.applyProfileBtn.disabled = false;
      refreshModels();
      refreshStatus();
    }
  }

  function setPopoverOpen(open) {
    el.popover.classList.toggle("hidden", !open);
    el.metricsBtn.setAttribute("aria-expanded", open ? "true" : "false");
  }

  el.toggleSidebar.onclick = () => {
    const willCollapse = !el.sidebar.classList.contains("collapsed");
    el.sidebar.classList.toggle("collapsed", willCollapse);
    if (window.innerWidth <= 760) {
      el.sidebarBackdrop.classList.toggle("hidden", willCollapse);
    }
  };
  el.sidebarBackdrop.onclick = closeMobileSidebar;
  el.newChat.onclick = () => { createChat(); closeMobileSidebar(); };
  el.exportChat.onclick = exportActiveChatMarkdown;
  el.errorBannerClose.onclick = clearError;

  el.metricsBtn.onclick = () => setPopoverOpen(el.popover.classList.contains("hidden"));
  el.popoverClose.onclick = () => setPopoverOpen(false);
  document.addEventListener("click", (e) => {
    if (!el.popover.classList.contains("hidden") && !el.popover.contains(e.target) && !el.metricsBtn.contains(e.target)) {
      setPopoverOpen(false);
    }
  });

  el.applyProfileBtn.onclick = () => switchModelOrProfile(el.modelSelect.value, el.vramProfileSelect.value);
  el.resetProfileBtn.onclick = async () => {
    el.resetProfileBtn.disabled = true;
    try {
      const r = await fetch("/api/profile/reset", { method: "POST" });
      if (!r.ok) showError(`Profiler sıfırlanamadı (HTTP ${r.status}).`);
    } catch (err) {
      showError(`Profiler sıfırlama hatası: ${err.message}`);
    } finally {
      el.resetProfileBtn.disabled = false;
      refreshStatus();
    }
  };

  el.messages.addEventListener("click", async (e) => {
    const btn = e.target.closest(".code-copy-btn");
    if (!btn) return;
    const code = btn.closest(".code-block")?.querySelector("pre code")?.textContent || "";
    try {
      await navigator.clipboard.writeText(code);
      btn.textContent = "Kopyalandı";
      setTimeout(() => { btn.textContent = "Kopyala"; }, 1400);
    } catch {
      btn.textContent = "Hata";
    }
  });

  el.loraSelect.onchange = async () => {
    if (!loadedLoras.length) return;
    const chosen = Number(el.loraSelect.value);
    const adapters = chosen < 0 ? [] : [{ id: chosen, scale: 1.0 }];
    el.loraSelect.disabled = true;
    try {
      const r = await fetch("/api/loras", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ adapters }),
      });
      if (!r.ok) showError(`LoRA güncellenemedi (HTTP ${r.status}).`);
    } catch (err) {
      showError(`LoRA güncelleme hatası: ${err.message}`);
    }
    el.loraSelect.disabled = false;
    refreshStatus();
  };

  el.modelSelect.onchange = () => switchModelOrProfile(el.modelSelect.value, el.vramProfileSelect.value);
  if (el.thinkSelect) {
    el.thinkSelect.onchange = savePrefs;
  }
  if (el.webBtn) {
    el.webBtn.onclick = () => {
      webSearchOn = !webSearchOn;
      syncWebBtn();
      savePrefs();
    };
  }

  el.imgInput.onchange = () => {
    const f = el.imgInput.files?.[0];
    if (!f) return;
    el.imgInput.value = "";
    if (/\.(pdf|xlsx|docx)$/i.test(f.name)) {
      if (!f.size || f.size > MAX_DOCUMENT_BYTES) {
        showError("Belge boş veya 1 MiB sınırını aşıyor.");
        return;
      }
      activeDocument = { chatId: currentChat().id, file: f };
      pendingImgs = [];
      renderPendingImages();
      syncWebBtn();
      return;
    }
    if (!visionEnabled || !f.type.startsWith("image/") || isDocumentChat(currentChat())) {
      showError("Yalnızca PDF, XLSX, DOCX ve destekleyen modellerde görsel eklenebilir.");
      return;
    }
    const owner = activeId;
    const reader = new FileReader();
    reader.onload = () => {
      if (owner !== activeId || isDocumentChat(currentChat())) return;
      pendingImgs.push(String(reader.result));
      renderPendingImages();
    };
    reader.readAsDataURL(f);
    el.imgInput.value = "";
  };

  el.prompt.addEventListener("input", () => {
    el.prompt.style.height = "auto";
    el.prompt.style.height = Math.min(200, el.prompt.scrollHeight) + "px";
  });

  el.prompt.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (!streaming) sendMessage();
    }
  });

  el.composer.addEventListener("submit", (e) => {
    e.preventDefault();
    if (streaming) stopStreaming();
    else sendMessage();
  });

  if (window.innerWidth <= 760) {
    el.sidebar.classList.add("collapsed");
  }
  if (!activeId) {
    createChat();
  } else {
    renderChatList();
    renderMessages();
  }
  loadPrefs();
  refreshStatus();
  refreshModels();
  setInterval(() => {
    if (!streaming) refreshStatus();
  }, 8000);
})();
