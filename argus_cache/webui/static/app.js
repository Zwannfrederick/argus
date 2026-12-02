(() => {
  const STORE_KEY = "argus_bare_chats_v2";
  const el = {
    sidebar: document.getElementById("sidebar"),
    toggleSidebar: document.getElementById("toggle-sidebar"),
    newChat: document.getElementById("new-chat-btn"),
    chatList: document.getElementById("chat-list"),
    modelSelect: document.getElementById("model-select"),
    routingSelect: document.getElementById("routing-select"),
    loraSelect: document.getElementById("lora-select"),
    statusDot: document.getElementById("status-dot"),
    metricsStrip: document.getElementById("metrics-strip"),
    messages: document.getElementById("messages"),
    emptyState: document.getElementById("empty-state"),
    emptySub: document.getElementById("empty-sub"),
    composer: document.getElementById("composer"),
    prompt: document.getElementById("prompt"),
    sendBtn: document.getElementById("send-btn"),
    imgBtn: document.getElementById("img-btn"),
    imgInput: document.getElementById("img-input"),
    pendingImages: document.getElementById("pending-images"),
  };

  let chats = loadChats();
  let activeId = chats[0]?.id || createChat().id;
  let pendingImgs = [];
  let streaming = false;
  let loadedLoras = [];

  function loadChats() {
    try {
      const raw = JSON.parse(localStorage.getItem(STORE_KEY) || "[]");
      return Array.isArray(raw) ? raw : [];
    } catch { return []; }
  }

  function saveChats() {
    localStorage.setItem(STORE_KEY, JSON.stringify(chats.slice(0, 40)));
  }

  function createChat() {
    const c = { id: "c_" + Date.now().toString(36), title: "Yeni Sohbet", messages: [] };
    chats.unshift(c);
    activeId = c.id;
    saveChats();
    renderChatList();
    renderMessages();
    return c;
  }

  function currentChat() {
    return chats.find(c => c.id === activeId) || createChat();
  }

  function esc(s) {
    return String(s).replace(/[&<>"']/g, m => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" }[m]));
  }

  function renderMarkdown(text) {
    const blocks = String(text || "").split(/```(\w*)\n?([\s\S]*?)```/g);
    let html = "";
    for (let i = 0; i < blocks.length; i++) {
      if (i % 3 === 0) {
        const inline = esc(blocks[i]).replace(/`([^`]+)`/g, "<code>$1</code>");
        html += inline;
      } else if (i % 3 === 2) {
        html += `<pre><code>${esc(blocks[i])}</code></pre>`;
      }
    }
    return html;
  }

  function renderChatList() {
    el.chatList.innerHTML = "";
    for (const c of chats) {
      const row = document.createElement("div");
      row.className = "chat-item" + (c.id === activeId ? " active" : "");
      row.innerHTML = `<span class="chat-item-title">${esc(c.title)}</span><button class="chat-del" title="Sil">×</button>`;
      row.addEventListener("click", (e) => {
        if (e.target.classList.contains("chat-del")) {
          chats = chats.filter(x => x.id !== c.id);
          if (!chats.length) createChat();
          else if (activeId === c.id) activeId = chats[0].id;
          saveChats();
          renderChatList();
          renderMessages();
          return;
        }
        activeId = c.id;
        renderChatList();
        renderMessages();
      });
      el.chatList.appendChild(row);
    }
  }

  function formatMeta(m) {
    if (!m) return "";
    const parts = [];
    if (m.lora) parts.push(esc(m.lora));
    if (m.moe_top_k_layers) parts.push(`<span class="k-tag">K=${esc(m.moe_top_k_layers)}</span>`);
    else if (m.moe_top_k) parts.push(`<span class="k-tag">K=${m.moe_top_k}</span>`);
    if (typeof m.voc === "number") parts.push(`VoC ${m.voc.toFixed(2)}`);
    if (m.kv_preserved) parts.push("KV-reuse");
    if (m.tok_s) parts.push(`${m.tok_s} tok/s`);
    if (m.cached_n) parts.push(`cache ${m.cached_n}`);
    return parts.join(" · ");
  }

  function buildTurnNode(msg) {
    const wrap = document.createElement("div");
    wrap.className = "turn " + (msg.role === "user" ? "turn-user" : "turn-assistant");
    if (msg.role === "user") {
      if (msg.images?.length) {
        for (const src of msg.images) {
          const im = document.createElement("img");
          im.src = src;
          im.className = "thumb";
          wrap.appendChild(im);
        }
      }
      const b = document.createElement("div");
      b.className = "bubble";
      b.textContent = msg.text || "";
      wrap.appendChild(b);
    } else {
      if (msg.thinking) {
        const det = document.createElement("details");
        det.className = "think-box";
        det.innerHTML = `<summary>Düşünme</summary><div class="think-body">${esc(msg.thinking)}</div>`;
        wrap.appendChild(det);
      }
      const body = document.createElement("div");
      body.className = "body";
      body.innerHTML = renderMarkdown(msg.text || "");
      wrap.appendChild(body);
      const meta = document.createElement("div");
      meta.className = "turn-meta";
      meta.innerHTML = formatMeta(msg.meta);
      wrap.appendChild(meta);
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
    for (const m of chat.messages) el.messages.appendChild(buildTurnNode(m));
    el.messages.scrollTop = el.messages.scrollHeight;
  }

  function buildApiMessages(chat) {
    return chat.messages.map(m => {
      if (m.role === "user" && m.images?.length) {
        const parts = m.images.map(url => ({ type: "image_url", image_url: { url } }));
        if (m.text) parts.push({ type: "text", text: m.text });
        return { role: "user", content: parts };
      }
      return { role: m.role, content: m.text || "" };
    });
  }

  function renderPendingImages() {
    el.pendingImages.innerHTML = "";
    el.pendingImages.classList.toggle("hidden", !pendingImgs.length);
    pendingImgs.forEach((src, idx) => {
      const chip = document.createElement("div");
      chip.className = "pending-chip";
      chip.innerHTML = `<img src="${src}" alt="ek"><button type="button">×</button>`;
      chip.querySelector("button").onclick = () => {
        pendingImgs.splice(idx, 1);
        renderPendingImages();
      };
      el.pendingImages.appendChild(chip);
    });
  }

  function setStreaming(on) {
    streaming = on;
    el.sendBtn.textContent = on ? "■" : "↑";
    el.sendBtn.classList.toggle("stop", on);
    el.sendBtn.title = on ? "Durdur" : "Gönder";
  }

  async function stopStreaming() {
    try { await fetch("/api/chat/stop", { method: "POST" }); } catch {}
  }

  async function sendMessage() {
    if (streaming) return;
    const text = el.prompt.value.trim();
    if (!text && !pendingImgs.length) return;

    const chat = currentChat();
    if (!chat.messages.length && text) {
      chat.title = text.slice(0, 42);
      renderChatList();
    }
    chat.messages.push({ role: "user", text, images: pendingImgs.slice() });
    const apiMessages = buildApiMessages(chat);

    const assistantMsg = { role: "assistant", text: "", thinking: "", meta: {} };
    chat.messages.push(assistantMsg);
    pendingImgs = [];
    el.prompt.value = "";
    el.prompt.style.height = "auto";
    renderPendingImages();
    renderMessages();

    const turnEl = el.messages.lastElementChild;
    const bodyEl = turnEl.querySelector(".body");
    const metaEl = turnEl.querySelector(".turn-meta");
    let thinkEl = null;

    setStreaming(true);
    try {
      const resp = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          messages: apiMessages,
          routing: el.routingSelect.value,
          think_k: 4,
          temperature: 0.6,
          max_tokens: 2048,
        }),
      });
      if (!resp.ok || !resp.body) {
        const errText = await resp.text().catch(() => "");
        assistantMsg.text = `[HTTP ${resp.status}: ${errText.slice(0, 300) || "İstek başarısız"}]`;
        bodyEl.innerHTML = renderMarkdown(assistantMsg.text);
        return;
      }
      const reader = resp.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      let evName = "message";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        const nearBottom = el.messages.scrollHeight - el.messages.scrollTop - el.messages.clientHeight < 90;
        buf += dec.decode(value, { stream: true });
        const lines = buf.split("\n");
        buf = lines.pop() || "";
        for (const line of lines) {
          if (line.startsWith("event:")) {
            evName = line.slice(6).trim();
          } else if (line.startsWith("data:")) {
            let data = {};
            try { data = JSON.parse(line.slice(5).trim()); } catch { continue; }
            if (evName === "meta") {
              Object.assign(assistantMsg.meta, data);
              metaEl.innerHTML = formatMeta(assistantMsg.meta);
            } else if (evName === "thinking") {
              assistantMsg.thinking += data.text || "";
              if (!thinkEl) {
                const det = document.createElement("details");
                det.className = "think-box";
                det.open = true;
                det.innerHTML = `<summary>Düşünme</summary><div class="think-body"></div>`;
                turnEl.insertBefore(det, bodyEl);
                thinkEl = det.querySelector(".think-body");
              }
              thinkEl.textContent = assistantMsg.thinking;
            } else if (evName === "token") {
              assistantMsg.text += data.text || "";
              bodyEl.innerHTML = renderMarkdown(assistantMsg.text);
            } else if (evName === "done") {
              Object.assign(assistantMsg.meta, data);
              metaEl.innerHTML = formatMeta(assistantMsg.meta);
              if (thinkEl) thinkEl.parentElement.open = false;
            } else if (evName === "error") {
              assistantMsg.text += `\n[Hata: ${data.message || "bilinmiyor"}]`;
              bodyEl.innerHTML = renderMarkdown(assistantMsg.text);
            }
            if (nearBottom) el.messages.scrollTop = el.messages.scrollHeight;
          }
        }
      }
    } catch (err) {
      assistantMsg.text += `\n[Bağlantı hatası: ${err.message}]`;
      bodyEl.innerHTML = renderMarkdown(assistantMsg.text);
    } finally {
      setStreaming(false);
      saveChats();
      refreshStatus();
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
        el.modelSelect.appendChild(opt);
      }
    } catch {}
  }

  async function refreshStatus() {
    try {
      const r = await fetch("/api/status");
      const st = await r.json();
      el.statusDot.className = "dot " + (st.backend_ok ? "online" : "offline");
      el.imgBtn.classList.toggle("hidden", !st.vision_enabled);

      const parts = [];
      if (st.vram?.total_mib) parts.push(`VRAM ${st.vram.used_mib}/${st.vram.total_mib}M`);
      if (st.ram?.total_gib) parts.push(`RAM ${st.ram.used_gib}/${st.ram.total_gib}G`);
      if (st.argus?.moe_top_k) parts.push(`K=${st.argus.moe_top_k}`);
      else if (st.argus?.p3_ready) parts.push("P3");
      el.metricsStrip.textContent = st.backend_ok ? (parts.join(" · ") || "Hazır") : "Motor kapalı";
      el.emptySub.textContent = st.backend_ok
        ? `${st.model_name}${st.voc ? " · VoC aktif" : ""}`
        : "llama-server kapalı — ./scripts/argus_ctl.sh start";

      const loras = st.loras || [];
      loadedLoras = loras;
      if (loras.length) {
        const activeEntry = loras.find(a => Number(a.scale) > 0);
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
    }
  }

  el.toggleSidebar.onclick = () => el.sidebar.classList.toggle("collapsed");
  el.newChat.onclick = () => createChat();

  el.loraSelect.onchange = async () => {
    if (!loadedLoras.length) return;
    const chosen = Number(el.loraSelect.value);
    const adapters = chosen < 0 ? [] : [{ id: chosen, scale: 1.0 }];
    el.loraSelect.disabled = true;
    try {
      await fetch("/api/loras", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ adapters }),
      });
    } catch {}
    el.loraSelect.disabled = false;
    refreshStatus();
  };

  el.modelSelect.onchange = async () => {
    const path = el.modelSelect.value;
    if (!path) return;
    el.modelSelect.disabled = true;
    el.metricsStrip.textContent = "Model yükleniyor…";
    try {
      const r = await fetch("/api/models/switch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_path: path, enable_vision: true }),
      });
      if (!r.ok) el.metricsStrip.textContent = "Model değiştirilemedi";
    } catch {
      el.metricsStrip.textContent = "Bağlantı hatası";
    } finally {
      el.modelSelect.disabled = false;
      refreshStatus();
    }
  };

  el.imgInput.onchange = () => {
    const f = el.imgInput.files?.[0];
    if (!f) return;
    const reader = new FileReader();
    reader.onload = () => {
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

  renderChatList();
  renderMessages();
  refreshModels();
  refreshStatus();
  setInterval(refreshStatus, 8000);
})();
