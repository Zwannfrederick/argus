(() => {
  "use strict";

  const state = {
    sessions: [],
    activeSession: null,
    mode: "assistant",
    webMode: "auto",
    pcMode: "auto",
    autoCompact: true,
    enableThinking: false,
    visionEnabled: false,
    workspaceDir: "",
    maxContextTokens: 65536,
    pendingUploads: [],
    pendingImages: [],
    abortController: null,
    activeAssistantDom: null,
    streamingSessionId: null,
  };

  const el = (id) => document.getElementById(id);
  const { escapeHtml } = window.ArgusMarkdown;
  const {
    safeCopy,
    switchDockTab,
    setCanvasContent,
    renderCitationsInto,
    renderPermissionCard,
    renderCompactionBanner,
    wireCanvasEvents,
    createAssistantDom,
    appendUserMessageDom,
  } = window.ArgusPanels;
  const {
    MODE_CONFIG,
    renderResearchLoopBar,
    renderResearchStatePane,
    renderQuizPane,
    renderFlashcardsPane,
    renderGroundingBadge,
  } = window.ArgusStudyResearch;
  const Controls = window.ArgusControls;

  async function fetchJson(url, opts = {}) {
    const res = await fetch(url, opts);
    if (!res.ok) {
      const errText = await res.text();
      throw new Error(errText || `HTTP ${res.status}`);
    }
    return res.json();
  }

  function isNearBottom() {
    const sc = el("messages-scroll");
    if (!sc) return true;
    return sc.scrollHeight - sc.scrollTop - sc.clientHeight < 130;
  }

  function scrollToBottom(force = false) {
    const sc = el("messages-scroll");
    if (!sc) return;
    if (force || isNearBottom()) {
      sc.scrollTop = sc.scrollHeight;
    }
  }

  function updateContextBadge(activeEstTokens) {
    const maxK = Math.round((state.maxContextTokens || 65536) / 1024);
    const compactedId = state.activeSession && state.activeSession.compacted_until_msg_id;
    if (activeEstTokens && activeEstTokens > 0) {
      const actStr = activeEstTokens >= 1000 ? `~${(activeEstTokens / 1000).toFixed(1)}K` : `~${activeEstTokens}`;
      el("ctx-badge").textContent = compactedId
        ? `${actStr} / ${maxK}K (🗜️ #${compactedId})`
        : `${actStr} / ${maxK}K Bağlam`;
    } else {
      el("ctx-badge").textContent = compactedId ? `${maxK}K (🗜️ #${compactedId})` : `${maxK}K Bağlam`;
    }
  }

  async function refreshStatus() {
    try {
      const st = await fetchJson("/api/status");
      el("status-dot").classList.toggle("online", Boolean(st.backend_ok));
      el("model-subtitle").textContent = st.backend_ok ? st.model_name : "Motor çevrimdışı";
      state.visionEnabled = Boolean(st.vision_enabled);
      const vb = el("vision-badge");
      if (vb) vb.hidden = !state.visionEnabled;
      const svb = el("sidebar-vision-badge");
      if (svb) svb.hidden = !state.visionEnabled;
      if (st.context_length) {
        state.maxContextTokens = st.context_length;
        updateContextBadge();
      }
      if (!state.workspaceDir && st.default_workspace) {
        el("workspace-input").placeholder = st.default_workspace;
      }
      if (Controls && Controls.updateHardwareMeters) {
        Controls.updateHardwareMeters(st, (bmPath) => {
          applyWorkspaceDir(bmPath).catch((e) => Controls.showToast(e.message, "error"));
        });
      }
      const slotEv = st.slot_cache && st.slot_cache.last_event;
      const slotEl = el("slot-badge");
      if (slotEl && Controls && Controls.formatSlotBadge) {
        const lbl = Controls.formatSlotBadge(slotEv);
        slotEl.hidden = !lbl;
        if (lbl) slotEl.textContent = lbl;
      }
    } catch (_) {
      el("status-dot").classList.remove("online");
      el("model-subtitle").textContent = "Bağlantı yok";
    }
  }

  function applyThinkingUI(enabled) {
    state.enableThinking = Boolean(enabled);
    const b = el("btn-think-toggle");
    if (!b) return;
    b.classList.toggle("active", state.enableThinking);
    b.setAttribute("aria-pressed", String(state.enableThinking));
    b.textContent = state.enableThinking ? "🧠 Düşünme: Açık" : "🧠 Düşünme: Kapalı";
  }

  function applyAutoCompactUI(enabled) {
    state.autoCompact = Boolean(enabled);
    const b = el("btn-autocompact-toggle");
    if (!b) return;
    b.classList.toggle("active", state.autoCompact);
    b.setAttribute("aria-pressed", String(state.autoCompact));
    b.textContent = `🔄 Oto: ${state.autoCompact ? "Açık" : "Kapalı"}`;
  }

  function applyWebModeUI(nextMode) {
    state.webMode = nextMode;
    const labels = { auto: "Oto", always: "Hep", off: "Kapalı" };
    const b = el("btn-web-toggle");
    if (!b) return;
    const active = state.webMode !== "off";
    b.classList.toggle("active", active);
    b.setAttribute("aria-pressed", String(active));
    b.textContent = `🌐 Web: ${labels[state.webMode] || "Oto"}`;
  }

  function applyPcModeUI(nextMode) {
    state.pcMode = nextMode;
    const labels = {
      auto: "👻 PC: Arka Plan",
      background: "👻 PC: Hep Arka",
      foreground: "🖥️ PC: Ön Plan",
      off: "🚫 PC: Kapalı",
    };
    const b = el("btn-pc-toggle");
    if (b) {
      const active = state.pcMode !== "off";
      b.classList.toggle("active", active);
      b.setAttribute("aria-pressed", String(active));
      b.textContent = labels[state.pcMode] || labels.auto;
    }
    refreshResearchBar();
  }

  function cyclePcMode() {
    const order = ["auto", "background", "foreground", "off"];
    applyPcModeUI(order[(order.indexOf(state.pcMode) + 1) % order.length]);
  }

  function resizeComposer() {
    const inp = el("chat-input");
    if (!inp) return;
    inp.style.height = "auto";
    inp.style.height = `${Math.min(200, Math.max(52, inp.scrollHeight))}px`;
  }

  function prefillComposer(promptText) {
    const inp = el("chat-input");
    inp.value = promptText;
    resizeComposer();
    inp.focus();
    inp.setSelectionRange(inp.value.length, inp.value.length);
  }

  function triggerFollowupPrompt(promptText) {
    if (state.abortController) return;
    el("chat-input").value = promptText;
    resizeComposer();
    sendMessage();
  }

  function refreshResearchBar() {
    renderResearchLoopBar(state.mode, state.activeSession, {
      pcMode: state.pcMode,
      onCyclePcMode: cyclePcMode,
      onSendPrompt: triggerFollowupPrompt,
      onPrefillPrompt: prefillComposer,
      onOpenDock: (tabName) => {
        if (tabName === "research") renderResearchStatePane(state.activeSession);
        switchDockTab(tabName || "notes", true);
      },
    });
  }

  function applyModeUI(mode, fromUserSwitch = false) {
    state.mode = MODE_CONFIG[mode] ? mode : "assistant";
    const cfg = MODE_CONFIG[state.mode];
    const uiTab = state.mode === "assistant" ? "assistant" : "research";
    document.querySelectorAll(".mode-tab").forEach((b) => {
      b.classList.toggle("active", b.dataset.mode === uiTab);
    });
    el("active-mode-badge").textContent = cfg.label;
    el("empty-heading").textContent = cfg.heading;
    el("empty-desc").textContent = cfg.desc;

    if (fromUserSwitch) {
      if (state.mode === "research") {
        applyThinkingUI(true);
        if (state.webMode === "auto") applyWebModeUI("always");
      } else if (state.mode === "draft") {
        switchDockTab("notes", true);
      } else if (state.mode === "study" && state.activeSession) {
        if (state.activeSession.study_quiz) switchDockTab("quiz", true);
        else if (state.activeSession.study_flashcards) switchDockTab("flashcards", true);
      }
    }
    refreshResearchBar();

    const grid = el("starter-grid");
    grid.innerHTML = "";
    cfg.starters.forEach((s) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "starter-card";
      btn.innerHTML = `<strong>${escapeHtml(s.title)}</strong><span>${escapeHtml(s.sub)}</span>`;
      btn.addEventListener("click", () => prefillComposer(s.prompt));
      grid.appendChild(btn);
    });
  }

  function updateWorkspaceUI(dir) {
    state.workspaceDir = (dir || "").trim();
    el("workspace-input").value = state.workspaceDir;
    if (state.workspaceDir) {
      const parts = state.workspaceDir.split("/").filter(Boolean);
      el("workspace-label").textContent = parts.slice(-2).join("/") || state.workspaceDir;
    } else {
      el("workspace-label").textContent = "Klasör";
    }
  }

  function renderSidebarSessions() {
    const filter = el("session-filter").value.trim().toLowerCase();
    const nav = el("session-list");
    nav.innerHTML = "";
    state.sessions
      .filter((s) => !filter || s.title.toLowerCase().includes(filter))
      .forEach((s) => {
        const row = document.createElement("div");
        row.className = "session-item" + (state.activeSession && state.activeSession.id === s.id ? " active" : "");
        const tags = (s.research_phase ? " 🔬" : "") + (s.compacted_until_msg_id ? " 🗜️" : "");
        row.innerHTML =
          `<span class="session-item-title">${escapeHtml(s.title)}${tags}</span>` +
          `<button type="button" class="session-del-btn" title="Oturumu sil">✕</button>`;
        row.addEventListener("click", (ev) => {
          if (ev.target.closest(".session-del-btn")) return;
          loadSession(s.id).catch((e) => Controls.showToast(`Oturum açılamadı: ${e.message}`, "error"));
        });
        row.querySelector(".session-del-btn").addEventListener("click", async (ev) => {
          ev.stopPropagation();
          if (!window.confirm(`"${s.title}" oturumu kalıcı olarak silinsin mi?`)) return;
          try {
            await fetchJson(`/api/sessions/${s.id}`, { method: "DELETE" });
            await loadSessionsList();
            if (state.activeSession && state.activeSession.id === s.id) {
              if (state.sessions.length > 0) await loadSession(state.sessions[0].id);
              else await createNewSession();
            }
          } catch (err) {
            Controls.showToast(`Silme hatası: ${err.message}`, "error");
          }
        });
        nav.appendChild(row);
      });
  }

  function renderSessionDocs(docs) {
    const wrap = el("session-docs");
    if (!docs || docs.length === 0) {
      wrap.innerHTML = `<div class="empty-hint">Henüz PDF/Word eklenmedi.</div>`;
      return;
    }
    wrap.innerHTML = "";
    docs.forEach((d) => {
      const item = document.createElement("div");
      item.className = "doc-item";
      item.innerHTML = `<span>📄 ${escapeHtml(d.filename)}</span><span class="tabular">~${d.est_tokens} tok</span>`;
      item.title = "Dönüştürülmüş Markdown içeriğini sağ panelde aç";
      item.addEventListener("click", () => {
        openDocInCanvas(d.id).catch((e) => Controls.showToast(`Belge açılamadı: ${e.message}`, "error"));
      });
      wrap.appendChild(item);
    });
  }

  async function openDocInCanvas(docId) {
    const doc = await fetchJson(`/api/docs/${docId}`);
    setCanvasContent(`${doc.filename} (.md)`, doc.markdown, true, { isDocPreview: true });
  }

  function renderPendingAttachments() {
    Controls.renderPendingAttachments(state, openDocInCanvas);
  }

  async function persistCanvas(title, rawMarkdown) {
    if (!state.activeSession) return;
    try {
      await fetchJson(`/api/sessions/${state.activeSession.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ canvas_title: title, canvas_md: rawMarkdown }),
      });
      state.activeSession.canvas_title = title;
      state.activeSession.canvas_md = rawMarkdown;
    } catch (err) {
      Controls.showToast(`Not kaydetme hatası: ${err.message}`, "error");
    }
  }

  async function applyWorkspaceDir(dir) {
    updateWorkspaceUI(dir);
    el("workspace-bar").hidden = true;
    if (state.activeSession) {
      await fetchJson(`/api/sessions/${state.activeSession.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ workspace_dir: state.workspaceDir }),
      });
    }
  }

  function restoreAttachmentsToComposer(attachments) {
    const atts = Array.isArray(attachments) ? attachments : [];
    state.pendingImages = atts.filter((a) => a && a.is_image && a.id);
    state.pendingUploads = atts.filter((a) => a && !a.is_image && a.id);
    renderPendingAttachments();
  }

  let progressTimer = null;
  function persistStudyProgress(progress) {
    if (!state.activeSession) return;
    state.activeSession.study_progress = progress;
    if (progressTimer) clearTimeout(progressTimer);
    const sid = state.activeSession.id;
    progressTimer = setTimeout(() => {
      fetchJson(`/api/sessions/${sid}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ study_progress: progress }),
      }).catch(() => {});
    }, 250);
  }

  async function handleEditUserMessage(msgId, oldContent, oldAttachments = []) {
    if (!state.activeSession || state.abortController) return;
    try {
      await fetchJson(`/api/sessions/${state.activeSession.id}/truncate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ from_msg_id: msgId }),
      });
      await loadSession(state.activeSession.id);
      restoreAttachmentsToComposer(oldAttachments);
      prefillComposer(oldContent || "");
      Controls.showToast("Mesaj ve ekler düzenleme için kutuya alındı", "info");
    } catch (err) {
      Controls.showToast(`Düzenleme hatası: ${err.message}`, "error");
    }
  }

  async function handleRegenerateAssistant(assistantMsgId) {
    if (!state.activeSession || state.abortController) return;
    const msgs = state.activeSession.messages || [];
    const idx = msgs.findIndex((m) => m.id === assistantMsgId);
    if (idx <= 0) return;
    let prevUser = null;
    for (let k = idx - 1; k >= 0; k--) {
      if (msgs[k].role === "user") { prevUser = msgs[k]; break; }
    }
    if (!prevUser) return;
    const savedAtts = Array.isArray(prevUser.attachments) ? prevUser.attachments : [];
    try {
      await fetchJson(`/api/sessions/${state.activeSession.id}/truncate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ from_msg_id: prevUser.id }),
      });
      await loadSession(state.activeSession.id);
      restoreAttachmentsToComposer(savedAtts);
      el("chat-input").value = prevUser.content || "";
      resizeComposer();
      sendMessage();
    } catch (err) {
      Controls.showToast(`Yeniden üretim hatası: ${err.message}`, "error");
    }
  }

  async function loadSessionsList() {
    const data = await fetchJson("/api/sessions");
    state.sessions = data.sessions || [];
    renderSidebarSessions();
  }

  async function loadSession(sessionId) {
    if (state.abortController && state.streamingSessionId && state.streamingSessionId !== sessionId) {
      await stopActiveStream();
    }
    const sess = await fetchJson(`/api/sessions/${sessionId}`);
    state.activeSession = sess;
    state.pendingUploads = [];
    state.pendingImages = [];
    renderPendingAttachments();

    el("active-session-title").textContent = sess.title;
    applyModeUI(sess.mode || "assistant", false);
    applyAutoCompactUI(sess.auto_compact !== 0);
    updateWorkspaceUI(sess.workspace_dir || "");
    renderSessionDocs(sess.documents || []);
    renderCompactionBanner(sess);
    updateContextBadge();

    setCanvasContent(sess.canvas_title || "Çalışma Notu", sess.canvas_md || "", false);
    renderQuizPane(sess.study_quiz, triggerFollowupPrompt, sess.study_progress, persistStudyProgress);
    renderFlashcardsPane(sess.study_flashcards, sess.study_progress, persistStudyProgress);
    renderResearchStatePane(sess);
    refreshResearchBar();

    if (sess.study_quiz && sess.mode === "study") switchDockTab("quiz", true);
    else if (sess.study_flashcards && sess.mode === "study") switchDockTab("flashcards", true);
    else if (sess.research_state_md && sess.mode === "research") switchDockTab("research", true);
    else if (sess.canvas_md) switchDockTab("notes", true);
    else el("canvas-panel").hidden = true;

    const list = el("messages-list");
    list.innerHTML = "";
    const msgs = sess.messages || [];
    el("empty-state").hidden = msgs.length > 0;
    const sb = el("speed-badge");
    sb.hidden = true;

    msgs.forEach((m) => {
      if (m.role === "user") {
        appendUserMessageDom(m.content, m.attachments, m.id, handleEditUserMessage);
      } else if (m.role === "assistant") {
        const dom = createAssistantDom(m, {
          onSaveToCanvas: persistCanvas,
          onRegenerate: handleRegenerateAssistant,
        });
        list.appendChild(dom.row);
        const label = Controls.formatTimingsBadge(m.timings);
        if (label) {
          sb.hidden = false;
          sb.textContent = label;
        }
      }
    });
    renderSidebarSessions();
    scrollToBottom(true);
  }

  async function createNewSession() {
    const sess = await fetchJson("/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title: "Yeni Sohbet", mode: state.mode, workspace_dir: state.workspaceDir }),
    });
    await loadSessionsList();
    await loadSession(sess.id);
    el("chat-input").focus();
  }

  async function triggerManualCompaction() {
    if (!state.activeSession || state.abortController) return;
    const btn = el("btn-compact-now");
    const orig = btn.innerHTML;
    btn.disabled = true;
    btn.innerHTML = `<span>⏳ Sıkıştırılıyor…</span>`;
    try {
      const res = await fetchJson(`/api/sessions/${state.activeSession.id}/compact`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ keep_recent: 4 }),
      });
      if (res.session) {
        state.activeSession = res.session;
        renderCompactionBanner(res.session);
        updateContextBadge(res.active_est_tokens);
        await loadSessionsList();
      }
      if (!res.compacted && res.reason) Controls.showToast(res.reason, "info");
      else if (res.compacted) Controls.showToast("Bağlam sıkıştırıldı", "ok");
    } catch (err) {
      Controls.showToast(`Sıkıştırma hatası: ${err.message}`, "error");
    } finally {
      btn.disabled = false;
      btn.innerHTML = orig;
    }
  }

  async function stopActiveStream() {
    const sid = state.streamingSessionId || (state.activeSession && state.activeSession.id);
    const stopBtn = el("btn-stop");
    if (stopBtn) {
      stopBtn.disabled = true;
      stopBtn.textContent = "⏳ Durduruluyor…";
    }
    if (state.activeAssistantDom) {
      state.activeAssistantDom.markStopped();
    }
    if (sid) {
      fetch(`/api/sessions/${sid}/stop`, { method: "POST" }).catch(() => {});
    } else {
      fetch("/api/chat/stop", { method: "POST" }).catch(() => {});
    }
    if (state.abortController) {
      state.abortController.abort();
    }
  }

  async function sendMessage() {
    const input = el("chat-input");
    const text = input.value.trim();
    if (!text && state.pendingUploads.length === 0 && state.pendingImages.length === 0) return;
    if (state.abortController) return;

    if (!state.activeSession) await createNewSession();
    const promptText =
      text ||
      (state.pendingImages.length > 0
        ? "Eklediğim görseli ayrıntılı analiz et ve gördüklerini özetle."
        : "Eklediğim belgeyi Markdown yapısına göre özetle ve ana noktalarını çıkar.");
    const attachmentsToSend = [...state.pendingUploads];
    const imagesToSend = [...state.pendingImages];
    state.pendingUploads = [];
    state.pendingImages = [];
    renderPendingAttachments();
    input.value = "";
    resizeComposer();

    el("empty-state").hidden = true;
    appendUserMessageDom(promptText, [...imagesToSend, ...attachmentsToSend]);

    const assistantDom = createAssistantDom({}, { onSaveToCanvas: persistCanvas });
    el("messages-list").appendChild(assistantDom.row);
    assistantDom.setPhase("⚡ Bağlam işleniyor…", "prefill");
    scrollToBottom(true);

    const ac = new AbortController();
    const streamSid = state.activeSession.id;
    const isSameView = () => state.activeSession && state.activeSession.id === streamSid;

    state.abortController = ac;
    state.activeAssistantDom = assistantDom;
    state.streamingSessionId = streamSid;

    const stopBtn = el("btn-stop");
    stopBtn.disabled = false;
    stopBtn.textContent = "■ Durdur";
    el("btn-send").hidden = true;
    stopBtn.hidden = false;

    let currentRound = 1;

    try {
      const resp = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: ac.signal,
        body: JSON.stringify({
          session_id: streamSid,
          message: promptText,
          attachment_ids: attachmentsToSend.map((d) => d.id),
          image_ids: imagesToSend.map((im) => im.id),
          mode: state.mode,
          enable_web: state.webMode !== "off",
          web_mode: state.webMode,
          pc_mode: state.pcMode,
          enable_thinking: state.enableThinking,
          workspace_dir: state.workspaceDir,
          temperature: Controls ? Controls.getTemperature() : 0.6,
        }),
      });

      if (!resp.ok || !resp.body) throw new Error(await resp.text());

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
        const frames = buffer.split("\n\n");
        buffer = frames.pop() || "";

        for (const frame of frames) {
          let evName = "message";
          let dataRaw = "";
          for (const ln of frame.split("\n")) {
            if (ln.startsWith("event: ")) evName = ln.slice(7).trim();
            else if (ln.startsWith("data: ")) dataRaw += ln.slice(6);
          }
          if (!dataRaw) continue;
          let payload;
          try {
            payload = JSON.parse(dataRaw);
          } catch (_) {
            continue;
          }

          if (evName === "session_meta") {
            if (isSameView()) {
              el("active-session-title").textContent = payload.title;
              state.activeSession.title = payload.title;
            }
            loadSessionsList().catch(() => {});
            continue;
          }
          if (!isSameView()) continue;

          if (evName === "round_start") {
            currentRound = payload.round || currentRound + 1;
          } else if (evName === "phase") {
            assistantDom.setPhase(payload.label || "Çalışıyor…", payload.phase || "working");
            scrollToBottom();
          } else if (evName === "compaction_notice") {
            state.activeSession.compacted_until_msg_id = payload.compacted_until_msg_id;
            state.activeSession.compacted_summary = payload.compacted_summary;
            renderCompactionBanner(state.activeSession);
            updateContextBadge();
          } else if (evName === "reasoning_delta") {
            assistantDom.appendReasoningDelta(payload.round || currentRound, payload.text || "");
            scrollToBottom();
          } else if (evName === "content_delta") {
            assistantDom.appendContentDelta(payload.round || currentRound, payload.text || "");
            scrollToBottom();
          } else if (evName === "round_content_replace") {
            assistantDom.replaceRoundContent(payload.round || currentRound, payload.text || "");
            scrollToBottom();
          } else if (evName === "tool_start") {
            assistantDom.appendToolStart(payload);
            scrollToBottom();
          } else if (evName === "tool_end") {
            assistantDom.updateToolEnd(payload);
          } else if (evName === "pc_screenshot") {
            assistantDom.appendScreenshot(payload);
            scrollToBottom();
          } else if (evName === "permission_request") {
            assistantDom.setPhase("⚠️ Kullanıcı onayı bekleniyor…", "permission");
            renderPermissionCard(assistantDom.permContainer, payload, fetchJson, scrollToBottom);
          } else if (evName === "citations") {
            renderCitationsInto(assistantDom.citationsRow, payload.items || []);
          } else if (evName === "canvas_update") {
            state.activeSession.canvas_title = payload.title;
            state.activeSession.canvas_md = payload.markdown;
            setCanvasContent(payload.title, payload.markdown, true);
            refreshResearchBar();
          } else if (evName === "study_quiz") {
            state.activeSession.study_quiz = payload;
            el("canvas-title-input").value = payload.title || "İnteraktif Test";
            renderQuizPane(payload, triggerFollowupPrompt, null, persistStudyProgress);
            refreshResearchBar();
            switchDockTab("quiz", true);
          } else if (evName === "study_flashcards") {
            state.activeSession.study_flashcards = payload;
            el("canvas-title-input").value = payload.title || "Bilgi Kartları";
            renderFlashcardsPane(payload, null, persistStudyProgress);
            refreshResearchBar();
            switchDockTab("flashcards", true);
          } else if (evName === "slot_status") {
            const slotEl = el("slot-badge");
            if (slotEl && Controls && Controls.formatSlotBadge) {
              const lbl = Controls.formatSlotBadge(payload);
              slotEl.hidden = !lbl;
              if (lbl) slotEl.textContent = lbl;
            }
          } else if (evName === "research_state") {
            state.activeSession.research_state_md = payload.markdown;
            state.activeSession.research_phase = payload.phase;
            state.activeSession.research_state_path = payload.path;
            renderResearchStatePane(state.activeSession);
            refreshResearchBar();
            switchDockTab("research", true);
          } else if (evName === "grounding_audit") {
            renderGroundingBadge(assistantDom.groundingRow, payload);
          } else if (evName === "timings") {
            const label = Controls.formatTimingsBadge(payload);
            if (label) {
              const sb = el("speed-badge");
              sb.hidden = false;
              sb.textContent = label;
            }
          } else if (evName === "stopped") {
            assistantDom.markStopped();
          } else if (evName === "done") {
            assistantDom.clearPhase();
            if (payload.active_est_tokens) updateContextBadge(payload.active_est_tokens);
          } else if (evName === "error") {
            assistantDom.appendError(payload.message);
          }
        }
      }
    } catch (err) {
      if (err.name === "AbortError") {
        assistantDom.markStopped();
      } else {
        assistantDom.appendError(`Bağlantı hatası: ${err.message}`);
      }
    } finally {
      assistantDom.clearPhase();
      state.abortController = null;
      state.activeAssistantDom = null;
      state.streamingSessionId = null;
      stopBtn.disabled = false;
      stopBtn.textContent = "■ Durdur";
      stopBtn.hidden = true;
      el("btn-send").hidden = false;
      loadSessionsList().catch(() => {});
    }
  }

  function safeGetTheme() {
    try { return localStorage.getItem("argus_theme") || "dark"; } catch (_) { return "dark"; }
  }
  function safeSetTheme(val) {
    try { localStorage.setItem("argus_theme", val); } catch (_) {}
  }

  let studioBooted = false;
  async function bootStudio() {
    if (studioBooted) return;
    studioBooted = true;
    document.documentElement.setAttribute("data-theme", safeGetTheme());

    el("btn-theme").addEventListener("click", () => {
      const next = document.documentElement.getAttribute("data-theme") === "dark" ? "paper" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      safeSetTheme(next);
    });

    el("btn-toggle-sidebar").addEventListener("click", () => {
      el("sidebar").classList.toggle("collapsed");
    });

    el("btn-new-chat").addEventListener("click", () => {
      createNewSession().catch((e) => Controls.showToast(e.message, "error"));
    });
    el("active-session-title").title = "Yeniden adlandırmak için çift tıkla (boş bırakırsan yapay zeka adlandırır)";
    el("active-session-title").addEventListener("dblclick", async () => {
      if (!state.activeSession || state.abortController) return;
      const next = window.prompt("Sohbet başlığı (yapay zekanın otomatik isimlendirmesi için boş bırakın):", state.activeSession.title || "");
      if (next === null) return;
      try {
        const updated = await fetchJson(`/api/sessions/${state.activeSession.id}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ title: next }),
        });
        state.activeSession.title = updated.title;
        el("active-session-title").textContent = updated.title;
        loadSessionsList().catch(() => {});
      } catch (err) {
        Controls.showToast(err.message, "error");
      }
    });
    el("btn-compact-now").addEventListener("click", triggerManualCompaction);
    el("session-filter").addEventListener("input", renderSidebarSessions);

    document.querySelectorAll(".mode-tab").forEach((btn) => {
      btn.addEventListener("click", async () => {
        applyModeUI(btn.dataset.mode, true);
        if (state.activeSession) {
          try {
            await fetchJson(`/api/sessions/${state.activeSession.id}`, {
              method: "PATCH",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ mode: state.mode }),
            });
          } catch (_) {}
        }
      });
    });

    el("btn-workspace").addEventListener("click", () => {
      el("workspace-bar").hidden = !el("workspace-bar").hidden;
      if (!el("workspace-bar").hidden) el("workspace-input").focus();
    });
    el("btn-save-workspace").addEventListener("click", () => {
      applyWorkspaceDir(el("workspace-input").value).catch((err) => Controls.showToast(err.message, "error"));
    });
    el("btn-clear-workspace").addEventListener("click", () => {
      applyWorkspaceDir("").catch((err) => Controls.showToast(err.message, "error"));
    });

    Controls.wireUploadAndDrop({
      state,
      fetchJson,
      ensureSession: createNewSession,
      renderSessionDocs,
      openDocInCanvas,
    });

    el("btn-web-toggle").addEventListener("click", () => {
      const order = ["auto", "always", "off"];
      applyWebModeUI(order[(order.indexOf(state.webMode) + 1) % order.length]);
    });
    el("btn-pc-toggle").addEventListener("click", cyclePcMode);
    el("btn-autocompact-toggle").addEventListener("click", async () => {
      applyAutoCompactUI(!state.autoCompact);
      if (state.activeSession) {
        try {
          state.activeSession = await fetchJson(`/api/sessions/${state.activeSession.id}`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ auto_compact: state.autoCompact }),
          });
        } catch (_) {}
      }
    });
    el("btn-think-toggle").addEventListener("click", () => applyThinkingUI(!state.enableThinking));

    el("btn-send").addEventListener("click", sendMessage);
    el("btn-stop").addEventListener("click", stopActiveStream);
    el("chat-input").addEventListener("input", resizeComposer);
    el("chat-input").addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" && !ev.shiftKey) {
        ev.preventDefault();
        sendMessage();
      } else if (ev.key === "Escape" && state.abortController) {
        ev.preventDefault();
        stopActiveStream();
      }
    });
    window.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && state.abortController) stopActiveStream();
    });

    wireCanvasEvents(() => state.activeSession, fetchJson);
    if (Controls && Controls.wireControls) {
      Controls.wireControls(fetchJson, async () => {
        await refreshStatus();
      });
    }

    document.body.addEventListener("click", (ev) => {
      const copyBtn = ev.target.closest(".code-copy-btn");
      if (!copyBtn) return;
      safeCopy(decodeURIComponent(copyBtn.dataset.copy || ""), () => {
        copyBtn.textContent = "✓";
        setTimeout(() => { copyBtn.textContent = "Kopyala"; }, 1200);
      });
    });

    applyPcModeUI("auto");
    applyModeUI("assistant", false);
    await refreshStatus();
    setInterval(() => {
      if (!document.hidden) refreshStatus();
    }, 8000);
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) refreshStatus();
    });
    try {
      await loadSessionsList();
      const reqSid = new URLSearchParams(window.location.search).get("session");
      if (reqSid && state.sessions.some((s) => s.id === reqSid)) {
        await loadSession(reqSid);
      } else if (state.sessions.length > 0) {
        await loadSession(state.sessions[0].id);
      } else {
        await createNewSession();
      }
    } catch (err) {
      el("model-subtitle").textContent = `Oturum hatası: ${err.message}`;
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", bootStudio);
  } else {
    bootStudio();
  }
})();
