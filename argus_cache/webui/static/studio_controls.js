(() => {
  "use strict";

  const el = (id) => document.getElementById(id);

  let selectedModelPath = "";
  let selectedCtx = 65536;
  let temperature = 0.6;
  let modelsCache = [];

  function loadStoredTemperature() {
    try {
      const v = Number(localStorage.getItem("argus_temperature"));
      if (!Number.isNaN(v) && v >= 0 && v <= 1.5) temperature = Math.round(v * 10) / 10;
    } catch (_) {}
    updateTempUI();
  }

  function setTemperature(val) {
    const num = Math.max(0, Math.min(1.5, Math.round(Number(val) * 10) / 10));
    temperature = Number.isNaN(num) ? 0.6 : num;
    try { localStorage.setItem("argus_temperature", String(temperature)); } catch (_) {}
    updateTempUI();
  }

  function updateTempUI() {
    const badge = el("btn-temp-pill");
    if (badge) badge.textContent = `🌡️ ${temperature.toFixed(1)}`;
    const slider = el("model-temp-slider");
    const valEl = el("model-temp-val");
    if (slider) slider.value = String(temperature);
    if (valEl) valEl.textContent = temperature.toFixed(1);
  }

  function showToast(message, kind = "info") {
    const stack = el("toast-stack");
    if (!stack) return;
    const item = document.createElement("div");
    item.className = `toast-item toast-${kind}`;
    item.textContent = message;
    stack.appendChild(item);
    setTimeout(() => {
      item.classList.add("toast-out");
      setTimeout(() => item.remove(), 220);
    }, 3200);
  }

  function updateHardwareMeters(statusData, onSelectWorkspace) {
    const wrap = el("hw-telemetry-mini");
    if (!statusData) return;
    const engBadge = el("sidebar-engine-badge");
    if (engBadge) {
      const eng = statusData.engine || {};
      if (eng.label) {
        engBadge.textContent = eng.libargus_active ? `⚡ ${eng.label}` : eng.label;
        engBadge.title = eng.binary || eng.label;
        engBadge.hidden = false;
      } else {
        engBadge.hidden = true;
      }
    }
    const bmWrap = el("workspace-bookmarks");
    if (bmWrap && Array.isArray(statusData.workspace_bookmarks)) {
      bmWrap.innerHTML = "";
      statusData.workspace_bookmarks.forEach((bm) => {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "workspace-bookmark-chip";
        chip.textContent = `📁 ${bm.label}`;
        chip.title = bm.path;
        chip.addEventListener("click", () => {
          if (typeof onSelectWorkspace === "function") onSelectWorkspace(bm.path);
        });
        bmWrap.appendChild(chip);
      });
      bmWrap.hidden = statusData.workspace_bookmarks.length === 0;
    }
    if (!wrap) return;
    const vram = statusData.vram || {};
    const ram = statusData.ram || {};
    const slot = statusData.slot_cache || {};
    const parts = [];
    if (vram.total_mib) {
      const pct = Math.min(100, Math.round((vram.used_mib / vram.total_mib) * 100));
      const usedG = (vram.used_mib / 1024).toFixed(1);
      const totG = (vram.total_mib / 1024).toFixed(1);
      parts.push(
        `<div class="hw-meter"><div class="hw-meter-row"><span>VRAM</span><span class="tabular">${usedG}/${totG} GB</span></div>` +
        `<div class="hw-bar"><div class="hw-bar-fill${pct > 90 ? " warn" : ""}" style="width:${pct}%"></div></div></div>`
      );
    }
    if (ram.total_gib) {
      const pct = Math.min(100, Math.round((ram.used_gib / ram.total_gib) * 100));
      parts.push(
        `<div class="hw-meter"><div class="hw-meter-row"><span>RAM</span><span class="tabular">${ram.used_gib}/${ram.total_gib} GB</span></div>` +
        `<div class="hw-bar"><div class="hw-bar-fill" style="width:${pct}%"></div></div></div>`
      );
    }
    if (slot.saved_files > 0) {
      parts.push(
        `<div class="hw-meter"><div class="hw-meter-row"><span>KV Slot</span><span class="tabular">${slot.saved_files} dosya · ${slot.total_mib} MiB</span></div></div>`
      );
    }
    const at = statusData.argus_telemetry || {};
    if (at.enabled) {
      const bits = [];
      if (at.ram_total_layers > 0) {
        bits.push(`RAM ${at.ram_pinned_layers}/${at.ram_total_layers}L${at.ram_loop_prioritized ? "★" : ""}`);
      }
      if (at.kv_total_cells > 0) {
        bits.push(`KV ${at.kv_mirror_cells}/${at.kv_total_cells}`);
      }
      if (at.p3_calls > 0) {
        bits.push(`P3:${at.p3_calls}`);
      }
      if (bits.length) {
        parts.push(
          `<div class="hw-meter"><div class="hw-meter-row"><span>libargus</span><span class="tabular">${bits.join(" · ")}</span></div></div>`
        );
      }
    }
    wrap.innerHTML = parts.join("");
    wrap.hidden = parts.length === 0;
  }

  function formatSlotBadge(ev) {
    if (!ev || !ev.status) return "";
    const sec = ev.ms ? ` (${(ev.ms / 1000).toFixed(2)}s)` : "";
    if (ev.status === "hot") return "🔥 KV Sıcak";
    if (ev.status === "session_restored") return `⚡ Slot Hazır${sec}`;
    if (ev.status === "base_restored") return `⚡ Önek Hazır${sec}`;
    if (ev.status === "saved") return `💾 Slot Kaydedildi${sec}`;
    if (ev.status === "cold") return "❄️ KV Soğuk";
    return "";
  }

  async function openModelModal(fetchJson, onSwitched) {
    const modal = el("modal-models");
    const list = el("models-list");
    const statusLine = el("model-switch-status");
    if (!modal || !list) return;
    modal.hidden = false;
    statusLine.textContent = "";
    list.innerHTML = `<div class="empty-hint">Yerel GGUF modelleri taranıyor…</div>`;
    updateTempUI();

    try {
      const data = await fetchJson("/api/models");
      modelsCache = data.models || [];
      const activeEntry = modelsCache.find((m) => m.active) || modelsCache[0];
      selectedModelPath = activeEntry ? activeEntry.path : "";
      if (data.context_length) selectedCtx = Number(data.context_length);

      const visionChk = el("chk-model-vision");
      if (visionChk) {
        visionChk.disabled = activeEntry ? !activeEntry.has_vision : false;
        visionChk.checked = activeEntry ? Boolean(activeEntry.has_vision) : Boolean(data.vision_enabled);
      }
      renderModelCards();
      syncCtxButtons();
    } catch (err) {
      list.innerHTML = `<div class="empty-hint">Model listesi okunamadı: ${window.ArgusMarkdown.escapeHtml(err.message)}</div>`;
    }

    const applyBtn = el("btn-apply-model");
    if (applyBtn) {
      applyBtn.onclick = async () => {
        if (!selectedModelPath) return;
        const enableVision = Boolean(el("chk-model-vision") && el("chk-model-vision").checked);
        applyBtn.disabled = true;
        applyBtn.textContent = "⏳ Motor yeniden başlatılıyor…";
        statusLine.textContent = "Model VRAM'e yükleniyor, lütfen bekleyin (10–35 sn)…";
        try {
          const res = await fetchJson("/api/models/switch", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              model_path: selectedModelPath,
              enable_vision: enableVision,
              num_ctx: selectedCtx,
            }),
          });
          if (res.ok) {
            showToast(`Model aktif: ${res.model_name}${res.vision_enabled ? " · 👁️ Vision Açık" : ""}`, "ok");
            modal.hidden = true;
            if (typeof onSwitched === "function") await onSwitched(res);
          } else {
            statusLine.textContent = res.error || "Model yüklenemedi.";
            showToast(res.error || "Model değiştirilemedi", "error");
          }
        } catch (err) {
          statusLine.textContent = `Hata: ${err.message}`;
          showToast(`Model değiştirme hatası: ${err.message}`, "error");
        } finally {
          applyBtn.disabled = false;
          applyBtn.textContent = "Modeli Yükle & Değiştir";
        }
      };
    }
  }

  function renderModelCards() {
    const list = el("models-list");
    const { escapeHtml } = window.ArgusMarkdown;
    if (!list) return;
    if (!modelsCache.length) {
      list.innerHTML = `<div class="empty-hint">scratch/models veya ~/models altında GGUF dosyası bulunamadı.</div>`;
      return;
    }
    list.innerHTML = "";
    modelsCache.forEach((m) => {
      const card = document.createElement("button");
      card.type = "button";
      card.className = "model-card" + (m.path === selectedModelPath ? " selected" : "") + (m.active ? " is-live" : "");
      const mmName = m.mmproj ? m.mmproj.split("/").pop() : "";
      const visionBadge = m.has_vision
        ? `<span class="badge-vision" title="${escapeHtml(mmName)}">👁️ Vision</span>`
        : `<span class="badge-text-only">Metin</span>`;
      const activeBadge = m.active ? `<span class="badge-live">● AKTİF</span>` : "";
      const engineBadge = `<span class="badge-engine">${escapeHtml(m.engine || "ARGUS")}</span>`;
      card.innerHTML =
        `<div class="model-card-top">` +
        `<strong class="model-card-name">${escapeHtml(m.name)}</strong>` +
        `<span class="meta-pill tabular">${escapeHtml(String(m.size_gib))} GB</span>` +
        `</div>` +
        `<div class="model-card-meta">${activeBadge}${visionBadge}${engineBadge}<span class="model-card-path">${escapeHtml(m.architecture || "")}</span></div>`;
      card.addEventListener("click", () => {
        selectedModelPath = m.path;
        const vChk = el("chk-model-vision");
        if (vChk) {
          vChk.disabled = !m.has_vision;
          vChk.checked = Boolean(m.has_vision);
        }
        renderModelCards();
      });
      list.appendChild(card);
    });
  }

  function syncCtxButtons() {
    document.querySelectorAll(".ctx-opt-btn").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.ctx) === selectedCtx);
    });
  }

  async function openMemoryModal(fetchJson) {
    const modal = el("modal-memory");
    const ta = el("memory-textarea");
    const pathEl = el("memory-path-label");
    if (!modal || !ta) return;
    modal.hidden = false;
    ta.value = "Yükleniyor…";
    try {
      const data = await fetchJson("/api/memory");
      ta.value = data.markdown || "";
      if (pathEl) pathEl.textContent = data.path || "~/.argus_runtime/studio/memory.md";
    } catch (err) {
      ta.value = "";
      showToast(`Hafıza okunamadı: ${err.message}`, "error");
    }

    const saveBtn = el("btn-save-memory");
    if (saveBtn) {
      saveBtn.onclick = async () => {
        saveBtn.disabled = true;
        try {
          await fetchJson("/api/memory", {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ markdown: ta.value }),
          });
          showToast("Kalıcı PC & Kullanıcı hafızası kaydedildi", "ok");
          modal.hidden = true;
        } catch (err) {
          showToast(`Kaydetme hatası: ${err.message}`, "error");
        } finally {
          saveBtn.disabled = false;
        }
      };
    }
  }

  function wireControls(fetchJson, onSwitched) {
    loadStoredTemperature();

    document.querySelectorAll(".modal-close-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.closest(".studio-modal");
        if (target) target.hidden = true;
      });
    });
    document.querySelectorAll(".studio-modal").forEach((modal) => {
      modal.addEventListener("click", (ev) => {
        if (ev.target === modal) modal.hidden = true;
      });
    });
    window.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape") {
        document.querySelectorAll(".studio-modal").forEach((m) => { if (!m.hidden) m.hidden = true; });
      }
    });

    document.querySelectorAll(".ctx-opt-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        selectedCtx = Number(btn.dataset.ctx) || 65536;
        syncCtxButtons();
      });
    });

    const slider = el("model-temp-slider");
    if (slider) {
      slider.addEventListener("input", () => setTemperature(slider.value));
    }

    const modelBtn = el("btn-model-switcher");
    if (modelBtn) {
      modelBtn.addEventListener("click", () => openModelModal(fetchJson, onSwitched));
    }
    const tempPill = el("btn-temp-pill");
    if (tempPill) {
      tempPill.addEventListener("click", () => openModelModal(fetchJson, onSwitched));
    }
    const memBtn = el("btn-memory");
    if (memBtn) {
      memBtn.addEventListener("click", () => openMemoryModal(fetchJson));
    }
  }

  function formatTimingsBadge(t) {
    if (!t || !t.decode_tps) return "";
    const parts = [`⚡ ${t.decode_tps} tok/s`];
    if (t.prefill_tps) parts.push(`pp ${t.prefill_tps}/s`);
    const totalPrompt = (t.cache_n || 0) + (t.prompt_n || 0);
    if (totalPrompt > 0 && t.cache_n > 0) {
      parts.push(`cache %${Math.round((t.cache_n / totalPrompt) * 100)}`);
    }
    return parts.join(" · ");
  }

  function renderPendingAttachments(state, openDocInCanvas) {
    const box = el("pending-attachments");
    const { escapeHtml } = window.ArgusMarkdown;
    if (!box) return;
    const total = state.pendingUploads.length + state.pendingImages.length;
    if (total === 0) {
      box.hidden = true;
      box.innerHTML = "";
      return;
    }
    box.hidden = false;
    box.innerHTML = "";

    state.pendingImages.forEach((img, idx) => {
      const chip = document.createElement("div");
      chip.className = "attach-img-chip";
      chip.innerHTML =
        `<img src="${escapeHtml(img.url)}" alt="${escapeHtml(img.filename)}" />` +
        `<span class="attach-img-name">${escapeHtml(img.filename)}</span>` +
        `<button type="button" class="remove-btn" title="Görseli kaldır">✕</button>`;
      chip.querySelector(".remove-btn").addEventListener("click", () => {
        state.pendingImages.splice(idx, 1);
        renderPendingAttachments(state, openDocInCanvas);
      });
      box.appendChild(chip);
    });

    state.pendingUploads.forEach((doc, idx) => {
      const chip = document.createElement("div");
      chip.className = "attach-chip";
      chip.innerHTML =
        `<span>📄 <strong>${escapeHtml(doc.filename)}</strong> → .md (${doc.page_count} blm · ~${doc.est_tokens} tok)</span>` +
        `<button type="button" class="inspect-btn" title="Markdown önizle">👁</button>` +
        `<button type="button" class="remove-btn" title="Kaldır">✕</button>`;
      chip.querySelector(".inspect-btn").addEventListener("click", () => {
        openDocInCanvas(doc.id).catch((e) => showToast(e.message, "error"));
      });
      chip.querySelector(".remove-btn").addEventListener("click", () => {
        state.pendingUploads.splice(idx, 1);
        renderPendingAttachments(state, openDocInCanvas);
      });
      box.appendChild(chip);
    });
  }

  function wireUploadAndDrop({ state, fetchJson, ensureSession, renderSessionDocs, openDocInCanvas }) {
    const IMAGE_EXT_RE = /\.(png|jpe?g|webp|gif|bmp)$/i;

    async function handleFilesUpload(fileList) {
      if (!fileList || fileList.length === 0) return;
      if (!state.activeSession) await ensureSession();
      const attachBtn = el("btn-attach");
      const origLabel = attachBtn.textContent;
      attachBtn.textContent = "⏳ Yükleniyor…";
      attachBtn.disabled = true;

      let uploadedDoc = false;
      try {
        for (const file of Array.from(fileList)) {
          const isImg = (file.type && file.type.startsWith("image/")) || IMAGE_EXT_RE.test(file.name || "");
          const fd = new FormData();
          fd.append("session_id", state.activeSession.id);
          fd.append("file", file, file.name || (isImg ? "ekran-goruntusu.png" : "belge.txt"));
          if (isImg) {
            const savedImg = await fetchJson("/api/upload-image", { method: "POST", body: fd });
            state.pendingImages.push(savedImg);
            if (!state.visionEnabled) {
              showToast("Görsel eklendi (aktif modelde Vision kapalıysa Model Değiştir'den açın)", "info");
            }
          } else {
            const savedDoc = await fetchJson("/api/upload", { method: "POST", body: fd });
            state.pendingUploads.push(savedDoc);
            uploadedDoc = true;
          }
        }
        renderPendingAttachments(state, openDocInCanvas);
        if (uploadedDoc) {
          const refreshed = await fetchJson(`/api/sessions/${state.activeSession.id}`);
          renderSessionDocs(refreshed.documents || []);
        }
      } catch (err) {
        showToast(`Yükleme hatası: ${err.message}`, "error");
      } finally {
        attachBtn.textContent = origLabel;
        attachBtn.disabled = false;
        el("file-input").value = "";
        if (el("image-input")) el("image-input").value = "";
      }
    }

    el("btn-attach").addEventListener("click", () => el("file-input").click());
    el("file-input").addEventListener("change", (ev) => handleFilesUpload(ev.target.files));
    if (el("btn-attach-image") && el("image-input")) {
      el("btn-attach-image").addEventListener("click", () => el("image-input").click());
      el("image-input").addEventListener("change", (ev) => handleFilesUpload(ev.target.files));
    }

    el("chat-input").addEventListener("paste", (ev) => {
      const items = ev.clipboardData && ev.clipboardData.items;
      if (!items) return;
      const imgFiles = [];
      for (const it of Array.from(items)) {
        if (it.kind === "file" && it.type && it.type.startsWith("image/")) {
          const f = it.getAsFile();
          if (f) imgFiles.push(f);
        }
      }
      if (imgFiles.length > 0) {
        ev.preventDefault();
        handleFilesUpload(imgFiles);
      }
    });

    let dragDepth = 0;
    window.addEventListener("dragenter", (ev) => {
      if (ev.dataTransfer && Array.from(ev.dataTransfer.types).includes("Files")) {
        dragDepth++;
        el("drop-overlay").hidden = false;
      }
    });
    window.addEventListener("dragleave", () => {
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0) el("drop-overlay").hidden = true;
    });
    window.addEventListener("dragover", (ev) => ev.preventDefault());
    window.addEventListener("drop", (ev) => {
      ev.preventDefault();
      dragDepth = 0;
      el("drop-overlay").hidden = true;
      if (ev.dataTransfer && ev.dataTransfer.files.length) {
        handleFilesUpload(ev.dataTransfer.files);
      }
    });

    return { handleFilesUpload };
  }

  window.ArgusControls = {
    wireControls,
    wireUploadAndDrop,
    renderPendingAttachments,
    formatTimingsBadge,
    formatSlotBadge,
    openModelModal,
    openMemoryModal,
    updateHardwareMeters,
    showToast,
    getTemperature: () => temperature,
    setTemperature,
  };
})();
