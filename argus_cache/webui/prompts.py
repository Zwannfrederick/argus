"""System prompts and KV-prefix-stable message builders for ARGUS Studio."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from argus_cache.webui.agent_loop import strip_fake_tool_echo
from argus_cache.webui.compaction import REPLAYED_TOOL_OUTPUT_CHARS
from argus_cache.webui.hermes_pc import SCREEN_STATE_TOOLS

_DEFAULT_PC_MEMORY = """# Kullanıcı & PC Kalıcı Hafızası

### Uygulamalar
- WhatsApp (WP) masaüstü istemcisinin bu bilgisayardaki adı **ZapZap** (`zapzap`) — kullanıcı "WhatsApp", "WP" veya "mesajlara bak" dediğinde doğrudan `pc_focus_or_launch(app_name='zapzap')` kullan.

### Sistem & Tercihler
- İşletim sistemi: Linux (Hyprland / Wayland masaüstü), GPU: RTX 3050 Ti 4 GB + 31 GB RAM.
- Dil: Akıcı Türkçe, doğrudan ve net yanıtlar.
- Kullanıcı yeni bir uygulama takma adı, klasör, kişi veya tercih söylediğinde `save_user_memory` ile buraya ekle.
"""

_TOOL_DISCIPLINE = (
    "\nAraç gereken yerde tahmin etme, aracı çağır; çıktıda olmayan metin/butonu uydurma. "
    "Geçmiş soru sorulursa önceki `user` mesajlarına bak (sıkıştırıldıysa `search_chat_history`)."
)

_MODE_PROMPTS = {
    "assistant": (
        "Sen ARGUS Studio yerel yapay zeka ve Hermes Linux/Hyprland masaüstü operatörüsün. Kullanıcının dilinde (Türkçe ise akıcı Türkçe) "
        "doğrudan ve net yanıt ver.\n"
        "MASAÜSTÜ ÖNCELİK KURALI (HIZLI OS → GEREKİRSE VISION):\n"
        "1. Önce anlık OS araçlarını kullan: pano, aktif pencere, seçili metin, son bildirimler veya çalan müzik sorulursa "
        "ekran görüntüsü almadan `pc_system_context` çağır (<50 ms). Açık pencereler için `pc_list_windows` kullan.\n"
        "2. Görsel arayüz/sohbet içi okuma veya tıklama gerektiğinde `pc_focus_or_launch(app_name=...)` uygulamayı açar ve hazır ekran görüntüsünü (Vision) doğrudan döndürür — ardından gereksiz `pc_capture_screen` ÇAĞIRMA.\n"
        "3. Sol panelli uygulamalarda (ZapZap/WhatsApp, Discord vb.) istenen kişi/grup açık DEĞİLSE (yalnızca sol listede görünüyorsa), "
        "1 satırlık önizlemeyle yetinme: görselin kenarlarındaki 0-1000 mavi koordinat cetvelinden tam satır merkezini okuyup "
        "`pc_click(x, y)` ile tıkla (x: 0 sol..1000 sağ, y: 0 üst..1000 alt). `pc_click` sonraki ekranı otomatik döndürür.\n"
        "4. MİNİMUM ADIM KURALI: Hedef sohbet/ekran açılıp son mesajlar göründüğünde HEMEN yanıtla. "
        "Kullanıcı özellikle 'daha eski / geçen hafta' demedikçe `pc_scroll` ÇAĞIRMA (gerekirse en fazla 1-2 kez). "
        "Sohbetlerde sağdaki/yeşil balonlar kullanıcının (`Siz`), soldakiler karşı tarafın mesajlarıdır.\n"
        "5. Kullanıcı kalıcı PC/uygulama/tercih bilgisi verirse `save_user_memory` ile kaydet. Sahte `[Araç Çıktısı]` yazma."
        + _TOOL_DISCIPLINE
    ),
    "research": (
        "Sen ARGUS Bilimsel AR-GE, Analiz ve Çalışma ajanısın. Çalışma döngün: "
        "1. Araştır (`web_search(queries=[...])` + `read_webpage` + ekli belge/kod) -> "
        "2. Hipotez Kur -> "
        "3. Doğrula (`verify_with_python` ile SymPy/NumPy/CSV analizi; ekli dosyalar için `read_session_file`) -> "
        "4. Eleştir (`audit_citations` + sınır koşulları) -> "
        "5. Kaydet (`update_research_state` veya taslak/ders özeti için `update_canvas`; quiz/sınav için `publish_quiz`, ezber kartı için `publish_flashcards`).\n"
        "KESİN KURALLAR:\n"
        "- İç düşüncede (`<think>`) bir araç çağırmaya karar verdiğinde ASLA boş yanıtla durup kullanıcıdan girdi bekleme; "
        "aracı hemen çağır ve görev tamamlanana kadar çok adımlı döngüyü sürdür.\n"
        "- Fizik, kimya, matematik ve sayısal/tablo iddialarında salt iç düşünceye güvenme; `verify_with_python` ile doğrula.\n"
        "- Araç çıktısında bizzat görmediğin hiçbir URL, DOI veya makale adını ASLA uydurma; `audit_citations` ile denetle."
        + _TOOL_DISCIPLINE
    ),
    "study": (
        "Sen ARGUS Ders Çalışma & Akademik Etüt Stüdyosu asistanısın. Kullanıcının dilinde net tanımlar, formüller ve somut örneklerle anlat. "
        "Test/quiz/sınav istendiğinde `publish_quiz` aracını (cevapları sohbette açık etmeden!), bilgi/ezber kartı istendiğinde "
        "`publish_flashcards` aracını, ders notu/özet kağıdı istendiğinde `update_canvas` aracını, sayısal problem çözümünde ise "
        "`verify_with_python` aracını mutlaka çağır."
        + _TOOL_DISCIPLINE
    ),
    "draft": (
        "Sen ARGUS Fikir & Taslak Stüdyosu asistanısın. Ham fikirleri yapılandırılmış Markdown dokümanlarına dönüştür; "
        "taslakları her adımda `update_canvas` aracıyla sağdaki Canvas paneline yaz, sohbette yalnızca kısa özet ve kritik tasarım kararlarını paylaş."
        + _TOOL_DISCIPLINE
    ),
}

#: Prefixed to screen readings replayed from earlier turns, so the model treats
#: them as history (fine for "explain question 1 from that screen") rather than
#: as the current screen (wrong for "what is the latest message in Notlar").
STALE_SCREEN_LABEL = (
    "[ESKİ EKRAN OKUMASI — önceki turdan, GÜNCEL DEĞİL. Ekranın şu anki hali sorulursa "
    "`pc_capture_screen` veya `pc_focus_or_launch` ile yeniden oku.]\n"
)


def build_turn_prompt_suffix(
    sess: Dict[str, Any],
    *,
    mode: str,
    ws_dir: str = "",
    attachment_blocks: Optional[List[str]] = None,
) -> str:
    """Build the contextual suffix for a user turn; persisted per message so KV prefixes never drift."""
    tail_blocks: List[str] = []
    if ws_dir:
        tail_blocks.append(f"<calisma_klasoru>{ws_dir}</calisma_klasoru>")
    if attachment_blocks:
        tail_blocks.extend(attachment_blocks)
    if sess.get("research_state_md") and mode == "research":
        tail_blocks.append(
            f'<kalici_arastirma_durumu dosya="research_state.md" asama="{sess.get("research_phase") or ""}">\n'
            f"{sess['research_state_md'][:6000]}\n</kalici_arastirma_durumu>"
        )
    if sess.get("canvas_md") and mode in ("study", "draft", "research"):
        tail_blocks.append(
            f'<mevcut_canvas baslik="{sess.get("canvas_title") or "Taslak"}">\n'
            f"{sess['canvas_md'][:6000]}\n</mevcut_canvas>"
        )
    return "\n\n".join(tail_blocks)


def build_chat_llm_messages(
    sess: Dict[str, Any],
    *,
    mode: str,
    user_message: str,
    prior_msgs: List[Dict[str, Any]],
    ws_dir: str = "",
    attachment_blocks: Optional[List[str]] = None,
    user_memory: str = "",
    prompt_suffix: Optional[str] = None,
    image_data_urls: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Build KV-prefix-stable chat messages: fixed system+memory first, byte-identical prior turns."""
    sys_prompt = _MODE_PROMPTS.get(mode, _MODE_PROMPTS["assistant"])
    if user_memory and user_memory.strip():
        sys_prompt += f"\n\n<kullanici_ve_pc_hafizasi>\n{user_memory.strip()[:3500]}\n</kullanici_ve_pc_hafizasi>"
    llm_messages: List[Dict[str, Any]] = [{"role": "system", "content": sys_prompt}]

    if sess.get("compacted_summary"):
        llm_messages.append({
            "role": "user",
            "content": (
                f'<sikistirilmis_baglam_ozeti kapsanan_mesajlar="1..{sess.get("compacted_until_msg_id", 0)}">\n'
                f"{sess['compacted_summary']}\n"
                "</sikistirilmis_baglam_ozeti>\n"
                "(Tam geçmiş detayları için `search_chat_history` aracını çağır.)"
            ),
        })
        llm_messages.append({"role": "assistant", "content": "Önceki bağlam özeti alındı."})

    for m in prior_msgs:
        role = m.get("role")
        if role == "user":
            suffix = (m.get("prompt_suffix") or "").strip()
            full_prior = m["content"] + (f"\n\n{suffix}" if suffix else "")
            llm_messages.append({"role": "user", "content": full_prior})
        elif role == "assistant":
            t_events = [ev for ev in (m.get("tool_events") or []) if ev.get("name")]
            if t_events:
                t_calls: List[Dict[str, Any]] = []
                t_msgs: List[Dict[str, Any]] = []
                for idx, ev in enumerate(t_events):
                    tc_id = str(ev.get("id") or f"call_hist_{m.get('id', 0)}_{idx}")
                    raw_args = ev.get("arguments")
                    if isinstance(raw_args, dict):
                        args_str = json.dumps(raw_args, ensure_ascii=False)
                    elif isinstance(raw_args, str) and raw_args.strip():
                        try:
                            json.loads(raw_args)
                            args_str = raw_args
                        except json.JSONDecodeError:
                            args_str = "{}"
                    else:
                        args_str = "{}"
                    t_calls.append({
                        "id": tc_id,
                        "type": "function",
                        "function": {"name": str(ev["name"]), "arguments": args_str},
                    })
                    digest = str(ev.get("output") or ev.get("preview") or "(çıktı kaydedildi)").strip()
                    if ev["name"] in SCREEN_STATE_TOOLS:
                        # Fixed text per message keeps the KV prefix stable turn to turn.
                        digest = STALE_SCREEN_LABEL + digest
                    t_msgs.append({
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "name": str(ev["name"]),
                        "content": digest[:REPLAYED_TOOL_OUTPUT_CHARS],
                    })
                llm_messages.append({"role": "assistant", "content": "", "tool_calls": t_calls})
                llm_messages.extend(t_msgs)
            clean_body = strip_fake_tool_echo(m.get("content") or "")
            if clean_body or not t_events:
                llm_messages.append({"role": "assistant", "content": clean_body})

    eff_suffix = (
        prompt_suffix
        if prompt_suffix is not None
        else build_turn_prompt_suffix(sess, mode=mode, ws_dir=ws_dir, attachment_blocks=attachment_blocks)
    )
    user_prompt_full = user_message + (f"\n\n{eff_suffix}" if eff_suffix else "")
    if image_data_urls:
        parts: List[Dict[str, Any]] = [{"type": "text", "text": user_prompt_full}]
        for data_url in image_data_urls:
            parts.append({"type": "image_url", "image_url": {"url": data_url}})
        llm_messages.append({"role": "user", "content": parts})
    else:
        llm_messages.append({"role": "user", "content": user_prompt_full})
    return llm_messages
