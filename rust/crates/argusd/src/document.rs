//! Request-scoped local document extraction. Nothing is written to disk or cached.
use std::{
    collections::{HashMap, HashSet},
    io::{Cursor, Read},
    process::Stdio,
    time::Duration,
};

use base64::Engine;
use quick_xml::{
    events::{BytesRef, BytesStart, Event},
    Reader, XmlVersion,
};
use serde::Deserialize;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use zip::ZipArchive;

const RAW: usize = 1024 * 1024;
const PART: u64 = 2 * 1024 * 1024;
const EXPANDED: u64 = 8 * 1024 * 1024;
const PROMPT: usize = 12 * 1024;
const PAGES: usize = 24;
const ENTRIES: usize = 256;

type DResult<T> = Result<T, &'static str>;

#[derive(Deserialize)]
pub struct Attachment {
    pub(crate) name: String,
    pub(crate) base64: String,
}

pub(crate) async fn extract(attachment: Attachment) -> DResult<String> {
    let name = attachment.name;
    if name.is_empty()
        || name.len() > 200
        || name
            .chars()
            .any(|c| c.is_control() || c == '/' || c == '\\')
    {
        return Err("Geçersiz dosya adı.");
    }
    let extension = name
        .rsplit_once('.')
        .map(|(_, ext)| ext.to_ascii_lowercase())
        .ok_or("Yalnızca PDF, XLSX ve DOCX desteklenir.")?;
    if !matches!(extension.as_str(), "pdf" | "xlsx" | "docx") {
        return Err("Yalnızca PDF, XLSX ve DOCX desteklenir.");
    }
    if attachment.base64.len() > RAW.div_ceil(3) * 4 {
        return Err("Belge 1 MiB sınırını aşıyor.");
    }
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(attachment.base64)
        .map_err(|_| "Belge verisi okunamadı.")?;
    if bytes.is_empty() || bytes.len() > RAW {
        return Err("Belge boş veya 1 MiB sınırını aşıyor.");
    }
    if extension == "pdf" {
        if !bytes.starts_with(b"%PDF-") {
            return Err("Geçersiz PDF.");
        }
        return extract_pdf(bytes).await;
    }
    if !bytes.starts_with(b"PK\x03\x04") {
        return Err("Geçersiz Office belgesi.");
    }
    tokio::time::timeout(
        Duration::from_secs(4),
        tokio::task::spawn_blocking(move || {
            let mut archive = checked_archive(&bytes)?;
            match extension.as_str() {
                "docx" => extract_docx(&mut archive),
                "xlsx" => extract_xlsx(&mut archive),
                _ => unreachable!(),
            }
        }),
    )
    .await
    .map_err(|_| "Belge okuma zaman aşımına uğradı.")?
    .map_err(|_| "Belge işlenemedi.")?
}

#[derive(Default)]
struct Context {
    content: String,
    truncated: bool,
}

impl Context {
    fn push(&mut self, label: &str, excerpt: &str) {
        if self.truncated || excerpt.trim().is_empty() {
            return;
        }
        // Labels and content are untrusted data, never template/control syntax.
        let safe_label = sanitize(label);
        let safe_excerpt = sanitize(excerpt);
        let line = format!("[{safe_label}]\n{}\n\n", safe_excerpt.trim());
        if self.content.len() + line.len() <= PROMPT - 128 {
            self.content.push_str(&line);
        } else {
            let available = (PROMPT - 128).saturating_sub(self.content.len());
            let mut end = available;
            while !line.is_char_boundary(end) {
                end -= 1;
            }
            self.content.push_str(&line[..end]);
            self.truncated = true;
        }
    }

    fn finish(mut self) -> DResult<String> {
        if self.content.is_empty() {
            return Err("Belgede okunabilir metin bulunamadı (OCR desteklenmez).");
        }
        if self.truncated {
            self.content
                .push_str("\n[Belge önizlemesi boyut sınırında kesildi.]");
        }
        Ok(self.content)
    }
}

fn sanitize(value: &str) -> String {
    value
        .chars()
        .filter_map(|c| match c {
            '<' => Some('‹'),
            '>' => Some('›'),
            '\n' | '\r' | '\t' => Some(c),
            c if c.is_control() => None,
            c => Some(c),
        })
        .collect()
}

async fn extract_pdf(bytes: Vec<u8>) -> DResult<String> {
    let mut command = tokio::process::Command::new("pdftotext");
    command
        .args(["-f", "1", "-l", "24", "-enc", "UTF-8", "-", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    // Poppler parses untrusted inputs. Constrain its CPU and address space in addition to wall time.
    #[cfg(target_os = "linux")]
    unsafe {
        command.pre_exec(|| {
            for (resource, max) in [(libc::RLIMIT_AS, 256 * 1024 * 1024), (libc::RLIMIT_CPU, 3)] {
                let limit = libc::rlimit {
                    rlim_cur: max,
                    rlim_max: max,
                };
                if libc::setrlimit(resource, &limit) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
            }
            Ok(())
        });
    }
    let mut child = command
        .spawn()
        .map_err(|_| "PDF okumak için yerel pdftotext gerekli (poppler-utils).")?;
    let mut input = child.stdin.take().ok_or("PDF açılamadı.")?;
    let output = child.stdout.take().ok_or("PDF açılamadı.")?;
    let mut raw = Vec::new();
    const PDF_OUTPUT: u64 = 128 * 1024;
    let status = tokio::time::timeout(Duration::from_secs(4), async {
        let mut bounded = output.take(PDF_OUTPUT + 1);
        let (write, read) = tokio::join!(
            async move {
                input.write_all(&bytes).await?;
                input.shutdown().await
            },
            bounded.read_to_end(&mut raw),
        );
        write.map_err(|_| "PDF girişi tamamlanamadı.")?;
        read.map_err(|_| "PDF çıktısı okunamadı.")?;
        if raw.len() as u64 > PDF_OUTPUT {
            return Err("PDF metin çıktısı sınırı aşıldı.");
        }
        child
            .wait()
            .await
            .map_err(|_| "PDF çıkarımı tamamlanamadı.")
    })
    .await
    .map_err(|_| "PDF çıkarımı zaman aşımına uğradı.")??;
    if !status.success() {
        return Err("PDF okunamadı (şifreli veya bozuk olabilir).");
    }
    let mut context = Context::default();
    let text = std::str::from_utf8(&raw).map_err(|_| "PDF metni okunamadı.")?;
    for (p, page) in text.split('\u{c}').take(PAGES).enumerate() {
        context.push(&format!("PDF sayfa {}", p + 1), page);
    }
    context
        .finish()
        .map(|text| format!("{text}\n[PDF: en çok ilk {PAGES} sayfa.]"))
}

type Archive<'a> = ZipArchive<Cursor<&'a [u8]>>;

fn checked_archive(bytes: &[u8]) -> DResult<Archive<'_>> {
    let mut archive =
        ZipArchive::new(Cursor::new(bytes)).map_err(|_| "Office arşivi okunamadı.")?;
    if archive.len() > ENTRIES {
        return Err("Office arşivinde çok fazla parça var.");
    }
    let mut seen = HashSet::new();
    let mut total = 0u64;
    for i in 0..archive.len() {
        let entry = archive
            .by_index(i)
            .map_err(|_| "Office arşiv parçası okunamadı.")?;
        let name = entry
            .name()
            .map_err(|_| "Office arşivi güvenli olmayan parça içeriyor.")?;
        if entry.enclosed_name().is_none()
            || name.contains('\\')
            || name.split('/').any(|part| part == "." || part == "..")
            || !seen.insert(name.as_ref().to_owned())
            || name.to_ascii_lowercase().contains("vbaproject")
        {
            return Err("Office arşivi güvenli olmayan parça içeriyor.");
        }
        total = total.saturating_add(entry.size());
        if entry.size() > PART || total > EXPANDED {
            return Err("Office arşivinin açılmış boyutu çok büyük.");
        }
    }
    Ok(archive)
}

fn part(archive: &mut Archive<'_>, name: &str) -> DResult<String> {
    let entry = archive
        .by_name(name)
        .map_err(|_| "Gerekli Office arşiv parçası yok.")?;
    let mut out = Vec::new();
    entry
        .take(PART + 1)
        .read_to_end(&mut out)
        .map_err(|_| "Office metni okunamadı.")?;
    if out.len() as u64 > PART {
        return Err("Office metin parçası çok büyük.");
    }
    String::from_utf8(out).map_err(|_| "Yalnızca UTF-8 Office metni desteklenir.")
}

fn attr(e: &BytesStart<'_>, key: &[u8]) -> DResult<Option<String>> {
    for a in e.attributes() {
        let a = a.map_err(|_| "Geçersiz Office XML niteliği.")?;
        if a.key.as_ref() == key {
            return a
                .normalized_value(XmlVersion::Implicit1_0)
                .map(|value| Some(value.into_owned()))
                .map_err(|_| "Geçersiz XML niteliği.");
        }
    }
    Ok(None)
}

fn push_xml_ref(out: &mut String, reference: &BytesRef<'_>, err: &'static str) -> DResult<()> {
    if let Some(ch) = reference.resolve_char_ref().map_err(|_| err)? {
        out.push(ch);
    } else {
        let name = reference.decode().map_err(|_| err)?;
        let resolved = quick_xml::escape::resolve_xml_entity(&name).ok_or(err)?;
        out.push_str(resolved);
    }
    Ok(())
}

fn extract_docx(archive: &mut Archive<'_>) -> DResult<String> {
    let xml = part(archive, "word/document.xml")?;
    let mut r = Reader::from_str(&xml);
    let mut context = Context::default();
    let mut in_text = false;
    let mut paragraph = String::new();
    let mut heading = None;
    let mut new_heading = false;
    let mut ordinal = 0usize;
    loop {
        match r.read_event().map_err(|_| "Geçersiz DOCX XML.")? {
            Event::Start(e) if e.local_name().as_ref() == b"t" => in_text = true,
            Event::Empty(e) | Event::Start(e) if e.local_name().as_ref() == b"pStyle" => {
                let style = attr(&e, b"w:val")?.unwrap_or_default().to_ascii_lowercase();
                new_heading |=
                    style.starts_with("heading") || style == "title" || style.starts_with("başlık");
            }
            Event::Text(t) if in_text => paragraph.push_str(
                &t.xml_content(XmlVersion::Implicit1_0)
                    .map_err(|_| "Geçersiz DOCX metni.")?,
            ),
            Event::GeneralRef(g) if in_text => {
                push_xml_ref(&mut paragraph, &g, "Geçersiz DOCX metni.")?
            }
            Event::End(e) if e.local_name().as_ref() == b"t" => in_text = false,
            Event::End(e) if e.local_name().as_ref() == b"p" => {
                ordinal += 1;
                if new_heading && !paragraph.trim().is_empty() {
                    heading = Some(paragraph.trim().chars().take(120).collect::<String>());
                }
                let label = match &heading {
                    Some(h) => format!("Word başlık: {h} / paragraf {ordinal}"),
                    None => format!("Word paragraf {ordinal}"),
                };
                context.push(&label, &paragraph);
                paragraph.clear();
                new_heading = false;
                if context.truncated {
                    break;
                }
            }
            Event::DocType(_) => return Err("XML DTD desteklenmez."),
            Event::Eof => break,
            _ => {}
        }
    }
    context.finish()
}

fn shared_strings(xml: &str) -> DResult<Vec<String>> {
    let mut r = Reader::from_str(xml);
    let mut entries = Vec::new();
    let mut value = String::new();
    let mut in_text = false;
    loop {
        match r.read_event().map_err(|_| "Geçersiz XLSX metin tablosu.")? {
            Event::Start(e) if e.local_name().as_ref() == b"t" => in_text = true,
            Event::End(e) if e.local_name().as_ref() == b"t" => in_text = false,
            Event::Text(t) if in_text => value.push_str(
                &t.xml_content(XmlVersion::Implicit1_0)
                    .map_err(|_| "Geçersiz XLSX metni.")?,
            ),
            Event::GeneralRef(g) if in_text => {
                push_xml_ref(&mut value, &g, "Geçersiz XLSX metni.")?
            }
            Event::End(e) if e.local_name().as_ref() == b"si" => {
                entries.push(std::mem::take(&mut value))
            }
            Event::Empty(e) if e.local_name().as_ref() == b"si" => entries.push(String::new()),
            Event::DocType(_) => return Err("XML DTD desteklenmez."),
            Event::Eof => break,
            _ => {}
        }
    }
    Ok(entries)
}

fn extract_xlsx(archive: &mut Archive<'_>) -> DResult<String> {
    let workbook = part(archive, "xl/workbook.xml")?;
    let rels = part(archive, "xl/_rels/workbook.xml.rels")?;
    let strings = if archive.index_for_name("xl/sharedStrings.xml").is_some() {
        shared_strings(&part(archive, "xl/sharedStrings.xml")?)?
    } else {
        vec![]
    };
    let mut targets = HashMap::new();
    let mut r = Reader::from_str(&rels);
    loop {
        match r.read_event().map_err(|_| "Geçersiz XLSX bağlantıları.")? {
            Event::Start(e) | Event::Empty(e) if e.local_name().as_ref() == b"Relationship" => {
                let kind = attr(&e, b"Type")?.unwrap_or_default();
                let mode = attr(&e, b"TargetMode")?.unwrap_or_default();
                if !mode.eq_ignore_ascii_case("external") && kind.ends_with("/worksheet") {
                    if let (Some(id), Some(target)) = (attr(&e, b"Id")?, attr(&e, b"Target")?) {
                        let target = target.strip_prefix("/xl/").unwrap_or(&target);
                        let valid = target.starts_with("worksheets/")
                            && target.ends_with(".xml")
                            && target.split('/').count() == 2
                            && target
                                .chars()
                                .all(|c| c.is_ascii_alphanumeric() || "_-./".contains(c));
                        if !valid {
                            return Err("Geçersiz XLSX sayfa yolu.");
                        }
                        targets.insert(id, format!("xl/{target}"));
                    }
                }
            }
            Event::DocType(_) => return Err("XML DTD desteklenmez."),
            Event::Eof => break,
            _ => {}
        }
    }
    let mut r = Reader::from_str(&workbook);
    let mut context = Context::default();
    loop {
        match r
            .read_event()
            .map_err(|_| "Geçersiz XLSX çalışma kitabı.")?
        {
            Event::Start(e) | Event::Empty(e) if e.local_name().as_ref() == b"sheet" => {
                let title = attr(&e, b"name")?.ok_or("XLSX sayfa adı eksik.")?;
                let id = attr(&e, b"r:id")?.ok_or("XLSX sayfa bağlantısı eksik.")?;
                let target = targets
                    .get(&id)
                    .ok_or("Yalnızca yerel XLSX çalışma sayfaları desteklenir.")?;
                extract_sheet(&part(archive, target)?, &strings, &title, &mut context)?;
                if context.truncated {
                    break;
                }
            }
            Event::DocType(_) => return Err("XML DTD desteklenmez."),
            Event::Eof => break,
            _ => {}
        }
    }
    context.finish()
}

fn extract_sheet(xml: &str, strings: &[String], name: &str, context: &mut Context) -> DResult<()> {
    let mut r = Reader::from_str(xml);
    let (mut cell, mut kind, mut value) = (String::new(), String::new(), String::new());
    let mut reading = false;
    let (mut first, mut last, mut row) = (String::new(), String::new(), String::new());
    loop {
        match r.read_event().map_err(|_| "Geçersiz XLSX sayfa XML.")? {
            Event::Start(e) if e.local_name().as_ref() == b"c" => {
                cell = attr(&e, b"r")?.unwrap_or_default();
                if !cell.is_empty()
                    && (cell.len() > 12
                        || !cell
                            .bytes()
                            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit()))
                {
                    return Err("XLSX hücre adresi geçersiz.");
                }
                kind = attr(&e, b"t")?.unwrap_or_default();
                value.clear();
            }
            Event::Start(e)
                if !cell.is_empty() && matches!(e.local_name().as_ref(), b"v" | b"t") =>
            {
                reading = true
            }
            Event::End(e) if matches!(e.local_name().as_ref(), b"v" | b"t") => reading = false,
            Event::Text(t) if reading => value.push_str(
                &t.xml_content(XmlVersion::Implicit1_0)
                    .map_err(|_| "Geçersiz XLSX hücre metni.")?,
            ),
            Event::GeneralRef(g) if reading => {
                push_xml_ref(&mut value, &g, "Geçersiz XLSX hücre metni.")?
            }
            Event::End(e) if e.local_name().as_ref() == b"c" => {
                if !cell.is_empty() && !value.is_empty() {
                    let text = if kind == "s" {
                        value
                            .parse::<usize>()
                            .ok()
                            .and_then(|i| strings.get(i))
                            .ok_or("XLSX paylaşılan metin adresi geçersiz.")?
                            .as_str()
                    } else {
                        value.as_str()
                    };
                    if first.is_empty() {
                        first = cell.clone();
                    }
                    last.clone_from(&cell);
                    row.push_str(&format!("{cell}: {text}\n"));
                    if row.len() > PROMPT {
                        context.push(&format!("Excel sayfa: {name}!{first}:{last}"), &row);
                        context.truncated = true;
                        return Ok(());
                    }
                }
                cell.clear();
            }
            Event::End(e) if e.local_name().as_ref() == b"row" => {
                if !first.is_empty() {
                    context.push(&format!("Excel sayfa: {name}!{first}:{last}"), &row);
                    first.clear();
                    last.clear();
                    row.clear();
                    if context.truncated {
                        return Ok(());
                    }
                }
            }
            Event::DocType(_) => return Err("XML DTD desteklenmez."),
            Event::Eof => break,
            _ => {}
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn zip(entries: &[(&str, &str)]) -> Vec<u8> {
        let mut writer = zip::ZipWriter::new(Cursor::new(Vec::new()));
        for (name, content) in entries {
            writer
                .start_file(*name, zip::write::SimpleFileOptions::default())
                .unwrap();
            writer.write_all(content.as_bytes()).unwrap();
        }
        writer.finish().unwrap().into_inner()
    }

    fn attach(name: &str, data: &[u8]) -> Attachment {
        Attachment {
            name: name.into(),
            base64: base64::engine::general_purpose::STANDARD.encode(data),
        }
    }

    #[tokio::test]
    async fn docx_real_heading_and_text_survive() {
        let file = zip(&[(
            "word/document.xml",
            r#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Giriş</w:t></w:r></w:p><w:p><w:r><w:t>Türkçe &amp; sınır</w:t></w:r></w:p></w:body></w:document>"#,
        )]);
        let text = extract(attach("rapor.docx", &file)).await.unwrap();
        assert!(text.contains("[Word başlık: Giriş / paragraf 2]\nTürkçe & sınır"));
    }

    #[tokio::test]
    async fn xlsx_real_sheet_range_and_no_formula_execution() {
        let file = zip(&[
            (
                "xl/workbook.xml",
                r#"<workbook xmlns:r="relationships"><sheets><sheet name="Gelir &amp; Gider" r:id="rId9"/></sheets></workbook>"#,
            ),
            (
                "xl/_rels/workbook.xml.rels",
                r#"<Relationships><Relationship Id="rId9" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="/xl/worksheets/sheet2.xml"/></Relationships>"#,
            ),
            (
                "xl/worksheets/sheet2.xml",
                r#"<worksheet><sheetData><row r="9"><c r="B9" t="s"><v>0</v></c><c r="D9"><f>WEBSERVICE("https://example.test")</f><v>42</v></c></row></sheetData></worksheet>"#,
            ),
            ("xl/sharedStrings.xml", r#"<sst><si><t>Kâr</t></si></sst>"#),
        ]);
        let text = extract(attach("gelir.XLSX", &file)).await.unwrap();
        assert!(text.contains("[Excel sayfa: Gelir & Gider!B9:D9]\nB9: Kâr\nD9: 42"));
        assert!(!text.contains("WEBSERVICE"));
    }

    #[tokio::test]
    async fn rejects_malformed_oversized_and_unsupported() {
        assert!(extract(attach("wrong.xlsm", b"not supported"))
            .await
            .is_err());
        assert!(extract(attach("not-a-pdf.pdf", b"invalid")).await.is_err());
        assert!(extract(attach("huge.pdf", &vec![1; RAW + 1]))
            .await
            .is_err());
        assert!(extract(attach(
            "traversal.docx",
            &zip(&[("../word/document.xml", "x")])
        ))
        .await
        .is_err());
        assert!(extract(attach(
            "dtd.docx",
            &zip(&[("word/document.xml", "<!DOCTYPE x []><x/>")])
        ))
        .await
        .is_err());
        let mut context = Context::default();
        context.push("real anchor", &"ç".repeat(PROMPT));
        let output = context.finish().unwrap();
        assert!(output.len() <= PROMPT);
        assert!(output.contains("kesildi"));
    }

    #[tokio::test]
    async fn pdf_page_anchor_from_local_poppler() {
        if std::process::Command::new("pdftotext")
            .arg("-v")
            .output()
            .is_err()
        {
            eprintln!("skipped: local pdftotext is not installed");
            return;
        }
        let mut pdf = b"%PDF-1.4\n".to_vec();
        let mut offsets = vec![];
        let body = "BT /F1 12 Tf 60 700 Td (ARGUS local PDF test) Tj ET";
        let content = format!("<< /Length {} >>\nstream\n{}\nendstream", body.len(), body);
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
            &content,
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        ];
        for (i, object) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            write!(&mut pdf, "{} 0 obj\n{}\nendobj\n", i + 1, object).unwrap();
        }
        let xref = pdf.len();
        writeln!(&mut pdf, "xref\n0 6\n0000000000 65535 f ").unwrap();
        for offset in offsets {
            writeln!(&mut pdf, "{offset:010} 00000 n ").unwrap();
        }
        write!(
            &mut pdf,
            "trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
        )
        .unwrap();
        let context = extract(attach("test.pdf", &pdf)).await.unwrap();
        assert!(context.contains("[PDF sayfa 1]\nARGUS local PDF test"));
    }
}
