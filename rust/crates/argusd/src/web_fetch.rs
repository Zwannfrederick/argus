//! SSRF-hardened, zero-dependency public webpage & GitHub repository fetcher for `argusd`.
//!
//! Used exclusively when the model explicitly invokes the `web_fetch` tool during an opt-in
//! `web_search: true` chat turn. Validates scheme (`http`/`https`), rejects loopback/private/
//! link-local/CGNAT IPs (via `tokio::net::lookup_host`), pins the validated IP in `curl --resolve`
//! to prevent DNS rebinding, and smartly reads GitHub repository metadata + raw `README.md`.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

use serde_json::Value;
use tokio::net::lookup_host;
use tokio::process::Command;

use crate::web_search::{decode_html_entities, sanitize_http_url, truncate_chars};

const FETCH_TIMEOUT_SECS: &str = "8";
const FETCH_MAX_FILESIZE: &str = "524288";
const MAX_RETURNED_CHARS: usize = 5_500;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedUrl {
    pub scheme: String,
    pub host: String,
    pub port: u16,
    pub path: String,
}

/// Parse an `http://` or `https://` URL cleanly without adding external URL crates.
pub fn parse_http_url(raw: &str) -> Option<ParsedUrl> {
    let clean = sanitize_http_url(raw)?;
    let (scheme, rest) = if let Some(r) = clean.strip_prefix("https://") {
        ("https", r)
    } else {
        let r = clean.strip_prefix("http://")?;
        ("http", r)
    };
    let (authority, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    // Reject embedded credentials (`user:pass@host`) to avoid SSRF authority confusion.
    if authority.is_empty() || authority.contains('@') {
        return None;
    }
    let default_port = if scheme == "https" { 443 } else { 80 };
    let (host, port) = if authority.starts_with('[') {
        let end = authority.find(']')?;
        let h = &authority[1..end];
        let tail = &authority[end + 1..];
        let p = if let Some(ps) = tail.strip_prefix(':') {
            ps.parse::<u16>().ok()?
        } else if tail.is_empty() {
            default_port
        } else {
            return None;
        };
        (h.to_string(), p)
    } else if let Some((h, ps)) = authority.rsplit_once(':') {
        if h.is_empty() || h.contains(':') {
            return None;
        }
        (h.to_string(), ps.parse::<u16>().ok()?)
    } else {
        (authority.to_string(), default_port)
    };
    if host.is_empty() {
        return None;
    }
    Some(ParsedUrl {
        scheme: scheme.to_string(),
        host,
        port,
        path: path.to_string(),
    })
}

/// Returns true only for globally routable public IP addresses (blocks loopback, RFC1918,
/// CGNAT 100.64.0.0/10, link-local 169.254.0.0/16, multicast, documentation, IPv4-mapped private).
pub fn is_public_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_public_ipv4(v4),
        IpAddr::V6(v6) => is_public_ipv6(v6),
    }
}

fn is_public_ipv4(ip: Ipv4Addr) -> bool {
    let [a, b, _, _] = ip.octets();
    if ip.is_loopback()
        || ip.is_private()
        || ip.is_link_local()
        || ip.is_multicast()
        || ip.is_broadcast()
        || ip.is_unspecified()
        || ip.is_documentation()
    {
        return false;
    }
    // Block 0.0.0.0/8, CGNAT 100.64.0.0/10, benchmarking 198.18.0.0/15, reserved 240.0.0.0/4
    !(a == 0
        || (a == 100 && (64..=127).contains(&b))
        || (a == 198 && (b == 18 || b == 19))
        || a >= 240)
}

fn is_public_ipv6(ip: Ipv6Addr) -> bool {
    if let Some(v4) = ip.to_ipv4_mapped() {
        return is_public_ipv4(v4);
    }
    let seg0 = ip.segments()[0];
    let is_ula = (seg0 & 0xfe00) == 0xfc00;
    let is_link_local = (seg0 & 0xffc0) == 0xfe80;
    let is_doc = seg0 == 0x2001 && ip.segments()[1] == 0x0db8;
    !(ip.is_loopback()
        || ip.is_unspecified()
        || ip.is_multicast()
        || is_ula
        || is_link_local
        || is_doc)
}

fn is_blocked_hostname(host: &str) -> bool {
    let low = host.trim_end_matches('.').to_ascii_lowercase();
    low == "localhost"
        || low.ends_with(".localhost")
        || low.ends_with(".local")
        || low.ends_with(".internal")
        || low.ends_with(".lan")
        || low.ends_with(".home.arpa")
}

/// Resolve hostname and ensure EVERY returned address is globally routable public IP.
async fn resolve_and_validate_public_ip(parsed: &ParsedUrl) -> Result<IpAddr, String> {
    if is_blocked_hostname(&parsed.host) {
        return Err(format!("yerel/özel alan adı engellendi: {}", parsed.host));
    }
    if let Ok(ip) = parsed.host.parse::<IpAddr>() {
        if !is_public_ip(ip) {
            return Err(format!("özel/yerel IP adresi engellendi: {ip}"));
        }
        return Ok(ip);
    }
    let addrs: Vec<IpAddr> = lookup_host((parsed.host.as_str(), parsed.port))
        .await
        .map_err(|e| format!("DNS çözümlenemedi ({}): {e}", parsed.host))?
        .map(|sa| sa.ip())
        .collect();
    if addrs.is_empty() {
        return Err(format!("DNS kaydı bulunamadı: {}", parsed.host));
    }
    for &ip in &addrs {
        if !is_public_ip(ip) {
            return Err(format!(
                "güvenlik engeli: {} yerel/özel IP'ye ({ip}) çözülüyor",
                parsed.host
            ));
        }
    }
    Ok(addrs[0])
}

async fn curl_fetch_pinned(url: &str, accept: Option<&str>) -> Result<String, String> {
    let parsed = parse_http_url(url).ok_or_else(|| format!("geçersiz URL: {url}"))?;
    let pinned_ip = resolve_and_validate_public_ip(&parsed).await?;
    let resolve_entry = match pinned_ip {
        IpAddr::V4(v4) => format!("{}:{}:{v4}", parsed.host, parsed.port),
        IpAddr::V6(v6) => format!("{}:{}:[{v6}]", parsed.host, parsed.port),
    };

    let mut cmd = Command::new("curl");
    cmd.args([
        "--silent",
        "--show-error",
        "--fail",
        "--proto",
        "=http,https",
        "--max-time",
        FETCH_TIMEOUT_SECS,
        "--max-filesize",
        FETCH_MAX_FILESIZE,
        "--resolve",
        &resolve_entry,
        "-A",
        "ARGUS-Runtime/2.4",
    ]);
    if let Some(acc) = accept {
        cmd.arg("-H").arg(format!("Accept: {acc}"));
    }
    cmd.arg(url);

    let output = cmd
        .output()
        .await
        .map_err(|e| format!("curl çalıştırılamadı: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("sayfa alınamadı: {}", stderr.trim()));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// Remove `<script>`, `<style>`, `<noscript>`, and `<svg>` blocks plus HTML tags cleanly.
pub fn html_to_readable_text(raw: &str) -> String {
    let mut cleaned = String::with_capacity(raw.len().min(65536));
    let lower = raw.to_ascii_lowercase();
    let mut cursor = 0usize;
    while cursor < raw.len() {
        // Skip noisy non-content HTML blocks (`<script`, `<style`, `<noscript`, `<svg`).
        if raw.as_bytes()[cursor] == b'<' {
            let tail_low = &lower[cursor..];
            let skip_tag = ["<script", "<style", "<noscript", "<svg"]
                .iter()
                .find(|&&t| tail_low.starts_with(t));
            if let Some(tag) = skip_tag {
                let close = format!("</{}>", &tag[1..]);
                if let Some(end_rel) = tail_low.find(&close) {
                    cursor += end_rel + close.len();
                    cleaned.push(' ');
                    continue;
                }
            }
            if let Some(gt) = raw[cursor..].find('>') {
                let tag_inner = &lower[cursor + 1..cursor + gt];
                if tag_inner.starts_with("p")
                    || tag_inner.starts_with("/p")
                    || tag_inner.starts_with("br")
                    || tag_inner.starts_with("li")
                    || tag_inner.starts_with("h1")
                    || tag_inner.starts_with("h2")
                    || tag_inner.starts_with("h3")
                    || tag_inner.starts_with("/div")
                    || tag_inner.starts_with("/tr")
                {
                    cleaned.push('\n');
                } else {
                    cleaned.push(' ');
                }
                cursor += gt + 1;
                continue;
            }
        }
        let ch = raw[cursor..].chars().next().unwrap_or(' ');
        cleaned.push(ch);
        cursor += ch.len_utf8();
    }

    let decoded = decode_html_entities(&cleaned);
    let mut lines = Vec::new();
    for line in decoded.lines() {
        let compact = line.split_whitespace().collect::<Vec<_>>().join(" ");
        if !compact.is_empty() {
            lines.push(compact);
        }
    }
    truncate_chars(&lines.join("\n"), MAX_RETURNED_CHARS)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GithubTarget {
    pub owner: String,
    pub repo: String,
    pub blob: Option<(String, String)>,
}

/// Detect `https://github.com/<owner>/<repo>` (root or `/blob/<ref>/<path>`).
pub fn detect_github_target(parsed: &ParsedUrl) -> Option<GithubTarget> {
    let host = parsed.host.to_ascii_lowercase();
    if host != "github.com" && host != "www.github.com" {
        return None;
    }
    let clean_path = parsed.path.split(['?', '#']).next().unwrap_or("");
    let segs: Vec<&str> = clean_path.split('/').filter(|s| !s.is_empty()).collect();
    if segs.len() < 2 {
        return None;
    }
    let owner = segs[0];
    let repo = segs[1].trim_end_matches(".git");
    if matches!(
        owner,
        "search" | "topics" | "explore" | "settings" | "orgs" | "users" | "about" | "features"
    ) {
        return None;
    }
    if segs.len() >= 5 && segs[2] == "blob" {
        let git_ref = segs[3].to_string();
        let file_path = segs[4..].join("/");
        return Some(GithubTarget {
            owner: owner.to_string(),
            repo: repo.to_string(),
            blob: Some((git_ref, file_path)),
        });
    }
    Some(GithubTarget {
        owner: owner.to_string(),
        repo: repo.to_string(),
        blob: None,
    })
}

async fn fetch_github_repo_or_file(
    owner: &str,
    repo: &str,
    blob: Option<(String, String)>,
) -> Result<(String, String), String> {
    if let Some((git_ref, file_path)) = blob {
        let raw_url =
            format!("https://raw.githubusercontent.com/{owner}/{repo}/{git_ref}/{file_path}");
        let body = curl_fetch_pinned(&raw_url, None).await?;
        let title = format!("{owner}/{repo}/{file_path}");
        return Ok((title, truncate_chars(&body, MAX_RETURNED_CHARS)));
    }

    let api_url = format!("https://api.github.com/repos/{owner}/{repo}");
    let readme_url = format!("https://raw.githubusercontent.com/{owner}/{repo}/HEAD/README.md");
    let (meta_res, readme_res) = tokio::join!(
        curl_fetch_pinned(&api_url, Some("application/vnd.github+json")),
        curl_fetch_pinned(&readme_url, None),
    );

    let mut summary = String::new();
    let mut title = format!("{owner}/{repo}");
    if let Ok(meta_json) = meta_res {
        if let Ok(v) = serde_json::from_str::<Value>(&meta_json) {
            if let Some(fnm) = v.get("full_name").and_then(|x| x.as_str()) {
                title = fnm.to_string();
            }
            let desc = v.get("description").and_then(|x| x.as_str()).unwrap_or("");
            let stars = v
                .get("stargazers_count")
                .and_then(|x| x.as_u64())
                .unwrap_or(0);
            let forks = v.get("forks_count").and_then(|x| x.as_u64()).unwrap_or(0);
            let lang = v.get("language").and_then(|x| x.as_str()).unwrap_or("—");
            let updated = v.get("pushed_at").and_then(|x| x.as_str()).unwrap_or("—");
            let license = v
                .get("license")
                .and_then(|l| l.get("spdx_id"))
                .and_then(|x| x.as_str())
                .unwrap_or("—");
            summary.push_str(&format!(
                "GitHub Repo: {title}\nURL: https://github.com/{owner}/{repo}\n\
                 Açıklama: {desc}\nDil: {lang} | Yıldız: {stars} | Fork: {forks} | Lisans: {license} | Son güncelleme: {updated}\n\n"
            ));
        }
    }

    if let Ok(readme) = readme_res {
        summary.push_str("--- README.md ---\n");
        summary.push_str(&readme);
    } else if summary.is_empty() {
        return Err(format!("GitHub deposu okunamadı: {owner}/{repo}"));
    }

    Ok((title, truncate_chars(&summary, MAX_RETURNED_CHARS)))
}

/// Fetch a public URL (with smart GitHub repo/README reading and strict SSRF guard).
/// Returns `(title, cleaned_text)`.
pub async fn fetch_public_url(url: &str) -> Result<(String, String), String> {
    let parsed = parse_http_url(url).ok_or_else(|| format!("geçersiz http/https URL: {url}"))?;
    if let Some(target) = detect_github_target(&parsed) {
        return fetch_github_repo_or_file(&target.owner, &target.repo, target.blob).await;
    }
    let body =
        curl_fetch_pinned(url, Some("text/html, text/plain, application/json;q=0.9")).await?;
    let looks_html =
        body.trim_start().starts_with('<') || body.contains("<html") || body.contains("<body");
    let text = if looks_html {
        html_to_readable_text(&body)
    } else {
        truncate_chars(&body, MAX_RETURNED_CHARS)
    };
    Ok((parsed.host, text))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_ssrf_private_loopback_and_malformed_urls() {
        assert!(!is_public_ip("127.0.0.1".parse().unwrap()));
        assert!(!is_public_ip("10.0.0.1".parse().unwrap()));
        assert!(!is_public_ip("172.16.5.1".parse().unwrap()));
        assert!(!is_public_ip("192.168.1.1".parse().unwrap()));
        assert!(!is_public_ip("169.254.169.254".parse().unwrap()));
        assert!(!is_public_ip("100.64.0.1".parse().unwrap()));
        assert!(!is_public_ip("::1".parse().unwrap()));
        assert!(!is_public_ip("fe80::1".parse().unwrap()));
        assert!(is_public_ip("140.82.121.4".parse().unwrap()));

        assert!(is_blocked_hostname("localhost"));
        assert!(is_blocked_hostname("api.internal"));
        assert!(parse_http_url("file:///etc/passwd").is_none());
        assert!(parse_http_url("http://user:pass@example.com/").is_none());
        let p = parse_http_url("https://github.com/Zwannfrederick/argus").unwrap();
        assert_eq!(p.host, "github.com");
        assert_eq!(p.port, 443);
        let gh = detect_github_target(&p).unwrap();
        assert_eq!(
            gh,
            GithubTarget {
                owner: "Zwannfrederick".into(),
                repo: "argus".into(),
                blob: None,
            }
        );
    }

    #[test]
    fn strips_scripts_styles_and_tags_to_readable_text() {
        let html = "<html><head><style>body{color:red}</style><script>alert(1)</script></head><body><h1>ARGUS</h1><p>Fast &amp; local runtime.</p></body></html>";
        let txt = html_to_readable_text(html);
        assert!(txt.contains("ARGUS"));
        assert!(txt.contains("Fast & local runtime."));
        assert!(!txt.contains("alert(1)"));
        assert!(!txt.contains("color:red"));
    }
}
