//! Text-only, opt-in adapter. Never receives a Scene, frame, history, file
//! reference, credential or command executor. Opening Studio is not consent
//! to send: only an explicit click spends one of four attempts per window.
use serde_json::json;
use std::{
    io::{Read, Write},
    path::PathBuf,
    process::{Child, Command, Stdio},
    time::{Duration, Instant},
};
pub(super) const MAX_PROMPT: usize = 256;
const CAP: u8 = 4;
const HELPER: &str = concat!(
    include_str!("../sdk/openai_adapter.py"),
    "\n",
    include_str!("../sdk/studio_provider_entry.py")
);
struct Config {
    python: PathBuf,
    endpoint: String,
    model: String,
    tokens: u16,
}
fn endpoint_ok(s: &str) -> bool {
    let https = s.strip_prefix("https://");
    let Some(rest) = https.or_else(|| s.strip_prefix("http://")) else {
        return false;
    };
    if s.len() > 300
        || !s.is_ascii()
        || s.bytes().any(|b| b <= 32 || b == 127)
        || s.contains(['@', '\\', '?', '#', '%'])
    {
        return false;
    }
    let host = rest.split('/').next().unwrap_or("");
    if host.is_empty() {
        return false;
    }
    let bare = host
        .strip_prefix("[::1]")
        .map(|tail| ("::1", tail))
        .or_else(|| host.find(':').map(|i| (&host[..i], &host[i..])))
        .unwrap_or((host, ""));
    let name = bare.0;
    (name == "::1"
        || !name.is_empty()
            && name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-')))
        && (bare.1.is_empty()
            || bare
                .1
                .strip_prefix(':')
                .and_then(|p| p.parse::<u16>().ok())
                .is_some_and(|p| p != 0))
        && (https.is_some() || matches!(name, "localhost" | "127.0.0.1" | "::1"))
}
impl Config {
    fn load() -> Option<Self> {
        let get = |name| std::env::var(name).ok();
        let python = PathBuf::from(get("ROZZ_STUDIO_PYTHON")?);
        let endpoint = get("ROZZ_STUDIO_ENDPOINT")?;
        let model = get("ROZZ_STUDIO_MODEL")?;
        let tokens = get("ROZZ_STUDIO_MAX_TOKENS")?.parse::<u16>().ok()?;
        (python.is_absolute()
            && endpoint_ok(&endpoint)
            && !model.is_empty()
            && model.len() <= 64
            && model.bytes().all(|b| {
                b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'/' | b'_' | b':')
            })
            && (1..=512).contains(&tokens))
        .then_some(Self {
            python,
            endpoint,
            model,
            tokens,
        })
    }
}
#[derive(Default)]
pub(super) struct Provider {
    configured: bool,
    config: Option<Config>,
    pending: Option<(Child, Instant)>,
    used: u8,
    pub(super) answer: String,
}
impl Provider {
    pub(super) fn configure(&mut self) {
        if !self.configured {
            self.config = Config::load();
            self.configured = true;
        }
    }
    pub(super) fn label(&self) -> String {
        self.config.as_ref().map_or_else(
            || "Off: explicit endpoint, model, Python and token cap required".into(),
            |c| format!("{}  /  {}  /  {} tokens", c.endpoint, c.model, c.tokens),
        )
    }
    pub(super) fn sending(&self) -> bool {
        self.pending.is_some()
    }
    pub(super) fn ready(&self) -> bool {
        self.config.is_some() && self.used < CAP && !self.sending()
    }
    pub(super) fn send(&mut self, prompt: &str) -> Result<(), &'static str> {
        if self.sending() {
            return Err("A request is already in progress.");
        }
        let c = self
            .config
            .as_ref()
            .ok_or("Provider is off. Set the four launcher settings first.")?;
        if self.used >= CAP {
            return Err("Session limit reached: four send attempts.");
        }
        if prompt.trim().is_empty() || prompt.len() > MAX_PROMPT {
            return Err("Type 1..256 bytes of text first.");
        }
        let input =
            json!({"endpoint":c.endpoint,"model":c.model,"max_tokens":c.tokens,"prompt":prompt})
                .to_string();
        self.used += 1;
        let mut child = Command::new(&c.python)
            .args(["-I", "-S", "-X", "utf8", "-c", HELPER])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|_| "Cannot start the explicitly configured Python.")?;
        if child
            .stdin
            .take()
            .is_none_or(|mut pipe| pipe.write_all(input.as_bytes()).is_err())
        {
            let _ = child.kill();
            let _ = child.wait();
            return Err("Provider input was not accepted.");
        }
        self.answer.clear();
        self.pending = Some((child, Instant::now()));
        Ok(())
    }
    pub(super) fn poll(&mut self) -> Option<bool> {
        let (p, start) = self.pending.as_mut()?;
        let status = p.try_wait();
        if matches!(status, Ok(None)) && start.elapsed() < Duration::from_secs(12) {
            return None;
        }
        let (mut child, _) = self.pending.take()?;
        if !matches!(status,Ok(Some(s)) if s.success()) {
            let _ = child.kill();
            let _ = child.wait();
            self.answer = "Request failed, timed out or rejected.".into();
            return Some(false);
        }
        let mut bytes = Vec::new();
        let msg = child
            .stdout
            .take()
            .and_then(|s| s.take(4097).read_to_end(&mut bytes).ok())
            .filter(|&n| n <= 4096)
            .and_then(|_| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
            .and_then(|v| {
                v.get("reply")?.as_str().map(|t| {
                    t.chars()
                        .filter(|c| !c.is_control())
                        .take(512)
                        .collect::<String>()
                })
            });
        self.answer = msg.unwrap_or_default();
        if self.answer.is_empty() {
            self.answer = "No text reply.".into();
            return Some(false);
        }
        Some(true)
    }
}
impl Drop for Provider {
    fn drop(&mut self) {
        if let Some((mut c, _)) = self.pending.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn endpoints_are_opt_in_and_have_no_credentials_or_loopback_prefix_tricks() {
        for s in [
            "https://service.test/v1",
            "http://127.0.0.1:8080/v1",
            "http://[::1]:4000/v1",
        ] {
            assert!(endpoint_ok(s), "{s}");
        }
        for s in [
            "",
            "http://localhost.other/v1",
            "http://127.0.0.1.evil/v1",
            "https://a@b.test/v1",
            "https://b.test/?key=xx",
            "http://localhost:999999/x",
            "https://b.test/\nX",
        ] {
            assert!(!endpoint_ok(s), "{s}");
        }
    }
}
