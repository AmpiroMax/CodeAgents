//! API token for the CodeAgents backend (`src/codeagents/surfaces/http/auth.py`).
//!
//! `codeagents serve` writes a random token to `~/.codeagents/api_token`
//! (mode 0600) and wants it on every endpoint except `/health` and `/ui/`.
//! Same sources as the server: `CODEAGENTS_API_TOKEN`, else the file at
//! `CODEAGENTS_API_TOKEN_FILE` or `~/.codeagents/api_token`. Read per request:
//! the backend may create the file after the TUI started.

use reqwest::blocking::RequestBuilder;
use std::{env, fs, path::PathBuf};

fn home_dir() -> Option<PathBuf> {
    env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .map(PathBuf::from)
}

/// Where the token file lives.
pub fn token_path() -> Option<PathBuf> {
    token_path_from(env::var("CODEAGENTS_API_TOKEN_FILE").ok(), home_dir())
}

fn token_path_from(file_env: Option<String>, home: Option<PathBuf>) -> Option<PathBuf> {
    if let Some(raw) = file_env.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        if let (Some(rest), Some(home)) = (raw.strip_prefix("~/"), home.as_ref()) {
            return Some(home.join(rest));
        }
        return Some(PathBuf::from(raw));
    }
    home.map(|h| h.join(".codeagents").join("api_token"))
}

fn token_from(env_token: Option<String>, file: Option<PathBuf>) -> Option<String> {
    if let Some(token) = env_token
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Some(token.to_string());
    }
    let text = fs::read_to_string(file?).ok()?;
    let token = text.trim();
    (!token.is_empty()).then(|| token.to_string())
}

/// The token, or `None` when none is configured (the server may not need one).
pub fn api_token() -> Option<String> {
    token_from(env::var("CODEAGENTS_API_TOKEN").ok(), token_path())
}

/// `request` with `Authorization: Bearer <token>` when a token is known.
pub fn authorize(request: RequestBuilder) -> RequestBuilder {
    match api_token() {
        Some(token) => request.bearer_auth(token),
        None => request,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_defaults_to_home_and_honours_override() {
        let home = Some(PathBuf::from("/home/u"));
        assert_eq!(
            token_path_from(None, home.clone()),
            Some(PathBuf::from("/home/u/.codeagents/api_token"))
        );
        assert_eq!(
            token_path_from(Some("~/t".into()), home.clone()),
            Some(PathBuf::from("/home/u/t"))
        );
        assert_eq!(
            token_path_from(Some(" /etc/t ".into()), home),
            Some(PathBuf::from("/etc/t"))
        );
        assert_eq!(token_path_from(None, None), None);
    }

    #[test]
    fn env_token_wins_then_file() {
        let dir = env::temp_dir().join(format!("ca-token-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let file = dir.join("api_token");
        fs::write(&file, "from-file\n").unwrap();
        assert_eq!(
            token_from(None, Some(file.clone())).as_deref(),
            Some("from-file")
        );
        assert_eq!(
            token_from(Some(" env ".into()), Some(file.clone())).as_deref(),
            Some("env")
        );
        fs::write(&file, "  \n").unwrap();
        assert_eq!(token_from(None, Some(file.clone())), None);
        assert_eq!(token_from(None, Some(dir.join("missing"))), None);
        let _ = fs::remove_dir_all(&dir);
    }
}
