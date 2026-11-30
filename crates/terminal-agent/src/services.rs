mod auth;

use std::{
    collections::BTreeMap,
    env,
    fs::{self, File, OpenOptions},
    io::{self, Read, Seek, SeekFrom, Write},
    net::{SocketAddr, TcpStream},
    os::unix::process::CommandExt,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result, anyhow};
use clap::{Parser, Subcommand};
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const OLLAMA_DEFAULT_PORT: u16 = 11434;
const CODEAGENTS_PORT: u16 = 8765;

/// A service log is rotated (one old copy kept) when a start finds it larger.
const LOG_ROTATE_BYTES: u64 = 10 * 1024 * 1024;
/// Block size `logs` reads backwards from the end of a file.
const TAIL_CHUNK: usize = 64 * 1024;

/// How long `stop` / `restart` wait for a service to exit and free its port.
const STOP_TIMEOUT: Duration = Duration::from_secs(10);
/// SIGTERM grace period (inside `STOP_TIMEOUT`) before escalating to SIGKILL.
const TERM_GRACE: Duration = Duration::from_secs(6);
const DAEMON_STOP_TIMEOUT: Duration = Duration::from_secs(3);

/// Daemon respawn backoff: 2 s, 4 s, 8 s, … capped at 5 min.
const BACKOFF_BASE: Duration = Duration::from_secs(2);
const BACKOFF_MAX: Duration = Duration::from_secs(300);
/// A child that stayed up at least this long resets the crash counter.
const HEALTHY_UPTIME: Duration = Duration::from_secs(60);
const DAEMON_TICK: Duration = Duration::from_secs(1);
/// How often the daemon re-checks a port that something else is serving.
const EXTERNAL_RECHECK: Duration = Duration::from_secs(10);

const DAEMON_PID_FILE: &str = "ca-services-daemon.pid";
const BACKEND_HINT: &str = "is the CodeAgents backend running? (codeagents serve / open the app)";

/// Every one of these must appear in a process's command line before
/// ca-services treats a pid from its pid file as "the process it started".
const OLLAMA_MARKERS: &[&str] = &["ollama", "serve"];
const BACKEND_MARKERS: &[&str] = &["codeagents", "serve"];
const DAEMON_MARKERS: &[&str] = &["ca-services", "daemon"];
/// The exact invocation ca-services uses for the backend; lets `stop` adopt a
/// backend started by an older ca-services that did not write pid files yet.
const BACKEND_SPAWN_SIGNATURE: &str = "-m codeagents.cli serve";

#[derive(Parser)]
#[command(name = "ca-services")]
#[command(about = "Run and observe local inference services")]
struct Cli {
    #[command(subcommand)]
    command: CommandKind,

    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    #[arg(long, default_value_t = CODEAGENTS_PORT)]
    port: u16,

    /// Ollama port. Default: the port in $OLLAMA_HOST, else 11434.
    #[arg(long, global = true)]
    ollama_port: Option<u16>,

    /// CodeAgents repository (contains pyproject.toml, .venv, gui/dist).
    #[arg(long, global = true)]
    root: Option<PathBuf>,

    /// Agent workspace (project you edit). Default: ~/.codeagents/launcher.toml or ~/Documents.
    #[arg(long, global = true)]
    workspace: Option<PathBuf>,

    /// Built web UI directory (index.html). Default: <root>/gui/dist when present.
    #[arg(long, global = true)]
    gui_dir: Option<PathBuf>,
}

#[derive(Subcommand)]
enum CommandKind {
    /// Keep services running in a long-lived background process.
    Daemon,
    /// Start Ollama and the CodeAgents API in the background.
    Start,
    /// Stop the services ca-services started (never processes it did not start).
    Stop,
    /// Stop, wait until the ports are free, then start again.
    Restart,
    /// Show ports, process ids, and memory usage.
    Status,
    /// Show installed Ollama models and quick-install registry models.
    Models,
    /// Install a registry model with ollama pull.
    Install { key: String },
    /// Send a plain chat request to the CodeAgents backend.
    Chat {
        prompt: String,
        #[arg(long, default_value = "general")]
        task: String,
    },
    /// Tail service, inference, and runtime request logs.
    Logs {
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },
    /// List all chats from the global registry (~/.codeagents/).
    Chats,
}

#[derive(Debug, Deserialize)]
struct Registry {
    models: BTreeMap<String, RegistryModel>,
}

#[derive(Debug, Deserialize)]
struct RegistryModel {
    display_name: String,
    backend: String,
    runtime_model: String,
    profile: String,
    #[serde(default)]
    #[allow(dead_code)]
    weights_path: String,
    #[serde(default)]
    source: String,
    #[serde(default)]
    notes: String,
}

#[derive(Debug, Deserialize)]
struct ChatResponse {
    answer: String,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    if let Some(root) = &cli.root {
        env::set_current_dir(root)
            .with_context(|| format!("failed to set project root to {}", root.display()))?;
    }
    let workspace = cli.workspace.clone().unwrap_or_else(default_workspace_path);
    let ollama_port = cli.ollama_port.unwrap_or_else(|| {
        env::var("OLLAMA_HOST")
            .ok()
            .and_then(|raw| parse_ollama_host_port(&raw))
            .unwrap_or(OLLAMA_DEFAULT_PORT)
    });
    let services = || {
        Services::new(
            cli.port,
            ollama_port,
            cli.ollama_port.is_some(),
            &workspace,
            cli.gui_dir.as_deref(),
        )
    };
    match cli.command {
        CommandKind::Daemon => run_daemon(&services()?),
        CommandKind::Start => start_services(&services()?, false),
        CommandKind::Stop => stop_services(&services()?),
        CommandKind::Restart => {
            let services = services()?;
            stop_services(&services)?;
            start_services(&services, true)
        }
        CommandKind::Status => print_status(cli.port, ollama_port, services().ok().as_ref()),
        CommandKind::Models => print_models(),
        CommandKind::Install { key } => install_model(&key),
        CommandKind::Chat { prompt, task } => chat(&cli.host, cli.port, &task, &prompt),
        CommandKind::Logs { limit } => print_logs(limit),
        CommandKind::Chats => print_global_chats(),
    }
}

fn default_workspace_path() -> PathBuf {
    let launcher = dirs_home().join(".codeagents").join("launcher.toml");
    fs::read_to_string(launcher)
        .ok()
        .and_then(|raw| launcher_workspace(&raw))
        .unwrap_or_else(|| dirs_home().join("Documents"))
}

fn launcher_workspace(raw: &str) -> Option<PathBuf> {
    raw.lines()
        .map(str::trim)
        .filter(|line| !line.starts_with('#'))
        .filter_map(|line| line.split_once('='))
        .filter(|(key, _)| key.trim() == "workspace")
        .map(|(_, value)| {
            let value = value.trim();
            let path = value
                .strip_prefix('"')
                .and_then(|p| p.strip_suffix('"'))
                .or_else(|| value.strip_prefix('\'').and_then(|p| p.strip_suffix('\'')))
                .unwrap_or(value);
            Path::new(path)
        })
        .find(|path| path.is_absolute())
        .map(Path::to_path_buf)
}

fn resolve_gui_dir(root: &Path, explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return p.join("index.html").is_file().then(|| p.to_path_buf());
    }
    Some(root.join("gui").join("dist")).filter(|p| p.join("index.html").is_file())
}

/// Port from an `OLLAMA_HOST` value, following Ollama's own rules: an explicit
/// port wins; `http://` / `https://` without one mean 80 / 443; a bare host
/// has no port here (the caller falls back to 11434).
fn parse_ollama_host_port(raw: &str) -> Option<u16> {
    let raw = raw.trim();
    if raw.is_empty() {
        return None;
    }
    let (scheme_default, rest) = match raw.split_once("://") {
        Some(("http", rest)) => (Some(80), rest),
        Some(("https", rest)) => (Some(443), rest),
        Some((_, rest)) => (None, rest),
        None => (None, raw),
    };
    let hostport = rest.split('/').next().unwrap_or(rest);
    let explicit = if let Some(bracketed) = hostport.strip_prefix('[') {
        // [::1]:11500
        bracketed
            .split_once(']')
            .and_then(|(_, after)| after.strip_prefix(':'))
            .and_then(|port| port.parse().ok())
    } else {
        match hostport.rsplit_once(':') {
            Some((host, port)) if !host.contains(':') => port.parse().ok(),
            _ => None,
        }
    };
    explicit.or(scheme_default)
}

// ─── Service definitions ────────────────────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ServiceKind {
    Ollama,
    Backend,
    /// Anything else (tests use dummy processes).
    #[cfg_attr(not(test), allow(dead_code))]
    Other,
}

#[derive(Clone, Debug)]
struct ServiceSpec {
    name: String,
    kind: ServiceKind,
    port: u16,
    pid_file: PathBuf,
    log_file: PathBuf,
    program: String,
    args: Vec<String>,
    cwd: PathBuf,
    env: Vec<(String, String)>,
    markers: Vec<String>,
    adopt_signature: Option<String>,
    /// Extra lines printed after a successful spawn.
    notes: Vec<String>,
}

struct Services {
    log_dir: PathBuf,
    ollama: ServiceSpec,
    backend: ServiceSpec,
}

impl Services {
    fn new(
        port: u16,
        ollama_port: u16,
        explicit_ollama_port: bool,
        workspace: &Path,
        gui_dir: Option<&Path>,
    ) -> Result<Self> {
        let root = project_root()?;
        let log_dir = root.join(".codeagents").join("services");
        Ok(Self {
            ollama: ollama_spec(&root, &log_dir, ollama_port, explicit_ollama_port),
            backend: backend_spec(&root, &log_dir, port, workspace, gui_dir),
            log_dir,
        })
    }

    fn specs(&self) -> [&ServiceSpec; 2] {
        [&self.ollama, &self.backend]
    }
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| s.to_string()).collect()
}

fn ollama_spec(root: &Path, log_dir: &Path, port: u16, set_host: bool) -> ServiceSpec {
    // Apple-Silicon-optimized defaults, applied only when the user's
    // environment doesn't already choose a value:
    //   OLLAMA_FLASH_ATTENTION=1   — Metal flash attention (≈10–25%
    //                                tokens/sec speedup on most models).
    //   OLLAMA_KV_CACHE_TYPE=q8_0  — half KV-cache memory at negligible
    //                                quality loss; lets us push num_ctx
    //                                higher without spilling to swap.
    //   OLLAMA_KEEP_ALIVE=30m      — keep recently used model warm so
    //                                follow-up requests don't eat the
    //                                multi-second cold-load latency.
    // A 35B model can occupy over 20 GiB before its context buffers.
    // Serialize requests and keep only one model resident by default.
    let defaults = [
        ("OLLAMA_FLASH_ATTENTION", "1"),
        ("OLLAMA_KV_CACHE_TYPE", "q8_0"),
        ("OLLAMA_KEEP_ALIVE", "30m"),
        ("OLLAMA_NUM_PARALLEL", "1"),
        ("OLLAMA_MAX_LOADED_MODELS", "1"),
    ];
    let mut env_vars: Vec<(String, String)> = defaults
        .iter()
        .filter(|(key, _)| env::var_os(key).is_none())
        .map(|(key, value)| (key.to_string(), value.to_string()))
        .collect();
    if set_host {
        env_vars.push(("OLLAMA_HOST".into(), format!("127.0.0.1:{port}")));
    }
    ServiceSpec {
        name: "ollama".into(),
        kind: ServiceKind::Ollama,
        port,
        pid_file: log_dir.join("ollama.pid"),
        log_file: log_dir.join("ollama.log"),
        program: "ollama".into(),
        args: vec!["serve".into()],
        cwd: root.to_path_buf(),
        env: env_vars,
        markers: strings(OLLAMA_MARKERS),
        adopt_signature: None,
        notes: Vec::new(),
    }
}

fn backend_spec(
    root: &Path,
    log_dir: &Path,
    port: u16,
    workspace: &Path,
    gui_dir: Option<&Path>,
) -> ServiceSpec {
    let venv_python = root.join(".venv").join("bin").join("python");
    let program = if venv_python.exists() {
        venv_python.to_string_lossy().into_owned()
    } else {
        "python3".to_string()
    };
    let mut args = strings(&["-m", "codeagents.cli", "serve", "--host", "127.0.0.1"]);
    args.extend(["--port".to_string(), port.to_string()]);
    args.extend([
        "--workspace".to_string(),
        workspace.to_string_lossy().into_owned(),
    ]);
    let mut notes = vec![format!("  workspace: {}", workspace.display())];
    if let Some(gui) = resolve_gui_dir(root, gui_dir) {
        args.extend(["--gui-dir".to_string(), gui.to_string_lossy().into_owned()]);
        notes.push(format!(
            "  web UI: http://127.0.0.1:{port}/ui/  (static dir: {})",
            gui.display()
        ));
    }
    ServiceSpec {
        name: "codeagents-api".into(),
        kind: ServiceKind::Backend,
        port,
        pid_file: log_dir.join("ca-serve.pid"),
        log_file: log_dir.join("ca-serve.log"),
        program,
        args,
        cwd: root.to_path_buf(),
        env: Vec::new(),
        markers: strings(BACKEND_MARKERS),
        adopt_signature: Some(BACKEND_SPAWN_SIGNATURE.to_string()),
        notes,
    }
}

// ─── Process identity and ownership ─────────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq)]
struct ProcInfo {
    /// `ps` state, e.g. `S`, `Ss`, `Z`.
    state: String,
    /// Start time as printed by `ps -o lstart` (normalised whitespace).
    started: String,
    command: String,
}

impl ProcInfo {
    fn is_zombie(&self) -> bool {
        self.state.starts_with('Z')
    }
}

/// Parse one line of `ps -o stat=,lstart=,command=`
/// (`Ss   Sat Oct 10 01:03:50 2026     /bin/zsh -c …`).
fn parse_ps_info(line: &str) -> Option<ProcInfo> {
    let mut parts = line.split_whitespace();
    let state = parts.next()?.to_string();
    let started: Vec<&str> = parts.by_ref().take(5).collect();
    if started.len() != 5 {
        return None;
    }
    Some(ProcInfo {
        state,
        started: started.join(" "),
        command: parts.collect::<Vec<_>>().join(" "),
    })
}

fn proc_info(pid: u32) -> Option<ProcInfo> {
    let output = Command::new("ps")
        .args(["-o", "stat=,lstart=,command=", "-p", &pid.to_string()])
        // A fixed locale keeps `lstart` in the 5-field English format.
        .env("LC_ALL", "C")
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    parse_ps_info(text.lines().next()?)
}

fn process_running(pid: u32) -> bool {
    proc_info(pid).is_some_and(|info| !info.is_zombie())
}

/// What a pid file says ca-services started.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct PidRecord {
    pid: u32,
    /// `ps -o lstart` of the process right after spawn; guards against pid reuse.
    #[serde(default)]
    started: String,
    #[serde(default)]
    command: String,
}

/// JSON record, or a bare pid (pid files written by older versions).
fn parse_pid_record(raw: &str) -> Option<PidRecord> {
    let raw = raw.trim();
    if let Ok(pid) = raw.parse::<u32>() {
        return (pid > 1).then(|| PidRecord {
            pid,
            started: String::new(),
            command: String::new(),
        });
    }
    serde_json::from_str::<PidRecord>(raw)
        .ok()
        .filter(|record| record.pid > 1)
}

fn read_pid_record(path: &Path) -> Option<PidRecord> {
    parse_pid_record(&fs::read_to_string(path).ok()?)
}

fn write_pid_record(path: &Path, record: &PidRecord) -> Result<()> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)?;
    }
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    fs::write(&tmp, serde_json::to_string(record)?)
        .with_context(|| format!("failed to write {}", tmp.display()))?;
    fs::rename(&tmp, path).with_context(|| format!("failed to write {}", path.display()))?;
    Ok(())
}

/// Remove `path` only if it still names `pid` (another ca-services may have
/// replaced it meanwhile).
fn remove_pid_file_if(path: &Path, pid: u32) {
    if read_pid_record(path).is_some_and(|record| record.pid == pid) {
        let _ = fs::remove_file(path);
    }
}

fn record_for(pid: u32, fallback_command: impl FnOnce() -> String) -> PidRecord {
    match proc_info(pid) {
        Some(info) => PidRecord {
            pid,
            started: info.started,
            command: info.command,
        },
        None => PidRecord {
            pid,
            started: String::new(),
            command: fallback_command(),
        },
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ownership {
    /// The pid is alive and still the process the record describes.
    Owned,
    /// The process is gone (or a zombie).
    Gone,
    /// The pid now belongs to some other process.
    Mismatch,
}

fn cmdline_matches(cmdline: &str, markers: &[impl AsRef<str>]) -> bool {
    !markers.is_empty() && markers.iter().all(|m| cmdline.contains(m.as_ref()))
}

fn check_ownership(
    record: &PidRecord,
    observed: Option<&ProcInfo>,
    markers: &[impl AsRef<str>],
) -> Ownership {
    let Some(info) = observed else {
        return Ownership::Gone;
    };
    if info.is_zombie() {
        return Ownership::Gone;
    }
    if !cmdline_matches(&info.command, markers) {
        return Ownership::Mismatch;
    }
    if !record.started.is_empty() && record.started != info.started {
        return Ownership::Mismatch;
    }
    Ownership::Owned
}

fn owns_process(record: &PidRecord, markers: &[impl AsRef<str>]) -> bool {
    check_ownership(record, proc_info(record.pid).as_ref(), markers) == Ownership::Owned
}

/// Return the managed PID and remove a stale record.
fn owned_pid(pid_file: &Path, markers: &[String]) -> Option<u32> {
    let record = read_pid_record(pid_file)?;
    if owns_process(&record, markers) {
        Some(record.pid)
    } else {
        remove_pid_file_if(pid_file, record.pid);
        None
    }
}

fn is_adoptable_cmdline(cmdline: &str, signature: &str, port: u16) -> bool {
    cmdline.contains(signature) && cmdline.contains(&format!("--port {port}"))
}

/// A backend started by an older ca-services (no pid file yet) still has the
/// exact command line ca-services spawns and answers `/health`; adopting it
/// lets `restart` apply a new workspace right after an upgrade. Ollama is
/// never adopted.
fn adoptable_pid(spec: &ServiceSpec) -> Option<u32> {
    let signature = spec.adopt_signature.as_deref()?;
    if !is_port_busy(spec.port) {
        return None;
    }
    let pid = pids_for_port(spec.port).into_iter().find(|pid| {
        proc_info(*pid).is_some_and(|info| {
            !info.is_zombie() && is_adoptable_cmdline(&info.command, signature, spec.port)
        })
    })?;
    identify(spec)?;
    Some(pid)
}

fn send_signal(pid: u32, signal: i32) -> bool {
    let Ok(pid) = i32::try_from(pid) else {
        return false;
    };
    // Never 0 / -1 / init: those would hit process groups or everything.
    if pid <= 1 {
        return false;
    }
    // SAFETY: kill(2) with a positive pid only signals that process.
    unsafe { libc::kill(pid, signal) == 0 }
}

/// Signal the process group `pid` leads (services are spawned with their own
/// group, so Ollama's runners / the backend's tool subprocesses go too), or
/// just `pid` when it doesn't lead one.
fn signal_tree(pid: u32, signal: i32) -> bool {
    let Ok(raw) = i32::try_from(pid) else {
        return false;
    };
    if raw <= 1 {
        return false;
    }
    // SAFETY: getpgid(2) only reads process state.
    let pgid = unsafe { libc::getpgid(raw) };
    if pgid == raw {
        // SAFETY: a negative pid signals exactly the group led by `raw`.
        unsafe { libc::kill(-raw, signal) == 0 }
    } else {
        send_signal(pid, signal)
    }
}

fn wait_until(deadline: Instant, mut done: impl FnMut() -> bool) -> bool {
    loop {
        if done() {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        thread::sleep(Duration::from_millis(100));
    }
}

// ─── Port probes ────────────────────────────────────────────────────

fn is_port_busy(port: u16) -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    TcpStream::connect_timeout(&addr, Duration::from_millis(500)).is_ok()
}

fn pids_for_port(port: u16) -> Vec<u32> {
    let output = Command::new("lsof")
        .args(["-nP", &format!("-tiTCP:{port}"), "-sTCP:LISTEN"])
        .output();
    let Ok(output) = output else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter_map(|line| line.trim().parse().ok())
        .collect()
}

fn describe_port_holders(port: u16) -> String {
    let pids = pids_for_port(port);
    if pids.is_empty() {
        return "an unknown process".into();
    }
    pids.iter()
        .map(|pid| match proc_info(*pid) {
            Some(info) => format!("pid {pid} ({})", truncate_chars(&info.command, 120)),
            None => format!("pid {pid}"),
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn http_probe(port: u16, path: &str) -> Option<String> {
    let client = Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(2))
        .build()
        .ok()?;
    let response = client
        .get(format!("http://127.0.0.1:{port}{path}"))
        .send()
        .ok()?;
    if !response.status().is_success() {
        return None;
    }
    response.text().ok()
}

/// Version from a CodeAgents `GET /health` body (`{"ok": true, "version": …}`).
fn parse_backend_health(body: &str) -> Option<String> {
    let value: Value = serde_json::from_str(body).ok()?;
    if value.get("ok").and_then(Value::as_bool) != Some(true) {
        return None;
    }
    Some(
        value
            .get("version")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string(),
    )
}

/// Version from Ollama's `GET /api/version` body (`{"version": "0.x"}`).
fn parse_ollama_version(body: &str) -> Option<String> {
    let value: Value = serde_json::from_str(body).ok()?;
    value
        .get("version")
        .and_then(Value::as_str)
        .map(str::to_string)
}

/// Version reported by whatever listens on the spec's port, if it answers
/// like that kind of service.
fn identify(spec: &ServiceSpec) -> Option<String> {
    match spec.kind {
        ServiceKind::Backend => http_probe(spec.port, "/health")
            .as_deref()
            .and_then(parse_backend_health),
        ServiceKind::Ollama => http_probe(spec.port, "/api/version")
            .as_deref()
            .and_then(parse_ollama_version),
        ServiceKind::Other => None,
    }
}

fn kind_label(kind: ServiceKind) -> &'static str {
    match kind {
        ServiceKind::Ollama => "Ollama",
        ServiceKind::Backend => "a CodeAgents backend",
        ServiceKind::Other => "the expected service",
    }
}

// ─── Start / stop ───────────────────────────────────────────────────

enum StartOutcome {
    Spawned(Child),
    /// A process ca-services started is alive (maybe still binding its port).
    Managed {
        pid: u32,
        listening: bool,
    },
    /// The right kind of service already listens, but ca-services didn't start it.
    External {
        version: String,
        holders: String,
    },
    /// Something else holds the port.
    Conflict {
        holders: String,
    },
}

fn start_service(spec: &ServiceSpec) -> Result<StartOutcome> {
    if let Some(pid) = owned_pid(&spec.pid_file, &spec.markers) {
        return Ok(StartOutcome::Managed {
            pid,
            listening: is_port_busy(spec.port),
        });
    }
    if is_port_busy(spec.port) {
        let holders = describe_port_holders(spec.port);
        return Ok(match identify(spec) {
            Some(version) => StartOutcome::External { version, holders },
            None => StartOutcome::Conflict { holders },
        });
    }
    spawn_service(spec).map(StartOutcome::Spawned)
}

fn spawn_service(spec: &ServiceSpec) -> Result<Child> {
    if let Some(dir) = spec.log_file.parent() {
        fs::create_dir_all(dir)?;
    }
    rotate_log(&spec.log_file, LOG_ROTATE_BYTES)
        .with_context(|| format!("failed to rotate {}", spec.log_file.display()))?;
    let log = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&spec.log_file)
        .with_context(|| format!("failed to open {}", spec.log_file.display()))?;
    let log_err = log.try_clone()?;
    let mut cmd = Command::new(&spec.program);
    cmd.args(&spec.args)
        .current_dir(&spec.cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::from(log))
        .stderr(Stdio::from(log_err))
        // Own process group: `stop` can take the service's helpers down with
        // it, and Ctrl+C in the terminal running `ca-services daemon` doesn't.
        .process_group(0);
    for (key, value) in &spec.env {
        cmd.env(key, value);
    }
    let mut child = cmd
        .spawn()
        .with_context(|| format!("failed to spawn {} {}", spec.program, spec.args.join(" ")))?;
    let record = record_for(child.id(), || {
        format!("{} {}", spec.program, spec.args.join(" "))
    });
    if let Err(err) = write_pid_record(&spec.pid_file, &record) {
        // Without a pid file we could never stop it again.
        let _ = child.kill();
        let _ = child.wait();
        return Err(err);
    }
    Ok(child)
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum StopOutcome {
    Stopped {
        pid: u32,
        forced: bool,
        port_free: bool,
    },
    NotRunning,
    /// The port is served by a process ca-services did not start; left alone.
    External {
        holders: String,
    },
}

#[derive(Debug, Clone, Copy)]
struct StopTiming {
    grace: Duration,
    timeout: Duration,
}

const DEFAULT_STOP: StopTiming = StopTiming {
    grace: TERM_GRACE,
    timeout: STOP_TIMEOUT,
};

/// Stop the process ca-services started for `spec`: SIGTERM, wait up to
/// `grace`, then SIGKILL; finally wait (until `timeout`) for the port to
/// free up so a following start can bind it.
fn stop_service(spec: &ServiceSpec, timing: StopTiming) -> StopOutcome {
    let started = Instant::now();
    let deadline = started + timing.timeout;
    let pid = match owned_pid(&spec.pid_file, &spec.markers).or_else(|| adoptable_pid(spec)) {
        Some(pid) => pid,
        None if is_port_busy(spec.port) => {
            return StopOutcome::External {
                holders: describe_port_holders(spec.port),
            };
        }
        None => return StopOutcome::NotRunning,
    };
    let forced = terminate(
        pid,
        signal_tree,
        (started + timing.grace).min(deadline),
        deadline,
    );
    if !process_running(pid) {
        remove_pid_file_if(&spec.pid_file, pid);
    }
    let port_free = wait_until(deadline, || !is_port_busy(spec.port));
    StopOutcome::Stopped {
        pid,
        forced,
        port_free,
    }
}

/// Returns whether SIGTERM needed escalation. The caller owns PID validation and cleanup.
fn terminate(
    pid: u32,
    signal: fn(u32, i32) -> bool,
    term_deadline: Instant,
    deadline: Instant,
) -> bool {
    signal(pid, libc::SIGTERM);
    let exited = || !process_running(pid);
    if wait_until(term_deadline, exited) {
        return false;
    }
    signal(pid, libc::SIGKILL);
    wait_until(
        deadline.max(Instant::now() + Duration::from_secs(1)),
        exited,
    );
    true
}

fn describe_start(spec: &ServiceSpec, outcome: &StartOutcome) -> String {
    let (name, port) = (&spec.name, spec.port);
    match outcome {
        StartOutcome::Spawned(child) => format!("{name}: started pid {} on :{port}", child.id()),
        StartOutcome::Managed {
            pid,
            listening: true,
        } => format!("{name}: already running on :{port} (pid {pid}, started by ca-services)"),
        StartOutcome::Managed {
            pid,
            listening: false,
        } => format!("{name}: starting (pid {pid}, not listening on :{port} yet)"),
        StartOutcome::External { version, holders } => match spec.kind {
            ServiceKind::Ollama => format!(
                "{name}: using the Ollama {version} already listening on :{port} ({holders}); \
                 ca-services did not start it and will not stop it"
            ),
            _ => format!(
                "{name}: {} (version {version}) already listens on :{port} ({holders}) \
                 but was not started by ca-services; left as is",
                kind_label(spec.kind)
            ),
        },
        StartOutcome::Conflict { holders } => format!(
            "{name}: cannot start — :{port} is in use by {holders}, which is not {}",
            kind_label(spec.kind)
        ),
    }
}

fn describe_stop(spec: &ServiceSpec, outcome: &StopOutcome, timing: StopTiming) -> String {
    let (name, port) = (&spec.name, spec.port);
    match outcome {
        StopOutcome::Stopped {
            pid,
            forced,
            port_free,
        } => {
            let mut line = format!("{name}: stopped pid {pid}");
            if *forced {
                line.push_str(&format!(
                    " (SIGKILL after {}s without exiting)",
                    timing.grace.as_secs()
                ));
            }
            if !*port_free {
                line.push_str(&format!(
                    "; :{port} is still busy ({})",
                    describe_port_holders(port)
                ));
            }
            line
        }
        StopOutcome::NotRunning => format!("{name}: not running"),
        StopOutcome::External { holders } => format!(
            "{name}: :{port} is served by {holders}, which ca-services did not start — left running"
        ),
    }
}

fn report_services<'a, T>(
    results: impl IntoIterator<Item = (&'a ServiceSpec, Result<T>)>,
    failure: &str,
    mut report: impl FnMut(&ServiceSpec, T) -> Option<String>,
) -> Result<()> {
    let problems: Vec<_> = results
        .into_iter()
        .filter_map(|(spec, result)| match result {
            Ok(outcome) => report(spec, outcome),
            Err(err) => {
                println!("{}: {failure}: {err:#}", spec.name);
                Some(format!("{}: {err:#}", spec.name))
            }
        })
        .collect();
    if problems.is_empty() {
        Ok(())
    } else {
        Err(anyhow!(problems.join("; ")))
    }
}

fn start_services(services: &Services, restarting: bool) -> Result<()> {
    fs::create_dir_all(&services.log_dir)?;
    let results = services
        .specs()
        .into_iter()
        .map(|spec| (spec, start_service(spec)));
    report_services(results, "failed to start", |spec, outcome| {
        println!("{}", describe_start(spec, &outcome));
        match outcome {
            StartOutcome::Spawned(_) => {
                for note in &spec.notes {
                    println!("{note}");
                }
                None
            }
            StartOutcome::Conflict { .. } => {
                Some(format!("{}: port {} is busy", spec.name, spec.port))
            }
            StartOutcome::External { .. } if restarting && spec.kind == ServiceKind::Backend => {
                Some(format!(
                    "{}: not restarted — stop the backend on :{} yourself, then run restart again",
                    spec.name, spec.port
                ))
            }
            _ => None,
        }
    })
}

fn stop_services(services: &Services) -> Result<()> {
    stop_daemon(&services.log_dir);
    let [ollama, backend] = services.specs();
    // Stop both at once so the overall wait is one timeout.
    let outcomes = thread::scope(|scope| {
        [backend, ollama]
            .map(|spec| (spec, scope.spawn(move || stop_service(spec, DEFAULT_STOP))))
            .map(|(spec, handle)| {
                (
                    spec,
                    handle.join().map_err(|_| anyhow!("stop thread panicked")),
                )
            })
    });
    report_services(outcomes, "stop failed", |spec, outcome| {
        println!("{}", describe_stop(spec, &outcome, DEFAULT_STOP));
        None
    })
}

fn stop_daemon(log_dir: &Path) {
    let pid_file = log_dir.join(DAEMON_PID_FILE);
    let Some(record) = read_pid_record(&pid_file) else {
        return;
    };
    if record.pid == std::process::id() {
        return;
    }
    if owns_process(&record, DAEMON_MARKERS) {
        let deadline = Instant::now() + DAEMON_STOP_TIMEOUT;
        terminate(record.pid, send_signal, deadline, deadline);
        println!("stopped ca-services daemon (pid {})", record.pid);
    }
    remove_pid_file_if(&pid_file, record.pid);
}

// ─── Daemon ─────────────────────────────────────────────────────────

/// Respawn delay after `failures` consecutive crashes (0 → immediately).
fn backoff_delay(failures: u32) -> Duration {
    if failures == 0 {
        return Duration::ZERO;
    }
    let exponent = (failures - 1).min(20);
    BACKOFF_BASE
        .saturating_mul(1u32 << exponent)
        .min(BACKOFF_MAX)
}

/// Crash counter after a child exits: a long healthy run starts over at 1.
fn next_failure_count(previous: u32, uptime: Duration) -> u32 {
    if uptime >= HEALTHY_UPTIME {
        1
    } else {
        previous.saturating_add(1)
    }
}

/// Keeps one service alive: reaps its child, respawns with backoff.
struct Supervisor {
    spec: ServiceSpec,
    child: Option<(Child, Instant)>,
    failures: u32,
    next_attempt: Instant,
    last_note: String,
}

impl Supervisor {
    fn new(spec: ServiceSpec, now: Instant) -> Self {
        Self {
            spec,
            child: None,
            failures: 0,
            next_attempt: now,
            last_note: String::new(),
        }
    }

    fn tick(&mut self, now: Instant, log: &mut dyn FnMut(&str)) {
        if let Some((child, started_at)) = self.child.as_mut() {
            match child.try_wait() {
                Ok(None) => return,
                Ok(Some(status)) => {
                    let pid = child.id();
                    let uptime = now.saturating_duration_since(*started_at);
                    self.child = None;
                    remove_pid_file_if(&self.spec.pid_file, pid);
                    let delay = self.retry_after_failure(now, uptime);
                    log(&format!(
                        "{}: pid {pid} exited ({status}) after {}s; restarting in {}s",
                        self.spec.name,
                        uptime.as_secs(),
                        delay.as_secs()
                    ));
                    return;
                }
                Err(err) => {
                    log(&format!("{}: waitpid failed: {err}", self.spec.name));
                    return;
                }
            }
        }
        if now < self.next_attempt {
            return;
        }
        match start_service(&self.spec) {
            Ok(outcome) => {
                let message = describe_start(&self.spec, &outcome);
                self.note(log, message);
                match outcome {
                    StartOutcome::Spawned(child) => self.child = Some((child, now)),
                    _ => self.next_attempt = now + EXTERNAL_RECHECK,
                }
            }
            Err(err) => {
                let delay = self.retry_after_failure(now, Duration::ZERO);
                log(&format!(
                    "{}: start failed: {err:#}; retrying in {}s",
                    self.spec.name,
                    delay.as_secs()
                ));
            }
        }
    }

    fn retry_after_failure(&mut self, now: Instant, uptime: Duration) -> Duration {
        self.failures = next_failure_count(self.failures, uptime);
        let delay = backoff_delay(self.failures);
        self.next_attempt = now + delay;
        delay
    }

    /// Log only when the message changes, so a port held by someone else
    /// doesn't add a line to daemon.log every few seconds.
    fn note(&mut self, log: &mut dyn FnMut(&str), message: String) {
        if message != self.last_note {
            log(&message);
            self.last_note = message;
        }
    }
}

fn run_daemon(services: &Services) -> Result<()> {
    fs::create_dir_all(&services.log_dir)?;
    let pid_file = services.log_dir.join(DAEMON_PID_FILE);
    let me = std::process::id();
    if let Some(record) = read_pid_record(&pid_file)
        && record.pid != me
        && owns_process(&record, DAEMON_MARKERS)
    {
        println!("ca-services daemon already running with pid {}", record.pid);
        return Ok(());
    }
    write_pid_record(&pid_file, &record_for(me, || "ca-services daemon".into()))?;
    let daemon_log = services.log_dir.join("daemon.log");
    rotate_log(&daemon_log, LOG_ROTATE_BYTES)?;
    println!("ca-services daemon started with pid {me}");
    let mut log = |message: &str| {
        let _ = append_log_line(&daemon_log, message);
    };
    let now = Instant::now();
    let mut supervisors = services
        .specs()
        .map(|spec| Supervisor::new(spec.clone(), now));
    loop {
        let now = Instant::now();
        for supervisor in &mut supervisors {
            supervisor.tick(now, &mut log);
        }
        thread::sleep(DAEMON_TICK);
    }
}

// ─── Logs ───────────────────────────────────────────────────────────

fn rotated_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".1");
    PathBuf::from(name)
}

/// Move `path` to `path.1` (replacing an older one) when it exceeds
/// `max_bytes`. Returns whether it rotated.
fn rotate_log(path: &Path, max_bytes: u64) -> io::Result<bool> {
    match fs::metadata(path) {
        Ok(meta) if meta.len() > max_bytes => {
            fs::rename(path, rotated_path(path))?;
            Ok(true)
        }
        Ok(_) => Ok(false),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(err) => Err(err),
    }
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn append_log_line(path: &Path, message: &str) -> io::Result<()> {
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    writeln!(file, "[{}] {message}", unix_now())
}

fn tail_lines(path: &Path, limit: usize) -> Result<Vec<String>> {
    let mut file = match File::open(path) {
        Ok(file) => file,
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            return Ok(vec!["<missing>".to_string()]);
        }
        Err(err) => {
            return Err(err).with_context(|| format!("failed to open {}", path.display()));
        }
    };
    Ok(tail_from(&mut file, limit, TAIL_CHUNK)?)
}

/// Last `limit` lines of `reader`, read backwards from the end in
/// `chunk`-sized blocks so a large log is never loaded whole.
fn tail_from<R: Read + Seek>(
    reader: &mut R,
    limit: usize,
    chunk: usize,
) -> io::Result<Vec<String>> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let chunk = chunk.max(1) as u64;
    let mut pos = reader.seek(SeekFrom::End(0))?;
    let mut buf: Vec<u8> = Vec::new();
    let mut newlines = 0usize;
    // `limit` whole lines need `limit + 1` newlines in view (the one before
    // the first line plus a possible trailing one) — or the file's start.
    while pos > 0 && newlines <= limit {
        let step = chunk.min(pos);
        pos -= step;
        reader.seek(SeekFrom::Start(pos))?;
        let mut block = vec![0u8; step as usize];
        reader.read_exact(&mut block)?;
        newlines += block.iter().filter(|&&b| b == b'\n').count();
        block.extend_from_slice(&buf);
        buf = block;
    }
    let text = String::from_utf8_lossy(&buf);
    let mut lines: Vec<&str> = text.lines().collect();
    if pos > 0 && !lines.is_empty() {
        // Starts mid-line (or right after a newline we didn't read).
        lines.remove(0);
    }
    let start = lines.len().saturating_sub(limit);
    Ok(lines[start..].iter().map(|line| line.to_string()).collect())
}

fn print_logs(limit: usize) -> Result<()> {
    let root = project_root()?;
    for name in [
        "service_requests.jsonl",
        "inference.jsonl",
        "runtime_requests.jsonl",
        "services/ollama.log",
        "services/ca-serve.log",
        "services/daemon.log",
    ] {
        let path = root.join(".codeagents").join(name);
        println!("== {} ==", path.display());
        for line in tail_lines(&path, limit)? {
            println!("{line}");
        }
        println!();
    }
    // Also show Ollama's native server log (macOS default location)
    let ollama_log = dirs_home().join(".ollama").join("logs").join("server.log");
    if ollama_log.exists() {
        println!("== {} ==", ollama_log.display());
        for line in tail_lines(&ollama_log, limit)? {
            println!("{line}");
        }
        println!();
    }
    Ok(())
}

// ─── Status and other commands ──────────────────────────────────────

fn print_status(port: u16, ollama_port: u16, services: Option<&Services>) -> Result<()> {
    let services_by_port = [
        ("ollama", ollama_port, services.map(|s| &s.ollama)),
        ("codeagents-api", port, services.map(|s| &s.backend)),
    ];
    println!("services:");
    let listeners = services_by_port.map(|(name, port, spec)| {
        let owned = spec.and_then(|spec| owned_pid(&spec.pid_file, &spec.markers));
        let pids = pids_for_port(port);
        print_port_status(name, port, &pids, owned, spec.is_some());
        (name, pids)
    });
    if let Some(services) = services {
        let pid_file = services.log_dir.join(DAEMON_PID_FILE);
        let daemon =
            read_pid_record(&pid_file).filter(|record| owns_process(record, DAEMON_MARKERS));
        match daemon {
            Some(record) => println!("- daemon: running (pid {})", record.pid),
            None => println!("- daemon: not running"),
        }
    }
    println!();
    println!("unified memory by service process RSS:");
    for (name, pids) in listeners {
        print_memory_for_service(name, &pids)?;
    }
    print_vm_stat()?;
    Ok(())
}

fn print_port_status(name: &str, port: u16, pids: &[u32], owned: Option<u32>, tracked: bool) {
    let pid_list = pids
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    match (pids.is_empty(), owned) {
        (true, Some(pid)) => println!("- {name}: starting (pid {pid}, started by ca-services)"),
        (true, None) => println!("- {name}: stopped (:{port})"),
        (false, Some(pid)) => println!(
            "- {name}: running on :{port}, pid(s): {pid_list} (started by ca-services, pid {pid})"
        ),
        (false, None) if tracked => println!(
            "- {name}: running on :{port}, pid(s): {pid_list} (not started by ca-services)"
        ),
        (false, None) => println!("- {name}: running on :{port}, pid(s): {pid_list}"),
    }
}

fn print_models() -> Result<()> {
    let models_dir = ollama_models_dir();
    println!("ollama models dir: {}", models_dir.display());
    println!(
        "ollama models total disk: {}",
        human_bytes(dir_size(&models_dir).unwrap_or(0))
    );
    println!();
    println!("installed:");
    let output = Command::new("ollama").arg("list").output();
    match output {
        Ok(output) if output.status.success() => {
            io::stdout().write_all(&output.stdout)?;
        }
        Ok(output) => {
            io::stderr().write_all(&output.stderr)?;
        }
        Err(error) => {
            println!("ollama list failed: {error}");
        }
    }
    println!();
    println!("quick install:");
    for (key, model) in load_registry()?.models {
        println!(
            "- {key}: {} | {} | {} | profile={} | {}",
            model.display_name, model.backend, model.runtime_model, model.profile, model.notes
        );
    }
    Ok(())
}

fn install_model(key: &str) -> Result<()> {
    let registry = load_registry()?;
    let model = registry
        .models
        .get(key)
        .ok_or_else(|| anyhow!("unknown model key: {key}"))?;
    if model.backend != "ollama" && !model.source.starts_with("ollama:") {
        return Err(anyhow!(
            "only ollama registry models can be installed by this command"
        ));
    }
    println!("installing {} with ollama pull...", model.runtime_model);
    let status = Command::new("ollama")
        .arg("pull")
        .arg(&model.runtime_model)
        .status()
        .context("failed to run ollama pull")?;
    if !status.success() {
        return Err(anyhow!("ollama pull failed"));
    }
    Ok(())
}

fn chat(host: &str, port: u16, task: &str, prompt: &str) -> Result<()> {
    let client = Client::builder().no_proxy().build()?;
    let url = format!("http://{host}:{port}/chat");
    let response = auth::authorize(
        client
            .post(&url)
            .json(&json!({ "task": task, "prompt": prompt })),
    )
    .send()
    .with_context(|| format!("cannot reach {url} — {BACKEND_HINT}"))?;
    let status = response.status();
    let text = response.text()?;
    if !status.is_success() {
        return Err(anyhow!("CodeAgents backend returned {status}: {text}"));
    }
    let parsed: ChatResponse = serde_json::from_str(&text)?;
    println!("{}", parsed.answer);
    Ok(())
}

fn print_global_chats() -> Result<()> {
    let registry_path = dirs_home().join(".codeagents").join("chat_registry.jsonl");
    if !registry_path.exists() {
        println!(
            "No global chat registry found at {}",
            registry_path.display()
        );
        println!("Chats will appear here once you create them with `ca`.");
        return Ok(());
    }
    let raw = fs::read_to_string(&registry_path)?;

    // Build latest state per chat_id
    let mut latest: BTreeMap<String, serde_json::Value> = BTreeMap::new();
    for line in raw.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Ok(entry) = serde_json::from_str::<serde_json::Value>(line)
            && let Some(id) = entry.get("chat_id").and_then(|v| v.as_str())
        {
            latest.insert(id.to_string(), entry);
        }
    }

    if latest.is_empty() {
        println!("No chats registered yet.");
        return Ok(());
    }

    // Sort by timestamp descending
    let mut entries: Vec<_> = latest.values().collect();
    entries.sort_by(|a, b| {
        let ta = a.get("timestamp").and_then(|v| v.as_str()).unwrap_or("");
        let tb = b.get("timestamp").and_then(|v| v.as_str()).unwrap_or("");
        tb.cmp(ta)
    });

    println!("GLOBAL CHATS (all workspaces)");
    println!("───────────────────────────────────────");
    for entry in &entries {
        let id = entry.get("chat_id").and_then(|v| v.as_str()).unwrap_or("?");
        let title = entry
            .get("title")
            .and_then(|v| v.as_str())
            .unwrap_or("Untitled");
        let workspace = entry
            .get("workspace")
            .and_then(|v| v.as_str())
            .unwrap_or("?");
        let msgs = entry
            .get("message_count")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let ts = entry
            .get("timestamp")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let short_ts = if ts.len() > 19 { &ts[..19] } else { ts };
        println!("  {id}  \"{title}\"  msgs={msgs}  {short_ts}");
        println!("    workspace: {workspace}");
    }
    println!("\nTotal: {} chat(s)", entries.len());
    Ok(())
}

fn print_memory_for_service(name: &str, pids: &[u32]) -> Result<()> {
    if pids.is_empty() {
        println!("- {name}: not running");
        return Ok(());
    }
    for pid in pids {
        let ps = Command::new("ps")
            .args(["-o", "pid=,rss=,command=", "-p", &pid.to_string()])
            .output()?;
        let line = String::from_utf8_lossy(&ps.stdout);
        if let Some((pid, rss_kb, command)) = parse_ps_line(&line) {
            println!(
                "- {name}: pid={pid} rss={} cmd={command}",
                human_bytes(rss_kb * 1024)
            );
        }
    }
    Ok(())
}

fn print_vm_stat() -> Result<()> {
    let output = Command::new("vm_stat").output();
    let Ok(output) = output else {
        return Ok(());
    };
    if output.status.success() {
        let text = String::from_utf8_lossy(&output.stdout);
        if let Some(free) = text.lines().find(|line| line.starts_with("Pages free:")) {
            println!("- system: {}", free.trim());
        }
        if let Some(inactive) = text
            .lines()
            .find(|line| line.starts_with("Pages inactive:"))
        {
            println!("- system: {}", inactive.trim());
        }
    }
    Ok(())
}

fn parse_ps_line(line: &str) -> Option<(String, u64, String)> {
    let trimmed = line.trim();
    let mut parts = trimmed.split_whitespace();
    let pid = parts.next()?.to_string();
    let rss_kb = parts.next()?.parse().ok()?;
    let command = parts.collect::<Vec<_>>().join(" ");
    Some((pid, rss_kb, command))
}

fn load_registry() -> Result<Registry> {
    let path = project_root()?.join("config").join("model_registry.toml");
    let raw =
        fs::read_to_string(&path).with_context(|| format!("failed to read {}", path.display()))?;
    Ok(toml::from_str(&raw)?)
}

fn project_root() -> Result<PathBuf> {
    let cwd = env::current_dir()?;
    for dir in cwd.ancestors() {
        if dir.join("pyproject.toml").exists() && dir.join("Cargo.toml").exists() {
            return Ok(dir.to_path_buf());
        }
    }
    Err(anyhow!(
        "run ca-services from the CodeAgents repository (or pass --root)"
    ))
}

fn ollama_models_dir() -> PathBuf {
    if let Ok(path) = env::var("OLLAMA_MODELS") {
        return PathBuf::from(path);
    }
    dirs_home().join(".ollama").join("models")
}

fn dirs_home() -> PathBuf {
    env::var("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("."))
}

fn dir_size(path: &Path) -> Result<u64> {
    if !path.exists() {
        return Ok(0);
    }
    let mut total = 0;
    for entry in fs::read_dir(path)? {
        let entry = entry?;
        let metadata = entry.metadata()?;
        if metadata.is_dir() {
            total += dir_size(&entry.path())?;
        } else {
            total += metadata.len();
        }
    }
    Ok(total)
}

fn human_bytes(bytes: u64) -> String {
    let units = ["B", "KB", "MB", "GB", "TB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit < units.len() - 1 {
        value /= 1024.0;
        unit += 1;
    }
    format!("{value:.1} {}", units[unit])
}

fn truncate_chars(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_string();
    }
    let mut out: String = text.chars().take(max).collect();
    out.push('…');
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    use std::net::TcpListener;
    use std::os::unix::process::ExitStatusExt;

    // ── helpers ──────────────────────────────────────────────────────

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = env::temp_dir().join(format!(
            "ca-services-test-{tag}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    // Process-only fixtures never listen on TCP. Port zero cannot name a listener.
    const NO_LISTENER_PORT: u16 = 0;

    fn dummy_spec(
        dir: &Path,
        port: u16,
        program: &str,
        args: &[&str],
        markers: &[&str],
    ) -> ServiceSpec {
        ServiceSpec {
            name: "dummy".into(),
            kind: ServiceKind::Other,
            port,
            pid_file: dir.join("dummy.pid"),
            log_file: dir.join("dummy.log"),
            program: program.into(),
            args: strings(args),
            cwd: dir.to_path_buf(),
            env: Vec::new(),
            markers: strings(markers),
            adopt_signature: None,
            notes: Vec::new(),
        }
    }

    fn group_member(leader: &Child) -> Child {
        Command::new("sleep")
            .arg("15")
            .process_group(leader.id().try_into().unwrap())
            .spawn()
            .unwrap()
    }

    fn http_server_spec(dir: &Path) -> ServiceSpec {
        dummy_spec(
            dir,
            NO_LISTENER_PORT,
            "python3",
            &[
                "-c",
                concat!(
                    "import http.server\n",
                    "server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), ",
                    "http.server.SimpleHTTPRequestHandler)\n",
                    "print(server.server_port, flush=True)\n",
                    "server.serve_forever()",
                ),
            ],
            &["http.server", "serve_forever"],
        )
    }

    fn await_server_port(spec: &ServiceSpec) -> u16 {
        let mut port = None;
        wait_for("dummy server to bind", Duration::from_secs(15), || {
            port = fs::read_to_string(&spec.log_file)
                .ok()
                .and_then(|log| log.lines().next()?.parse::<u16>().ok());
            port.is_some()
        });
        port.unwrap()
    }

    fn wait_for(what: &str, timeout: Duration, cond: impl FnMut() -> bool) {
        assert!(
            wait_until(Instant::now() + timeout, cond),
            "timed out waiting for {what}"
        );
    }

    fn spawned(outcome: StartOutcome) -> Child {
        match outcome {
            StartOutcome::Spawned(child) => child,
            StartOutcome::Managed { pid, .. } => panic!("expected spawn, got managed pid {pid}"),
            StartOutcome::External { holders, .. } => {
                panic!("expected spawn, got external {holders}")
            }
            StartOutcome::Conflict { holders } => panic!("expected spawn, got conflict {holders}"),
        }
    }

    fn info(state: &str, started: &str, command: &str) -> ProcInfo {
        ProcInfo {
            state: state.into(),
            started: started.into(),
            command: command.into(),
        }
    }

    const QUICK_STOP: StopTiming = StopTiming {
        grace: Duration::from_secs(5),
        timeout: Duration::from_secs(10),
    };

    // ── backoff ──────────────────────────────────────────────────────

    #[test]
    fn backoff_doubles_and_caps() {
        assert_eq!(backoff_delay(0), Duration::ZERO);
        assert_eq!(backoff_delay(1), Duration::from_secs(2));
        assert_eq!(backoff_delay(2), Duration::from_secs(4));
        assert_eq!(backoff_delay(3), Duration::from_secs(8));
        assert_eq!(backoff_delay(8), Duration::from_secs(256));
        assert_eq!(backoff_delay(9), BACKOFF_MAX);
        assert_eq!(backoff_delay(u32::MAX), BACKOFF_MAX);
    }

    #[test]
    fn healthy_uptime_resets_failure_count() {
        assert_eq!(next_failure_count(0, Duration::from_secs(1)), 1);
        assert_eq!(next_failure_count(4, Duration::from_secs(5)), 5);
        assert_eq!(next_failure_count(4, HEALTHY_UPTIME), 1);
        assert_eq!(next_failure_count(u32::MAX, Duration::ZERO), u32::MAX);
    }

    // ── pid files and ownership ──────────────────────────────────────

    #[test]
    fn pid_record_parses_json_and_legacy_bare_pid() {
        let record = PidRecord {
            pid: 4242,
            started: "Sat Oct 10 01:03:50 2026".into(),
            command: "ollama serve".into(),
        };
        let json = serde_json::to_string(&record).unwrap();
        assert_eq!(parse_pid_record(&json), Some(record));
        assert_eq!(
            parse_pid_record(" 777\n"),
            Some(PidRecord {
                pid: 777,
                started: String::new(),
                command: String::new()
            })
        );
        assert_eq!(parse_pid_record(""), None);
        assert_eq!(parse_pid_record("garbage"), None);
        // 0 / 1 would mean "my process group" / init to kill(2).
        assert_eq!(parse_pid_record("0"), None);
        assert_eq!(parse_pid_record("1"), None);
        assert_eq!(parse_pid_record(r#"{"pid": 1}"#), None);
    }

    #[test]
    fn pid_record_roundtrips_through_file_and_conditional_remove() {
        let dir = temp_dir("pidfile");
        let path = dir.join("svc.pid");
        let record = PidRecord {
            pid: 999_999,
            started: "x".into(),
            command: "y".into(),
        };
        write_pid_record(&path, &record).unwrap();
        assert_eq!(read_pid_record(&path), Some(record));
        remove_pid_file_if(&path, 123);
        assert!(path.exists(), "must not remove a file naming another pid");
        remove_pid_file_if(&path, 999_999);
        assert!(!path.exists());
        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn ps_line_parsing() {
        let parsed =
            parse_ps_info("Ss   Sat Oct 10 01:03:50 2026     /opt/homebrew/bin/ollama serve")
                .unwrap();
        assert_eq!(parsed.state, "Ss");
        assert_eq!(parsed.started, "Sat Oct 10 01:03:50 2026");
        assert_eq!(parsed.command, "/opt/homebrew/bin/ollama serve");
        // Single-digit days are space padded by ps.
        let padded = parse_ps_info("S Sat Oct  3 09:00:00 2026 sleep 30").unwrap();
        assert_eq!(padded.started, "Sat Oct 3 09:00:00 2026");
        assert!(parse_ps_info("Z").is_none());
        assert!(parse_ps_info("").is_none());
    }

    #[test]
    fn ownership_requires_live_process_markers_and_start_time() {
        let markers = strings(OLLAMA_MARKERS);
        let started = "Sat Oct 10 01:03:50 2026";
        let record = PidRecord {
            pid: 500,
            started: started.into(),
            command: "ollama serve".into(),
        };
        let ours = info("S", started, "/opt/homebrew/bin/ollama serve");
        assert_eq!(
            check_ownership(&record, Some(&ours), &markers),
            Ownership::Owned
        );
        assert_eq!(check_ownership(&record, None, &markers), Ownership::Gone);
        let zombie = info("Z", started, "(ollama)");
        assert_eq!(
            check_ownership(&record, Some(&zombie), &markers),
            Ownership::Gone
        );
        // Pid reused by an unrelated program.
        let other = info("S", started, "/usr/bin/vim notes.txt");
        assert_eq!(
            check_ownership(&record, Some(&other), &markers),
            Ownership::Mismatch
        );
        // Pid reused by *another* ollama serve (e.g. Ollama.app): the start
        // time gives it away.
        let users_ollama = info(
            "S",
            "Sat Oct 10 07:00:00 2026",
            "/Applications/Ollama.app/Contents/Resources/ollama serve",
        );
        assert_eq!(
            check_ownership(&record, Some(&users_ollama), &markers),
            Ownership::Mismatch
        );
        // Legacy record without a start time: command line only.
        let legacy = PidRecord {
            pid: 500,
            started: String::new(),
            command: String::new(),
        };
        assert_eq!(
            check_ownership(&legacy, Some(&users_ollama), &markers),
            Ownership::Owned
        );
    }

    #[test]
    fn cmdline_markers_and_adoption_signature() {
        let backend = strings(BACKEND_MARKERS);
        assert!(cmdline_matches(
            "/repo/.venv/bin/python -m codeagents.cli serve --host 127.0.0.1 --port 8765",
            &backend
        ));
        assert!(cmdline_matches(
            "/repo/.venv/bin/python /repo/.venv/bin/codeagents serve",
            &backend
        ));
        assert!(!cmdline_matches("python -m http.server 8765", &backend));
        assert!(!cmdline_matches("anything", &[] as &[&str]));

        let cmd = "/repo/.venv/bin/python -m codeagents.cli serve --host 127.0.0.1 --port 8765 --workspace /w";
        assert!(is_adoptable_cmdline(cmd, BACKEND_SPAWN_SIGNATURE, 8765));
        assert!(!is_adoptable_cmdline(cmd, BACKEND_SPAWN_SIGNATURE, 9000));
        assert!(!is_adoptable_cmdline(
            "/repo/.venv/bin/codeagents serve --port 8765",
            BACKEND_SPAWN_SIGNATURE,
            8765
        ));
    }

    #[test]
    fn identity_probes_parse_bodies() {
        assert_eq!(
            parse_backend_health(r#"{"ok": true, "version": "0.4.1"}"#),
            Some("0.4.1".into())
        );
        assert_eq!(
            parse_backend_health(r#"{"ok": true}"#),
            Some("unknown".into())
        );
        assert_eq!(parse_backend_health(r#"{"ok": false}"#), None);
        assert_eq!(parse_backend_health("<html>"), None);
        assert_eq!(
            parse_ollama_version(r#"{"version":"0.12.3"}"#),
            Some("0.12.3".into())
        );
        assert_eq!(parse_ollama_version(r#"{"ok":true}"#), None);
    }

    #[test]
    fn ollama_defaults_to_one_resident_model_and_one_request_slot() {
        let spec = ollama_spec(Path::new("."), Path::new("."), 11434, false);
        for key in ["OLLAMA_NUM_PARALLEL", "OLLAMA_MAX_LOADED_MODELS"] {
            let supplied = spec.env.iter().find(|(name, _)| name == key);
            if env::var_os(key).is_some() {
                assert!(supplied.is_none(), "keep the caller's {key}");
            } else {
                assert_eq!(supplied.map(|(_, value)| value.as_str()), Some("1"), "{key}");
            }
        }
    }

    #[test]
    fn launcher_uses_first_absolute_workspace_with_legacy_quoting() {
        let cases = [
            (
                "  # workspace = /ignored\nworkspace = relative\nworkspace = '/a b/=c'\nworkspace = /later",
                Some("/a b/=c"),
            ),
            ("workspace = \"/a b\"", Some("/a b")),
            ("workspace=/bare", Some("/bare")),
            ("workspace=relative\nother=/ignored", None),
        ];
        for (raw, expected) in cases {
            assert_eq!(launcher_workspace(raw), expected.map(PathBuf::from));
        }
    }

    #[test]
    fn ollama_host_port_parsing() {
        assert_eq!(parse_ollama_host_port("127.0.0.1:11500"), Some(11500));
        assert_eq!(parse_ollama_host_port(":11434"), Some(11434));
        assert_eq!(parse_ollama_host_port("0.0.0.0"), None);
        assert_eq!(parse_ollama_host_port(""), None);
        assert_eq!(
            parse_ollama_host_port("http://localhost:11500/"),
            Some(11500)
        );
        assert_eq!(parse_ollama_host_port("http://example.com"), Some(80));
        assert_eq!(parse_ollama_host_port("https://example.com"), Some(443));
        assert_eq!(parse_ollama_host_port("[::1]:11600"), Some(11600));
        assert_eq!(parse_ollama_host_port("::1"), None);
    }

    // ── logs ─────────────────────────────────────────────────────────

    #[test]
    fn rotate_log_keeps_one_old_copy() {
        let dir = temp_dir("rotate");
        let log = dir.join("svc.log");
        let old = rotated_path(&log);
        assert_eq!(old, dir.join("svc.log.1"));

        assert!(
            !rotate_log(&log, 10).unwrap(),
            "missing file is not an error"
        );
        fs::write(&log, "small").unwrap();
        assert!(!rotate_log(&log, 10).unwrap());
        assert!(log.exists());

        fs::write(&old, "ancient").unwrap();
        fs::write(&log, "0123456789ABCDEF").unwrap();
        assert!(rotate_log(&log, 10).unwrap());
        assert!(!log.exists());
        assert_eq!(fs::read_to_string(&old).unwrap(), "0123456789ABCDEF");
        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn spawn_rotates_an_oversized_log() {
        let dir = temp_dir("spawnrotate");
        let mut spec = dummy_spec(&dir, NO_LISTENER_PORT, "sh", &["-c", "echo fresh"], &["sh"]);
        spec.log_file = dir.join("svc.log");
        let big = vec![b'x'; (LOG_ROTATE_BYTES + 1) as usize];
        fs::write(&spec.log_file, &big).unwrap();
        let mut child = spawn_service(&spec).unwrap();
        child.wait().unwrap();
        assert_eq!(
            fs::metadata(rotated_path(&spec.log_file)).unwrap().len(),
            LOG_ROTATE_BYTES + 1
        );
        assert_eq!(fs::read_to_string(&spec.log_file).unwrap(), "fresh\n");
        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn tail_reads_last_lines_from_the_end() {
        let text = "one\ntwo\nthree\nfour\nfive\n";
        for chunk in [1, 2, 3, 5, 7, 64, 4096] {
            let mut cur = Cursor::new(text.as_bytes());
            assert_eq!(
                tail_from(&mut cur, 2, chunk).unwrap(),
                vec!["four", "five"],
                "chunk {chunk}"
            );
            let mut cur = Cursor::new(text.as_bytes());
            assert_eq!(
                tail_from(&mut cur, 10, chunk).unwrap().len(),
                5,
                "chunk {chunk}"
            );
            // No trailing newline.
            let mut cur = Cursor::new("a\nb\nc".as_bytes());
            assert_eq!(
                tail_from(&mut cur, 2, chunk).unwrap(),
                vec!["b", "c"],
                "chunk {chunk}"
            );
            let mut cur = Cursor::new("a\nb\nc".as_bytes());
            assert_eq!(tail_from(&mut cur, 3, chunk).unwrap(), vec!["a", "b", "c"]);
        }
        let mut empty = Cursor::new(Vec::<u8>::new());
        assert!(tail_from(&mut empty, 5, 4).unwrap().is_empty());
        let mut cur = Cursor::new(text.as_bytes());
        assert!(tail_from(&mut cur, 0, 4).unwrap().is_empty());
        // CRLF and invalid UTF-8 don't break it.
        let mut cur = Cursor::new(b"x\r\n\xff\xfebad\r\nlast\r\n".to_vec());
        let lines = tail_from(&mut cur, 2, 3).unwrap();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].ends_with("bad"));
        assert_eq!(lines[1], "last");
        // Multi-byte characters split across chunk boundaries.
        let mut cur = Cursor::new("привет\nмир\nещё\n".as_bytes());
        assert_eq!(tail_from(&mut cur, 2, 3).unwrap(), vec!["мир", "ещё"]);
    }

    #[test]
    fn tail_lines_on_files() {
        let dir = temp_dir("tail");
        let path = dir.join("big.log");
        let mut body = String::new();
        for i in 0..20_000 {
            body.push_str(&format!("line {i}\n"));
        }
        fs::write(&path, body).unwrap();
        assert_eq!(
            tail_lines(&path, 3).unwrap(),
            vec!["line 19997", "line 19998", "line 19999"]
        );
        assert_eq!(
            tail_lines(&dir.join("nope.log"), 3).unwrap(),
            vec!["<missing>"]
        );
        fs::remove_dir_all(dir).ok();
    }

    // ── real (dummy) processes, kernel-assigned listeners only ────────────────────

    #[test]
    fn start_stop_restart_owned_http_server() {
        let dir = temp_dir("restart");
        let mut spec = http_server_spec(&dir);
        let mut first = spawned(start_service(&spec).unwrap());
        spec.port = await_server_port(&spec);
        assert_eq!(owned_pid(&spec.pid_file, &spec.markers), Some(first.id()));
        // A second start sees our own process, not a stranger.
        match start_service(&spec).unwrap() {
            StartOutcome::Managed { pid, listening } => {
                assert_eq!(pid, first.id());
                assert!(listening);
            }
            _ => panic!("expected Managed"),
        }

        // Stop must release the original listener before the next launch.
        let mut helper = group_member(&first);
        let stopped = stop_service(&spec, QUICK_STOP);
        assert_eq!(
            stopped,
            StopOutcome::Stopped {
                pid: first.id(),
                forced: false,
                port_free: true
            }
        );
        assert!(!spec.pid_file.exists());
        first.wait().unwrap();
        assert_eq!(helper.wait().unwrap().signal(), Some(libc::SIGTERM));
        // The next instance binds its own port atomically too.
        fs::remove_file(&spec.log_file).unwrap();
        spec.port = NO_LISTENER_PORT;
        let mut second = spawned(start_service(&spec).unwrap());
        assert_ne!(second.id(), first.id());
        spec.port = await_server_port(&spec);
        assert_eq!(owned_pid(&spec.pid_file, &spec.markers), Some(second.id()));

        assert!(matches!(
            stop_service(&spec, QUICK_STOP),
            StopOutcome::Stopped {
                port_free: true,
                ..
            }
        ));
        second.wait().unwrap();
        assert_eq!(stop_service(&spec, QUICK_STOP), StopOutcome::NotRunning);
        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn stop_escalates_to_sigkill_for_owned_process_ignoring_sigterm() {
        let dir = temp_dir("sigkill");
        let spec = dummy_spec(
            &dir,
            NO_LISTENER_PORT,
            "python3",
            &[
                "-c",
                "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); \
                 print('ready', flush=True); time.sleep(120)",
            ],
            &["SIG_IGN"],
        );
        let mut child = spawned(start_service(&spec).unwrap());
        wait_for("SIGTERM handler", Duration::from_secs(15), || {
            fs::read_to_string(&spec.log_file).is_ok_and(|log| log.contains("ready"))
        });
        let timing = StopTiming {
            grace: Duration::from_millis(500),
            timeout: Duration::from_secs(5),
        };
        match stop_service(&spec, timing) {
            StopOutcome::Stopped { pid, forced, .. } => {
                assert_eq!(pid, child.id());
                assert!(forced, "should have needed SIGKILL");
            }
            other => panic!("unexpected {other:?}"),
        }
        let status = child.wait().unwrap();
        assert_eq!(status.signal(), Some(libc::SIGKILL));
        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn never_signals_processes_it_does_not_own() {
        let dir = temp_dir("foreign");
        let mut stranger = Command::new("sleep").arg("60").spawn().unwrap();
        let pid = stranger.id();
        let real_start = proc_info(pid).unwrap().started;

        // 1. Pid file names the stranger, but it isn't `ollama serve`.
        let mut spec = dummy_spec(&dir, NO_LISTENER_PORT, "ollama", &["serve"], OLLAMA_MARKERS);
        write_pid_record(
            &spec.pid_file,
            &PidRecord {
                pid,
                started: real_start.clone(),
                command: "ollama serve".into(),
            },
        )
        .unwrap();
        assert_eq!(owned_pid(&spec.pid_file, &spec.markers), None);
        assert!(!spec.pid_file.exists(), "stale pid file is cleared");
        assert_eq!(stop_service(&spec, QUICK_STOP), StopOutcome::NotRunning);

        // 2. Command line matches but the start time doesn't (pid reuse).
        spec.markers = strings(&["sleep"]);
        write_pid_record(
            &spec.pid_file,
            &PidRecord {
                pid,
                started: "Mon Jan 1 00:00:00 2001".into(),
                command: "sleep 60".into(),
            },
        )
        .unwrap();
        assert_eq!(stop_service(&spec, QUICK_STOP), StopOutcome::NotRunning);

        assert!(process_running(pid), "stranger must survive");
        assert_eq!(stranger.try_wait().unwrap(), None);

        // 3. Sanity: with the right record it *is* ours.
        write_pid_record(
            &spec.pid_file,
            &PidRecord {
                pid,
                started: real_start,
                command: "sleep 60".into(),
            },
        )
        .unwrap();
        assert_eq!(owned_pid(&spec.pid_file, &spec.markers), Some(pid));

        stranger.kill().unwrap();
        stranger.wait().unwrap();
        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn daemon_stop_requires_ownership_and_removes_its_record() {
        let dir = temp_dir("daemon-stop");
        let pid_file = dir.join(DAEMON_PID_FILE);
        let mut child = Command::new("python3")
            .args(["-c", "import time; time.sleep(60)", "ca-services", "daemon"])
            .process_group(0)
            .spawn()
            .unwrap();
        let mut record = None;
        wait_for("dummy daemon command line", Duration::from_secs(5), || {
            record = proc_info(child.id())
                .filter(|info| cmdline_matches(&info.command, DAEMON_MARKERS))
                .map(|info| PidRecord {
                    pid: child.id(),
                    started: info.started,
                    command: info.command,
                });
            record.is_some()
        });
        let record = record.unwrap();
        let stale = PidRecord {
            started: "stale".into(),
            ..record.clone()
        };
        write_pid_record(&pid_file, &stale).unwrap();
        stop_daemon(&dir);
        assert!(!pid_file.exists());
        assert!(child.try_wait().unwrap().is_none());

        let mut helper = group_member(&child);
        write_pid_record(&pid_file, &record).unwrap();
        stop_daemon(&dir);
        assert!(!pid_file.exists());
        let exited = wait_until(Instant::now() + Duration::from_secs(1), || {
            child.try_wait().unwrap().is_some()
        });
        if !exited {
            child.kill().unwrap();
        }
        let status = child.wait().unwrap();
        let helper_alive = helper.try_wait().unwrap().is_none();
        if helper_alive {
            helper.kill().unwrap();
        }
        helper.wait().unwrap();
        assert!(exited, "daemon did not exit after stop");
        assert_eq!(status.signal(), Some(libc::SIGTERM));
        assert!(helper_alive, "stop also terminated the daemon's process group");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn busy_port_held_by_someone_else_is_reported_not_killed() {
        let dir = temp_dir("busy");
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let spec = dummy_spec(&dir, port, "false", &[], &["false"]);

        match stop_service(&spec, QUICK_STOP) {
            StopOutcome::External { holders } => assert!(holders.contains("pid")),
            other => panic!("unexpected {other:?}"),
        }
        match start_service(&spec).unwrap() {
            StartOutcome::Conflict { holders } => {
                let message = describe_start(&spec, &StartOutcome::Conflict { holders });
                assert!(message.contains("cannot start"), "{message}");
            }
            _ => panic!("expected Conflict"),
        }
        assert!(!spec.pid_file.exists());
        // Still ours to use.
        assert!(TcpStream::connect(("127.0.0.1", port)).is_ok());
        drop(listener);
        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn supervisor_reaps_and_backs_off() {
        let dir = temp_dir("supervisor");
        let spec = dummy_spec(&dir, NO_LISTENER_PORT, "sh", &["-c", "exit 3"], &["sh"]);
        let t0 = Instant::now();
        let mut supervisor = Supervisor::new(spec, t0);
        let mut lines: Vec<String> = Vec::new();
        let mut log = |message: &str| lines.push(message.to_string());

        supervisor.tick(t0, &mut log);
        let pid = supervisor.child.as_ref().expect("spawned").0.id();
        wait_for("child to exit", Duration::from_secs(10), || {
            proc_info(pid).is_none_or(|info| info.is_zombie())
        });

        let t1 = Instant::now();
        supervisor.tick(t1, &mut log);
        assert!(supervisor.child.is_none(), "exited child is reaped");
        assert_eq!(supervisor.failures, 1);
        assert_eq!(supervisor.next_attempt, t1 + Duration::from_secs(2));
        assert!(proc_info(pid).is_none(), "no zombie left behind");

        // Inside the backoff window nothing is spawned.
        supervisor.tick(t1 + Duration::from_secs(1), &mut log);
        assert!(supervisor.child.is_none());

        // After it, the service is started again.
        supervisor.tick(t1 + Duration::from_secs(3), &mut log);
        let (mut child, _) = supervisor.child.take().expect("respawned");
        child.wait().unwrap();

        assert!(
            lines
                .iter()
                .any(|l| l.contains("exited") && l.contains("restarting in 2s")),
            "{lines:?}"
        );
        fs::remove_dir_all(dir).ok();
    }
}
