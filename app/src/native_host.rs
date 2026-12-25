use crate::orchestrator::{ClientId, OrchestratorEvent};
use radeon_vsr_core::config::default_data_dir;
use radeon_vsr_core::protocol::{
    DaemonToExtension, ExtensionToDaemon, MAX_NATIVE_MESSAGE_BYTES, read_native_frame,
    write_native_frame,
};
use serde::Serialize;
use std::collections::HashMap;
use std::ffi::c_void;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use thiserror::Error;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::mpsc;
use tracing::{debug, info, warn};

pub const NATIVE_HOST_NAME: &str = "com.radeon_vsr.host";
pub const DEFAULT_PIPE_NAME: &str = r"\\.\pipe\radeon-vsr-v1";

/// Stable local development Extension ID derived from extension/manifest.json `"key"`.
pub const DEV_EXTENSION_ID: &str = "hedjgjhcmndhbdfpmlmmcjfolnpnamgh";

#[derive(Debug, Error)]
pub enum NativeHostError {
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Win32 error: {0}")]
    Win32(String),
}

/// Detects if the process was spawned by Chrome/Edge/Brave as a Native Messaging Host.
/// Must be called on line 1 of `main()` before initializing any UI or GPU state.
pub fn is_native_messaging_invocation<I, S>(args: I) -> bool
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    args.into_iter().skip(1).any(|arg| {
        let s = arg.as_ref();
        s.starts_with("chrome-extension://")
            || s.starts_with("extension://")
            || s.starts_with("--parent-window=")
            || s == "--native-host"
    })
}

/// Builds the strict User-SID + SYSTEM SDDL string for the Named Pipe.
/// Format: `D:(A;;GA;;;<USER_SID>)(A;;GA;;;SY)`
pub fn build_user_sid_sddl(user_sid: &str) -> String {
    format!("D:(A;;GA;;;{user_sid})(A;;GA;;;SY)")
}

/// Returns the 3 HKCU registry subkeys for Chrome, Edge, and Brave Native Messaging Hosts.
pub fn native_messaging_registry_keys() -> [&'static str; 3] {
    [
        r"Software\Google\Chrome\NativeMessagingHosts\com.radeon_vsr.host",
        r"Software\Microsoft\Edge\NativeMessagingHosts\com.radeon_vsr.host",
        r"Software\BraveSoftware\Brave-Browser\NativeMessagingHosts\com.radeon_vsr.host",
    ]
}

#[derive(Serialize)]
struct NativeMessagingManifest<'a> {
    name: &'a str,
    description: &'a str,
    path: String,
    #[serde(rename = "type")]
    host_type: &'a str,
    allowed_origins: Vec<String>,
}

/// Writes `%LOCALAPPDATA%\RadeonVSR\com.radeon_vsr.host.json` and registers all 3 HKCU browser keys.
pub fn register_native_messaging_host(
    exe_path: &Path,
    extra_extension_ids: &[String],
) -> Result<PathBuf, NativeHostError> {
    let data_dir = default_data_dir();
    std::fs::create_dir_all(&data_dir)?;
    let manifest_path = data_dir.join(format!("{NATIVE_HOST_NAME}.json"));

    let mut allowed_origins = vec![format!("chrome-extension://{DEV_EXTENSION_ID}/")];
    for id in extra_extension_ids {
        let trimmed = id.trim();
        if !trimmed.is_empty() {
            let origin = format!("chrome-extension://{trimmed}/");
            if !allowed_origins.contains(&origin) {
                allowed_origins.push(origin);
            }
        }
    }

    let manifest = NativeMessagingManifest {
        name: NATIVE_HOST_NAME,
        description: "Radeon VSR Native Messaging Host (Zero-Config)",
        path: exe_path.to_string_lossy().into_owned(),
        host_type: "stdio",
        allowed_origins,
    };

    let json = serde_json::to_string_pretty(&manifest)?;
    let mut tmp = tempfile::NamedTempFile::new_in(&data_dir)?;
    tmp.write_all(json.as_bytes())?;
    tmp.as_file().sync_all()?;
    tmp.persist(&manifest_path)
        .map_err(|e| NativeHostError::Io(e.error))?;

    #[cfg(windows)]
    write_hkcu_native_messaging_keys(&manifest_path)?;

    info!(
        manifest = %manifest_path.display(),
        exe = %exe_path.display(),
        "Registered Native Messaging Host for Chrome, Edge, and Brave"
    );
    Ok(manifest_path)
}

#[cfg(windows)]
fn to_wide_null(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

#[cfg(windows)]
fn write_hkcu_native_messaging_keys(manifest_path: &Path) -> Result<(), NativeHostError> {
    use windows::Win32::Foundation::ERROR_SUCCESS;
    use windows::Win32::System::Registry::{
        HKEY, HKEY_CURRENT_USER, KEY_WRITE, REG_OPTION_NON_VOLATILE, REG_SZ, RegCloseKey,
        RegCreateKeyExW, RegSetValueExW,
    };
    use windows::core::PCWSTR;

    let value_wide = to_wide_null(&manifest_path.to_string_lossy());
    let value_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(value_wide.as_ptr().cast::<u8>(), value_wide.len() * 2)
    };

    for subkey in native_messaging_registry_keys() {
        let subkey_wide = to_wide_null(subkey);
        let mut hkey = HKEY::default();
        let status = unsafe {
            RegCreateKeyExW(
                HKEY_CURRENT_USER,
                PCWSTR(subkey_wide.as_ptr()),
                Some(0),
                PCWSTR::null(),
                REG_OPTION_NON_VOLATILE,
                KEY_WRITE,
                None,
                &mut hkey,
                None,
            )
        };
        if status != ERROR_SUCCESS {
            return Err(NativeHostError::Win32(format!(
                "RegCreateKeyExW failed for {subkey}: {status:?}"
            )));
        }

        let set_status = unsafe {
            RegSetValueExW(hkey, PCWSTR::null(), Some(0), REG_SZ, Some(value_bytes))
        };
        unsafe {
            let _ = RegCloseKey(hkey);
        }
        if set_status != ERROR_SUCCESS {
            return Err(NativeHostError::Win32(format!(
                "RegSetValueExW failed for {subkey}: {set_status:?}"
            )));
        }
    }
    Ok(())
}

pub const WINDOWS_RUN_KEY: &str = r"Software\Microsoft\Windows\CurrentVersion\Run";
pub const STARTUP_VALUE_NAME: &str = "RadeonVSR";

pub fn format_startup_command(exe_path: &Path) -> String {
    format!("\"{}\"", exe_path.to_string_lossy())
}

/// Enables or disables automatic launch on Windows sign-in via HKCU `...\CurrentVersion\Run`.
#[cfg(windows)]
pub fn set_launch_at_startup(enabled: bool, exe_path: &Path) -> Result<(), NativeHostError> {
    use windows::Win32::Foundation::{ERROR_FILE_NOT_FOUND, ERROR_SUCCESS};
    use windows::Win32::System::Registry::{
        HKEY, HKEY_CURRENT_USER, KEY_SET_VALUE, REG_OPTION_NON_VOLATILE, REG_SZ, RegCloseKey,
        RegCreateKeyExW, RegDeleteValueW, RegSetValueExW,
    };
    use windows::core::PCWSTR;

    let subkey_wide = to_wide_null(WINDOWS_RUN_KEY);
    let val_name_wide = to_wide_null(STARTUP_VALUE_NAME);
    let mut hkey = HKEY::default();
    let status = unsafe {
        RegCreateKeyExW(
            HKEY_CURRENT_USER,
            PCWSTR(subkey_wide.as_ptr()),
            Some(0),
            PCWSTR::null(),
            REG_OPTION_NON_VOLATILE,
            KEY_SET_VALUE,
            None,
            &mut hkey,
            None,
        )
    };
    if status != ERROR_SUCCESS {
        return Err(NativeHostError::Win32(format!(
            "RegCreateKeyExW({WINDOWS_RUN_KEY}) failed: {status:?}"
        )));
    }

    let op_status = if enabled {
        let cmd_wide = to_wide_null(&format_startup_command(exe_path));
        let bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(cmd_wide.as_ptr().cast::<u8>(), cmd_wide.len() * 2)
        };
        unsafe {
            RegSetValueExW(
                hkey,
                PCWSTR(val_name_wide.as_ptr()),
                Some(0),
                REG_SZ,
                Some(bytes),
            )
        }
    } else {
        let st = unsafe { RegDeleteValueW(hkey, PCWSTR(val_name_wide.as_ptr())) };
        if st == ERROR_FILE_NOT_FOUND {
            ERROR_SUCCESS
        } else {
            st
        }
    };

    unsafe {
        let _ = RegCloseKey(hkey);
    }

    if op_status != ERROR_SUCCESS {
        return Err(NativeHostError::Win32(format!(
            "Startup registry update failed: {op_status:?}"
        )));
    }
    info!(enabled, exe = %exe_path.display(), "Updated Windows startup registration");
    Ok(())
}

/// Checks whether HKCU `...\CurrentVersion\Run\RadeonVSR` is currently registered.
#[cfg(windows)]
pub fn is_launch_at_startup_enabled() -> bool {
    use windows::Win32::Foundation::ERROR_SUCCESS;
    use windows::Win32::System::Registry::{
        HKEY, HKEY_CURRENT_USER, KEY_QUERY_VALUE, RegCloseKey, RegOpenKeyExW, RegQueryValueExW,
    };
    use windows::core::PCWSTR;

    let subkey_wide = to_wide_null(WINDOWS_RUN_KEY);
    let val_name_wide = to_wide_null(STARTUP_VALUE_NAME);
    let mut hkey = HKEY::default();
    let open = unsafe {
        RegOpenKeyExW(
            HKEY_CURRENT_USER,
            PCWSTR(subkey_wide.as_ptr()),
            Some(0),
            KEY_QUERY_VALUE,
            &mut hkey,
        )
    };
    if open != ERROR_SUCCESS {
        return false;
    }
    let mut cb_data = 0u32;
    let query = unsafe {
        RegQueryValueExW(
            hkey,
            PCWSTR(val_name_wide.as_ptr()),
            None,
            None,
            None,
            Some(&mut cb_data),
        )
    };
    unsafe {
        let _ = RegCloseKey(hkey);
    }
    query == ERROR_SUCCESS && cb_data > 2
}

#[cfg(windows)]
pub fn current_user_sid_string() -> Result<String, NativeHostError> {
    use windows::Win32::Foundation::{CloseHandle, HANDLE, HLOCAL, LocalFree};
    use windows::Win32::Security::Authorization::ConvertSidToStringSidW;
    use windows::Win32::Security::{GetTokenInformation, TOKEN_QUERY, TOKEN_USER, TokenUser};
    use windows::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};
    use windows::core::PWSTR;

    let mut token = HANDLE::default();
    unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) }
        .map_err(|e| NativeHostError::Win32(format!("OpenProcessToken failed: {e}")))?;

    struct HandleGuard(HANDLE);
    impl Drop for HandleGuard {
        fn drop(&mut self) {
            unsafe {
                let _ = CloseHandle(self.0);
            }
        }
    }
    let _guard = HandleGuard(token);

    let mut needed = 0u32;
    let _ = unsafe { GetTokenInformation(token, TokenUser, None, 0, &mut needed) };
    if needed == 0 {
        return Err(NativeHostError::Win32(
            "GetTokenInformation(TokenUser) returned 0 size".to_string(),
        ));
    }

    let mut buffer = vec![0u8; needed as usize];
    unsafe {
        GetTokenInformation(
            token,
            TokenUser,
            Some(buffer.as_mut_ptr().cast::<c_void>()),
            needed,
            &mut needed,
        )
    }
    .map_err(|e| NativeHostError::Win32(format!("GetTokenInformation failed: {e}")))?;

    let token_user = unsafe { &*(buffer.as_ptr().cast::<TOKEN_USER>()) };
    let mut sid_pwstr = PWSTR::null();
    unsafe { ConvertSidToStringSidW(token_user.User.Sid, &mut sid_pwstr) }
        .map_err(|e| NativeHostError::Win32(format!("ConvertSidToStringSidW failed: {e}")))?;

    let sid_str = unsafe { sid_pwstr.to_string() }
        .map_err(|e| NativeHostError::Win32(format!("SID UTF-16 decode error: {e}")))?;
    unsafe {
        let _ = LocalFree(Some(HLOCAL(sid_pwstr.0.cast::<c_void>())));
    }
    Ok(sid_str)
}

#[cfg(windows)]
struct PipeSecurityDescriptor {
    sd: windows::Win32::Security::PSECURITY_DESCRIPTOR,
}

#[cfg(windows)]
impl PipeSecurityDescriptor {
    fn for_current_user() -> Result<Self, NativeHostError> {
        use windows::Win32::Security::Authorization::{
            ConvertStringSecurityDescriptorToSecurityDescriptorW, SDDL_REVISION_1,
        };
        use windows::Win32::Security::PSECURITY_DESCRIPTOR;
        use windows::core::PCWSTR;

        let sid = current_user_sid_string()?;
        let sddl = build_user_sid_sddl(&sid);
        let sddl_wide = to_wide_null(&sddl);

        let mut sd = PSECURITY_DESCRIPTOR::default();
        unsafe {
            ConvertStringSecurityDescriptorToSecurityDescriptorW(
                PCWSTR(sddl_wide.as_ptr()),
                SDDL_REVISION_1,
                &mut sd,
                None,
            )
        }
        .map_err(|e| {
            NativeHostError::Win32(format!(
                "ConvertStringSecurityDescriptorToSecurityDescriptorW failed: {e}"
            ))
        })?;
        Ok(Self { sd })
    }

    fn as_security_attributes(&self) -> windows::Win32::Security::SECURITY_ATTRIBUTES {
        windows::Win32::Security::SECURITY_ATTRIBUTES {
            nLength: std::mem::size_of::<windows::Win32::Security::SECURITY_ATTRIBUTES>() as u32,
            lpSecurityDescriptor: self.sd.0,
            bInheritHandle: windows::core::BOOL(0),
        }
    }
}

#[cfg(windows)]
impl Drop for PipeSecurityDescriptor {
    fn drop(&mut self) {
        if !self.sd.0.is_null() {
            unsafe {
                let _ = windows::Win32::Foundation::LocalFree(Some(
                    windows::Win32::Foundation::HLOCAL(self.sd.0),
                ));
            }
        }
    }
}

/// Hub holding outbound channels to all currently connected browser Native Messaging clients.
#[derive(Clone, Default)]
pub struct ExtensionClientHub {
    clients: Arc<Mutex<HashMap<ClientId, mpsc::UnboundedSender<DaemonToExtension>>>>,
}

impl ExtensionClientHub {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&self, id: ClientId, tx: mpsc::UnboundedSender<DaemonToExtension>) {
        if let Ok(mut map) = self.clients.lock() {
            map.insert(id, tx);
        }
    }

    pub fn remove(&self, id: ClientId) {
        if let Ok(mut map) = self.clients.lock() {
            map.remove(&id);
        }
    }

    pub fn send(&self, id: ClientId, msg: DaemonToExtension) {
        if let Ok(map) = self.clients.lock()
            && let Some(tx) = map.get(&id)
        {
            let _ = tx.send(msg);
        }
    }

    pub fn broadcast(&self, msg: DaemonToExtension) {
        if let Ok(map) = self.clients.lock() {
            for tx in map.values() {
                let _ = tx.send(msg.clone());
            }
        }
    }
}

async fn read_async_frame<R: AsyncReadExt + Unpin>(
    reader: &mut R,
) -> io::Result<Option<ExtensionToDaemon>> {
    let mut len_buf = [0u8; 4];
    match reader.read_exact(&mut len_buf).await {
        Ok(_) => {}
        Err(err) if err.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(err) if err.kind() == io::ErrorKind::BrokenPipe => return Ok(None),
        Err(err) => return Err(err),
    }
    let len = u32::from_le_bytes(len_buf) as usize;
    if len == 0 || len > MAX_NATIVE_MESSAGE_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Invalid frame length: {len}"),
        ));
    }
    let mut payload = vec![0u8; len];
    reader.read_exact(&mut payload).await?;
    let msg: ExtensionToDaemon = serde_json::from_slice(&payload)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    Ok(Some(msg))
}

async fn write_async_frame<W: AsyncWriteExt + Unpin>(
    writer: &mut W,
    msg: &DaemonToExtension,
) -> io::Result<()> {
    let payload =
        serde_json::to_vec(msg).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    if payload.len() > MAX_NATIVE_MESSAGE_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Outbound message exceeds 1 MiB limit",
        ));
    }
    let len_bytes = (payload.len() as u32).to_le_bytes();
    writer.write_all(&len_bytes).await?;
    writer.write_all(&payload).await?;
    writer.flush().await
}

/// Spawns the multi-client Named Pipe server (`PIPE_UNLIMITED_INSTANCES`, `PIPE_REJECT_REMOTE_CLIENTS`, User-SID SDDL).
#[cfg(windows)]
pub fn spawn_pipe_server(
    pipe_name: String,
    hub: ExtensionClientHub,
    events_tx: mpsc::UnboundedSender<OrchestratorEvent>,
) -> Result<tokio::task::JoinHandle<()>, NativeHostError> {
    use tokio::net::windows::named_pipe::{PipeMode, ServerOptions};

    let create_instance = move |first: bool| -> Result<tokio::net::windows::named_pipe::NamedPipeServer, NativeHostError> {
        let sd = PipeSecurityDescriptor::for_current_user()?;
        let mut sa = sd.as_security_attributes();
        let mut opts = ServerOptions::new();
        opts.first_pipe_instance(first)
            .pipe_mode(PipeMode::Byte)
            .reject_remote_clients(true)
            .max_instances(254);
        let server = unsafe {
            opts.create_with_security_attributes_raw(
                &pipe_name,
                (&mut sa as *mut windows::Win32::Security::SECURITY_ATTRIBUTES).cast::<c_void>(),
            )
        }?;
        Ok(server)
    };

    let mut server = create_instance(true)?;
    let next_client_id = Arc::new(AtomicU64::new(1));

    let handle = tokio::spawn(async move {
        loop {
            if let Err(err) = server.connect().await {
                warn!(error = %err, "Named Pipe connect() error");
                tokio::time::sleep(std::time::Duration::from_millis(200)).await;
                continue;
            }

            let connected = server;
            // Immediately create the next listening pipe instance so concurrent browsers never hit busy errors
            match create_instance(false) {
                Ok(next) => server = next,
                Err(err) => {
                    warn!(error = %err, "Failed to create next Named Pipe instance");
                    break;
                }
            }

            let client_id = next_client_id.fetch_add(1, Ordering::Relaxed);
            let hub_clone = hub.clone();
            let events_clone = events_tx.clone();

            tokio::spawn(async move {
                let (mut reader, mut writer) = tokio::io::split(connected);
                let (out_tx, mut out_rx) = mpsc::unbounded_channel::<DaemonToExtension>();

                hub_clone.insert(client_id, out_tx);
                let _ = events_clone.send(OrchestratorEvent::ExtensionConnected { client_id });

                let write_task = tokio::spawn(async move {
                    while let Some(msg) = out_rx.recv().await {
                        if let Err(err) = write_async_frame(&mut writer, &msg).await {
                            debug!(client_id, error = %err, "Pipe write closed");
                            break;
                        }
                    }
                });

                loop {
                    match read_async_frame(&mut reader).await {
                        Ok(Some(msg)) => {
                            let _ = events_clone
                                .send(OrchestratorEvent::ExtensionMessage { client_id, msg });
                        }
                        Ok(None) => break,
                        Err(err) => {
                            debug!(client_id, error = %err, "Pipe read error");
                            break;
                        }
                    }
                }

                hub_clone.remove(client_id);
                write_task.abort();
                let _ = events_clone.send(OrchestratorEvent::ExtensionDisconnected { client_id });
            });
        }
    });

    Ok(handle)
}

/// Runs the lightweight Chrome Native Messaging stdio <-> Named Pipe bridge.
/// CRITICAL INVARIANT: NEVER write log lines to stdout! Only 4-byte LE Native Messaging frames go to stdout.
#[cfg(windows)]
pub fn run_bridge_mode(pipe_name: &str) -> io::Result<()> {
    use std::fs::OpenOptions;
    use std::time::Duration;

    // Retry briefly in case the daemon is still starting up
    let mut pipe_file = None;
    for _ in 0..20 {
        match OpenOptions::new().read(true).write(true).open(pipe_name) {
            Ok(f) => {
                pipe_file = Some(f);
                break;
            }
            Err(_) => std::thread::sleep(Duration::from_millis(100)),
        }
    }

    let pipe_in = match pipe_file {
        Some(f) => f,
        None => {
            // Daemon is not running; emit a clean Suspend/Offline frame or exit so extension retries with backoff.
            let mut stdout = io::stdout().lock();
            let _ = write_native_frame(
                &mut stdout,
                &DaemonToExtension::Suspend {
                    reason: "DaemonNotRunning".to_string(),
                },
            );
            return Ok(());
        }
    };
    let mut pipe_out = pipe_in.try_clone()?;

    // Thread 1: Named Pipe -> Chrome stdout
    let _pipe_to_stdout = std::thread::spawn(move || {
        let mut reader = io::BufReader::new(pipe_in);
        let mut stdout = io::stdout().lock();
        while let Ok(msg) = read_native_frame::<_, DaemonToExtension>(&mut reader) {
            if write_native_frame(&mut stdout, &msg).is_err() {
                break;
            }
        }
        // If the daemon closes the pipe, terminate the bridge immediately so Chrome reconnects cleanly
        std::process::exit(0);
    });

    // Main thread: Chrome stdin -> Named Pipe
    let mut stdin = io::stdin().lock();
    while let Ok(msg) = read_native_frame::<_, ExtensionToDaemon>(&mut stdin) {
        if write_native_frame(&mut pipe_out, &msg).is_err() {
            break;
        }
    }

    // Chrome closed stdin (EOF) or pipe broke: exit immediately so Windows closes both duplicated
    // pipe handles and notifies the daemon with ExtensionDisconnected without blocking on ReadFile.
    drop(pipe_out);
    std::process::exit(0);
}

#[cfg(not(windows))]
pub fn run_bridge_mode(_pipe_name: &str) -> io::Result<()> {
    Ok(())
}

/// Utility helper for blocking read/write tests using raw std Read/Write streams.
#[allow(dead_code)]
pub fn pump_single_frame<R: Read, W: Write>(reader: &mut R, writer: &mut W) -> io::Result<()> {
    let msg: ExtensionToDaemon = read_native_frame(reader)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
    write_native_frame(writer, &msg)
        .map_err(|e| io::Error::new(io::ErrorKind::BrokenPipe, e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_chrome_edge_brave_native_messaging_argv() {
        assert!(is_native_messaging_invocation([
            "radeon-vsr.exe",
            "chrome-extension://abcdefghijklmnopabcdefghijklmnop/"
        ]));
        assert!(is_native_messaging_invocation([
            "radeon-vsr.exe",
            "chrome-extension://abc/",
            "--parent-window=123456"
        ]));
        assert!(is_native_messaging_invocation([
            "radeon-vsr.exe",
            "--native-host"
        ]));
        assert!(!is_native_messaging_invocation(["radeon-vsr.exe"]));
        assert!(!is_native_messaging_invocation([
            "radeon-vsr.exe",
            "--register-native-host"
        ]));
    }

    #[test]
    fn builds_exact_user_sid_sddl_without_owner_rights_or_everyone() {
        let sddl = build_user_sid_sddl("S-1-5-21-123456789-987654321-111111111-1001");
        assert_eq!(
            sddl,
            "D:(A;;GA;;;S-1-5-21-123456789-987654321-111111111-1001)(A;;GA;;;SY)"
        );
        assert!(!sddl.contains("WD"), "SDDL must never grant Everyone (WD)");
        assert!(!sddl.contains("OW"), "SDDL must not rely on brittle OW");
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn named_pipe_server_and_client_roundtrip_with_user_sid_sddl() {
        let sid = current_user_sid_string().expect("current user SID must resolve");
        assert!(sid.starts_with("S-1-"), "unexpected SID format: {sid}");

        let pipe_name = format!(r"\\.\pipe\radeon-vsr-test-{}", std::process::id());
        let hub = ExtensionClientHub::new();
        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();

        let server_handle =
            spawn_pipe_server(pipe_name.clone(), hub.clone(), ev_tx).expect("spawn pipe server");

        let client_pipe = pipe_name.clone();
        let client_task = tokio::task::spawn_blocking(move || {
            let mut file = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&client_pipe)
                .expect("client connect to pipe");

            write_native_frame(
                &mut file,
                &ExtensionToDaemon::Ping {
                    timestamp_ms: 123456,
                },
            )
            .expect("write ping");

            let reply: DaemonToExtension =
                read_native_frame(&mut file).expect("read pong from server");
            reply
        });

        let connected_ev = ev_rx.recv().await.expect("connected event");
        let client_id = match connected_ev {
            OrchestratorEvent::ExtensionConnected { client_id } => client_id,
            other => panic!("Expected ExtensionConnected, got {other:?}"),
        };

        let msg_ev = ev_rx.recv().await.expect("ping message event");
        match msg_ev {
            OrchestratorEvent::ExtensionMessage {
                client_id: cid,
                msg: ExtensionToDaemon::Ping { timestamp_ms },
            } => {
                assert_eq!(cid, client_id);
                assert_eq!(timestamp_ms, 123456);
                hub.send(cid, DaemonToExtension::Pong { timestamp_ms });
            }
            other => panic!("Expected Ping, got {other:?}"),
        }

        let reply = client_task.await.expect("client task");
        assert_eq!(reply, DaemonToExtension::Pong { timestamp_ms: 123456 });

        server_handle.abort();
    }
}
