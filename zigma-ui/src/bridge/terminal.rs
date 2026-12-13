use super::{TerminalChildProcess, UiEvent};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;

pub(super) fn handle_send_terminal_input(
    input: String,
    terminal_slot: &Arc<Mutex<Option<TerminalChildProcess>>>,
) {
    if let Ok(mut slot) = terminal_slot.lock() {
        if let Some(proc) = slot.as_mut() {
            if let Some(stdin) = proc.stdin.as_mut() {
                let _ = stdin.write_all(input.as_bytes());
                let _ = stdin.flush();
            }
        }
    }
}

pub(super) fn handle_interrupt_terminal_process(
    terminal_slot: &Arc<Mutex<Option<TerminalChildProcess>>>,
) {
    if let Ok(mut slot) = terminal_slot.lock() {
        if let Some(proc) = slot.as_mut() {
            if proc.is_pty {
                // Under a real PTY, write ETX (Ctrl+C) so interactive sessions like SSH
                // forward Ctrl+C to the remote foreground job cleanly.
                if let Some(stdin) = proc.stdin.as_mut() {
                    let _ = stdin.write_all(&[0x03]);
                    let _ = stdin.flush();
                }
            }
            #[cfg(unix)]
            if !proc.is_pty {
                let _ = super::send_unix_signal(proc.child.id(), libc::SIGINT);
            }
            #[cfg(not(unix))]
            {
                let _ = proc.child.kill();
            }
        }
    }
}

/// Strips non-SGR terminal control sequences (OSC title updates, bracketed paste, cursor moves)
/// while preserving ANSI SGR color sequences (`\x1b[...m`) for the UI renderer.
pub(crate) fn sanitize_pty_chunk(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = String::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'\r' => {
                i += 1;
            }
            0x07 => {
                // BEL
                i += 1;
            }
            0x1b => {
                if i + 1 < bytes.len() {
                    match bytes[i + 1] {
                        b'[' => {
                            // CSI sequence: ESC [ <params> <final byte 0x40..=0x7E>
                            let start = i;
                            i += 2;
                            while i < bytes.len() && !(0x40..=0x7e).contains(&bytes[i]) {
                                i += 1;
                            }
                            if i < bytes.len() {
                                let final_byte = bytes[i];
                                i += 1;
                                if final_byte == b'm' {
                                    out.push_str(&raw[start..i]);
                                }
                            }
                        }
                        b']' => {
                            // OSC sequence: ESC ] ... (BEL or ESC \)
                            i += 2;
                            while i < bytes.len() {
                                if bytes[i] == 0x07 {
                                    i += 1;
                                    break;
                                }
                                if bytes[i] == 0x1b && i + 1 < bytes.len() && bytes[i + 1] == b'\\'
                                {
                                    i += 2;
                                    break;
                                }
                                i += 1;
                            }
                        }
                        _ => {
                            i += 2;
                        }
                    }
                } else {
                    i += 1;
                }
            }
            _ => {
                if let Some(ch) = raw[i..].chars().next() {
                    out.push(ch);
                    i += ch.len_utf8();
                } else {
                    i += 1;
                }
            }
        }
    }
    out
}

#[cfg(unix)]
fn spawn_with_pty(
    shell: &str,
    command_str: &str,
    cwd: &PathBuf,
) -> std::io::Result<(std::process::Child, std::fs::File, std::fs::File)> {
    use std::os::fd::FromRawFd;
    use std::os::unix::process::CommandExt;

    let mut master_fd: libc::c_int = -1;
    let mut slave_fd: libc::c_int = -1;
    let mut ws = libc::winsize {
        ws_row: 36,
        ws_col: 120,
        ws_xpixel: 0,
        ws_ypixel: 0,
    };

    let rc = unsafe {
        libc::openpty(
            &mut master_fd,
            &mut slave_fd,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            &mut ws,
        )
    };
    if rc != 0 {
        return Err(std::io::Error::last_os_error());
    }

    // Ensure master_fd is not inherited by the child process.
    unsafe {
        let flags = libc::fcntl(master_fd, libc::F_GETFD);
        if flags >= 0 {
            let _ = libc::fcntl(master_fd, libc::F_SETFD, flags | libc::FD_CLOEXEC);
        }
    }

    let mut cmd = Command::new(shell);
    cmd.arg("-c")
        .arg(command_str)
        .current_dir(cwd)
        .env("TERM", "xterm-256color")
        .env("COLORTERM", "truecolor")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    crate::rpc_token::apply_to_command(&mut cmd);

    // SAFETY: pre_exec runs in the forked child before exec; only async-signal-safe
    // POSIX syscalls (setsid, ioctl TIOCSCTTY, dup2, close) are invoked.
    unsafe {
        cmd.pre_exec(move || {
            if libc::setsid() == -1 {
                return Err(std::io::Error::last_os_error());
            }
            if libc::ioctl(slave_fd, libc::TIOCSCTTY as libc::c_ulong, 0) == -1 {
                return Err(std::io::Error::last_os_error());
            }
            if libc::dup2(slave_fd, 0) == -1
                || libc::dup2(slave_fd, 1) == -1
                || libc::dup2(slave_fd, 2) == -1
            {
                return Err(std::io::Error::last_os_error());
            }
            if slave_fd > 2 {
                let _ = libc::close(slave_fd);
            }
            Ok(())
        });
    }

    let child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            unsafe {
                let _ = libc::close(master_fd);
                let _ = libc::close(slave_fd);
            }
            return Err(e);
        }
    };

    // Parent closes slave_fd and duplicates master_fd for concurrent read/write.
    unsafe {
        let _ = libc::close(slave_fd);
    }
    let reader_fd = unsafe { libc::dup(master_fd) };
    if reader_fd < 0 {
        let err = std::io::Error::last_os_error();
        unsafe {
            let _ = libc::close(master_fd);
        }
        return Err(err);
    }
    unsafe {
        let flags = libc::fcntl(reader_fd, libc::F_GETFD);
        if flags >= 0 {
            let _ = libc::fcntl(reader_fd, libc::F_SETFD, flags | libc::FD_CLOEXEC);
        }
    }

    let writer = unsafe { std::fs::File::from_raw_fd(master_fd) };
    let reader = unsafe { std::fs::File::from_raw_fd(reader_fd) };
    Ok((child, writer, reader))
}

pub(super) fn run_terminal_command(
    command_str: String,
    cwd: PathBuf,
    tx: mpsc::Sender<UiEvent>,
    terminal_slot: Arc<Mutex<Option<TerminalChildProcess>>>,
) {
    let trimmed = command_str.trim();
    if trimmed.is_empty() {
        let _ = tx.send(UiEvent::TerminalProcessFinished { exit_code: Some(0) });
        return;
    }

    // Built-in cd command handling
    if trimmed.starts_with("cd ") || trimmed == "cd" {
        let target = if trimmed == "cd" {
            std::env::var("HOME").unwrap_or_else(|_| ".".into())
        } else {
            trimmed[3..].trim().to_string()
        };
        let target_clean = target.trim_matches(|c| c == '\'' || c == '"');
        let new_path = if target_clean.starts_with('/') {
            PathBuf::from(target_clean)
        } else if target_clean == "~" || target_clean.starts_with("~/") {
            if let Ok(home) = std::env::var("HOME") {
                if target_clean == "~" {
                    PathBuf::from(home)
                } else {
                    PathBuf::from(home).join(&target_clean[2..])
                }
            } else {
                PathBuf::from(target_clean)
            }
        } else {
            cwd.join(target_clean)
        };

        if new_path.is_dir() {
            let canonical = new_path.canonicalize().unwrap_or(new_path);
            let _ = tx.send(UiEvent::TerminalOutput {
                text: format!("Changed directory to {}", canonical.display()),
                is_stderr: false,
            });
            let _ = tx.send(UiEvent::TerminalCwdChanged(canonical));
            let _ = tx.send(UiEvent::TerminalProcessFinished { exit_code: Some(0) });
        } else {
            let _ = tx.send(UiEvent::TerminalOutput {
                text: format!("cd: no such file or directory: {}", target_clean),
                is_stderr: true,
            });
            let _ = tx.send(UiEvent::TerminalProcessFinished { exit_code: Some(1) });
        }
        return;
    }

    #[cfg(unix)]
    {
        let shell = std::env::var("SHELL").unwrap_or_else(|_| "/bin/zsh".into());
        match spawn_with_pty(&shell, &command_str, &cwd) {
            Ok((child, writer, mut reader)) => {
                if let Ok(mut slot) = terminal_slot.lock() {
                    *slot = Some(TerminalChildProcess {
                        child,
                        stdin: Some(Box::new(writer)),
                        is_pty: true,
                    });
                }

                let tx_out = tx.clone();
                thread::Builder::new()
                    .name("term-pty-read".into())
                    .spawn(move || {
                        let mut vt = super::terminal_vt::VtScreen::new(36, 120);
                        let mut was_alt = false;
                        let mut buf = [0u8; 4096];
                        loop {
                            match reader.read(&mut buf) {
                                Ok(0) => break,
                                Ok(n) => {
                                    let raw = String::from_utf8_lossy(&buf[..n]);
                                    let _ = vt.feed(&raw);
                                    if vt.alt_screen {
                                        was_alt = true;
                                        let _ = tx_out.send(UiEvent::TerminalAltScreen(Some(
                                            vt.snapshot_lines(),
                                        )));
                                        continue;
                                    }
                                    if was_alt {
                                        was_alt = false;
                                        let _ = tx_out.send(UiEvent::TerminalAltScreen(None));
                                    }
                                    let cleaned = sanitize_pty_chunk(&raw);
                                    if cleaned.is_empty() {
                                        continue;
                                    }
                                    for line in cleaned.split('\n') {
                                        if line.is_empty() {
                                            continue;
                                        }
                                        let _ = tx_out.send(UiEvent::TerminalOutput {
                                            text: line.to_string(),
                                            is_stderr: false,
                                        });
                                    }
                                }
                                Err(_) => break,
                            }
                        }
                        if was_alt {
                            let _ = tx_out.send(UiEvent::TerminalAltScreen(None));
                        }
                    })
                    .ok();

                spawn_wait_thread(terminal_slot, tx);
                return;
            }
            Err(err) => {
                let _ = tx.send(UiEvent::TerminalOutput {
                    text: format!("PTY allocation failed ({err}); falling back to piped stdio..."),
                    is_stderr: true,
                });
            }
        }
    }

    // Fallback piped stdio (Windows or if PTY allocation failed)
    let (shell, arg): (String, &str) = if cfg!(windows) {
        ("cmd.exe".into(), "/C")
    } else {
        (
            std::env::var("SHELL").unwrap_or_else(|_| "/bin/zsh".into()),
            "-c",
        )
    };

    let mut cmd = Command::new(&shell);
    cmd.arg(arg)
        .arg(&command_str)
        .current_dir(&cwd)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    crate::rpc_token::apply_to_command(&mut cmd);

    match cmd.spawn() {
        Ok(mut child) => {
            let stdout = child.stdout.take();
            let stderr = child.stderr.take();
            let stdin = child.stdin.take();

            if let Ok(mut slot) = terminal_slot.lock() {
                *slot = Some(TerminalChildProcess {
                    child,
                    stdin: stdin.map(|s| Box::new(s) as Box<dyn Write + Send>),
                    is_pty: false,
                });
            }

            let tx_out = tx.clone();
            if let Some(stdout) = stdout {
                thread::Builder::new()
                    .name("term-stdout".into())
                    .spawn(move || {
                        let reader = BufReader::new(stdout);
                        for line in reader.lines().map_while(Result::ok) {
                            let _ = tx_out.send(UiEvent::TerminalOutput {
                                text: line,
                                is_stderr: false,
                            });
                        }
                    })
                    .ok();
            }

            let tx_err = tx.clone();
            if let Some(stderr) = stderr {
                thread::Builder::new()
                    .name("term-stderr".into())
                    .spawn(move || {
                        let reader = BufReader::new(stderr);
                        for line in reader.lines().map_while(Result::ok) {
                            let _ = tx_err.send(UiEvent::TerminalOutput {
                                text: line,
                                is_stderr: true,
                            });
                        }
                    })
                    .ok();
            }

            spawn_wait_thread(terminal_slot, tx);
        }
        Err(err) => {
            let _ = tx.send(UiEvent::TerminalOutput {
                text: format!("Failed to spawn process: {err}"),
                is_stderr: true,
            });
            let _ = tx.send(UiEvent::TerminalProcessFinished {
                exit_code: Some(127),
            });
        }
    }
}

fn spawn_wait_thread(
    terminal_slot: Arc<Mutex<Option<TerminalChildProcess>>>,
    tx: mpsc::Sender<UiEvent>,
) {
    thread::Builder::new()
        .name("term-wait".into())
        .spawn(move || {
            let mut exit_code = None;
            loop {
                thread::sleep(std::time::Duration::from_millis(50));
                let mut is_done = false;
                if let Ok(mut slot) = terminal_slot.lock() {
                    if let Some(proc) = slot.as_mut() {
                        match proc.child.try_wait() {
                            Ok(Some(status)) => {
                                exit_code = status.code();
                                is_done = true;
                            }
                            Ok(None) => {}
                            Err(_) => {
                                is_done = true;
                            }
                        }
                    } else {
                        is_done = true;
                    }
                    if is_done {
                        *slot = None;
                        break;
                    }
                }
            }
            let _ = tx.send(UiEvent::TerminalProcessFinished { exit_code });
        })
        .ok();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_pty_chunk_preserves_sgr_colors_and_strips_osc_and_cr() {
        let input = "\x1b]0;user@arch: ~\x07\x1b[?2004h\x1b[32mchyna@arch\x1b[0m: ~$ \r\n";
        let cleaned = sanitize_pty_chunk(input);
        assert_eq!(cleaned, "\x1b[32mchyna@arch\x1b[0m: ~$ \n");
    }

    #[cfg(unix)]
    #[test]
    fn spawn_with_pty_allocates_controlling_tty_for_ssh() {
        let (mut child, _writer, mut reader) = spawn_with_pty(
            "/bin/sh",
            "test -t 0 && test -t 1 && echo PTY_READY",
            &PathBuf::from("."),
        )
        .expect("openpty should succeed");
        let mut out = String::new();
        let mut buf = [0u8; 256];
        loop {
            match reader.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    out.push_str(&String::from_utf8_lossy(&buf[..n]));
                    if out.contains("PTY_READY") {
                        break;
                    }
                }
            }
        }
        let status = child.wait().expect("child should exit");
        assert!(status.success());
        assert!(out.contains("PTY_READY"), "unexpected PTY output: {out:?}");
    }
}
