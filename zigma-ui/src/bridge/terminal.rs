use super::{TerminalChildProcess, UiEvent};
use std::io::{BufRead, BufReader};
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
                use std::io::Write;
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
            #[cfg(unix)]
            unsafe {
                let _ = libc::kill(proc.child.id() as libc::pid_t, libc::SIGINT);
            }
            #[cfg(not(unix))]
            {
                let _ = proc.child.kill();
            }
        }
    }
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

    let (shell, arg) = if cfg!(windows) {
        ("cmd.exe", "/C")
    } else {
        let sh = std::env::var("SHELL").unwrap_or_else(|_| "/bin/zsh".into());
        (sh.leak() as &str, "-c")
    };

    let mut cmd = Command::new(shell);
    cmd.arg(arg)
        .arg(&command_str)
        .current_dir(&cwd)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    match cmd.spawn() {
        Ok(mut child) => {
            let stdout = child.stdout.take();
            let stderr = child.stderr.take();
            let stdin = child.stdin.take();

            if let Ok(mut slot) = terminal_slot.lock() {
                *slot = Some(TerminalChildProcess { child, stdin });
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

            let slot_clone = Arc::clone(&terminal_slot);
            thread::Builder::new()
                .name("term-wait".into())
                .spawn(move || {
                    let mut exit_code = None;
                    loop {
                        thread::sleep(std::time::Duration::from_millis(50));
                        let mut is_done = false;
                        if let Ok(mut slot) = slot_clone.lock() {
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
