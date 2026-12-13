//! Shared child-process lifecycle guard for long-lived sidecars and CLI agent subprocesses.
//!
//! Guarantees clean process-tree teardown on normal stop, drop, or panic:
//! - Unix (macOS & Linux): spawns the child in its own process group (`setpgid(0, 0)`),
//!   sets `PR_SET_PDEATHSIG(SIGTERM)` on Linux, and terminates the entire process group
//!   (`-pgid`) with `SIGTERM` → grace wait → `SIGKILL`.
//! - Windows: assigns the child to a job object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`
//!   so closing the job handle (or abnormal editor exit) terminates the whole process tree.
//! - All platforms: tracks active child PIDs in a global registry cleaned up by a
//!   process-wide panic hook installed once on first spawn.

use std::io;
use std::process::{Child, ChildStderr, ChildStdin, ChildStdout, Command, ExitStatus};
use std::sync::{Mutex, Once, OnceLock};
#[cfg(unix)]
use std::thread;
use std::time::Duration;
#[cfg(unix)]
use std::time::Instant;

/// Default grace period between `SIGTERM` and `SIGKILL` on Unix.
pub const DEFAULT_TERMINATE_GRACE: Duration = Duration::from_millis(1500);

/// Guarded child process whose entire process tree is cleaned up on stop, [`Drop`], or panic.
#[derive(Debug)]
pub struct ManagedChild {
    child: Option<Child>,
    last_exit_status: Option<ExitStatus>,
    pid: u32,
    terminated: bool,
    #[cfg(windows)]
    job_handle: Option<WindowsJobObject>,
}

impl ManagedChild {
    /// Spawns `cmd` inside its own process group (Unix) or kill-on-close job object (Windows),
    /// registers its PID for panic cleanup, and returns the managed handle.
    pub fn spawn(cmd: &mut Command) -> io::Result<Self> {
        install_panic_cleanup_hook();

        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            // Put the child in its own process group so termination can signal the whole
            // process tree (-pgid). On Linux, also request SIGTERM if the parent dies.
            unsafe {
                cmd.pre_exec(|| {
                    if libc::setpgid(0, 0) != 0 {
                        return Err(io::Error::last_os_error());
                    }
                    #[cfg(target_os = "linux")]
                    {
                        libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
                    }
                    Ok(())
                });
            }
        }

        let child = cmd.spawn()?;
        let pid = child.id();
        register_active_pid(pid);

        #[cfg(windows)]
        let job_handle = WindowsJobObject::assign_child(&child).ok();

        Ok(Self {
            child: Some(child),
            last_exit_status: None,
            pid,
            terminated: false,
            #[cfg(windows)]
            job_handle,
        })
    }

    /// OS-assigned process identifier (and process group ID on Unix).
    pub fn id(&self) -> u32 {
        self.pid
    }

    /// Returns the cached [`ExitStatus`] if the child has already been observed exiting.
    pub fn last_exit_status(&self) -> Option<ExitStatus> {
        self.last_exit_status
    }

    /// Returns a mutable reference to the child's stdin handle, if piped and still owned.
    pub fn stdin(&mut self) -> Option<&mut ChildStdin> {
        self.child.as_mut().and_then(|c| c.stdin.as_mut())
    }

    /// Takes ownership of the child's stdin handle, if piped.
    pub fn take_stdin(&mut self) -> Option<ChildStdin> {
        self.child.as_mut().and_then(|c| c.stdin.take())
    }

    /// Returns a mutable reference to the child's stdout handle, if piped and still owned.
    pub fn stdout(&mut self) -> Option<&mut ChildStdout> {
        self.child.as_mut().and_then(|c| c.stdout.as_mut())
    }

    /// Takes ownership of the child's stdout handle, if piped.
    pub fn take_stdout(&mut self) -> Option<ChildStdout> {
        self.child.as_mut().and_then(|c| c.stdout.take())
    }

    /// Returns a mutable reference to the child's stderr handle, if piped and still owned.
    pub fn stderr(&mut self) -> Option<&mut ChildStderr> {
        self.child.as_mut().and_then(|c| c.stderr.as_mut())
    }

    /// Takes ownership of the child's stderr handle, if piped.
    pub fn take_stderr(&mut self) -> Option<ChildStderr> {
        self.child.as_mut().and_then(|c| c.stderr.take())
    }

    /// Returns `true` if the direct child process is still running.
    pub fn is_running(&mut self) -> bool {
        if self.terminated || self.last_exit_status.is_some() {
            return false;
        }
        matches!(self.try_wait(), Ok(None))
    }

    /// Non-blocking poll for child exit.
    ///
    /// Once the child exits (and no descendants remain in its process group on Unix),
    /// unregisters its PID from the panic-cleanup registry.
    pub fn try_wait(&mut self) -> io::Result<Option<ExitStatus>> {
        if let Some(status) = self.last_exit_status {
            return Ok(Some(status));
        }
        let Some(child) = self.child.as_mut() else {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                "process not running",
            ));
        };
        match child.try_wait()? {
            Some(status) => {
                self.last_exit_status = Some(status);
                self.mark_clean_if_tree_gone();
                Ok(Some(status))
            }
            None => Ok(None),
        }
    }

    /// Blocks until the direct child process exits and returns its [`ExitStatus`].
    pub fn wait(&mut self) -> io::Result<ExitStatus> {
        if let Some(status) = self.last_exit_status {
            return Ok(status);
        }
        let Some(child) = self.child.as_mut() else {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                "process not running",
            ));
        };
        let status = child.wait()?;
        self.last_exit_status = Some(status);
        self.mark_clean_if_tree_gone();
        Ok(status)
    }

    /// Gracefully terminates the entire child process tree, escalating to a forced kill
    /// after `grace` elapses. Safe to call multiple times.
    pub fn terminate(&mut self, grace: Duration) {
        if self.terminated {
            return;
        }

        #[cfg(unix)]
        {
            let pgid = self.pid as libc::pid_t;
            let mut child = self.child.take();
            let mut child_reaped = self.last_exit_status.is_some();

            if !child_reaped {
                if let Some(c) = child.as_mut() {
                    if let Ok(Some(status)) = c.try_wait() {
                        self.last_exit_status = Some(status);
                        child_reaped = true;
                    }
                } else {
                    child_reaped = true;
                }
            }

            if !child_reaped || process_group_alive(pgid) {
                send_group_signal(pgid, libc::SIGTERM);
                let deadline = Instant::now() + grace;
                loop {
                    if !child_reaped {
                        if let Some(c) = child.as_mut() {
                            match c.try_wait() {
                                Ok(Some(status)) => {
                                    self.last_exit_status = Some(status);
                                    child_reaped = true;
                                }
                                Ok(None) => {}
                                Err(_) => {
                                    child_reaped = true;
                                }
                            }
                        }
                    }
                    if child_reaped && !process_group_alive(pgid) {
                        break;
                    }
                    if Instant::now() >= deadline {
                        break;
                    }
                    thread::sleep(Duration::from_millis(25));
                }

                if !child_reaped || process_group_alive(pgid) {
                    send_group_signal(pgid, libc::SIGKILL);
                    if !child_reaped {
                        if let Some(c) = child.as_mut() {
                            let _ = c.kill();
                            if let Ok(status) = c.wait() {
                                self.last_exit_status = Some(status);
                            }
                        }
                    }
                    // Wait briefly for the kernel to finish tearing down SIGKILLed descendants.
                    let kill_deadline = Instant::now() + Duration::from_millis(250);
                    while process_group_alive(pgid) && Instant::now() < kill_deadline {
                        thread::sleep(Duration::from_millis(10));
                    }
                }
            }
        }

        #[cfg(windows)]
        {
            let _ = grace;
            let had_job = self.job_handle.is_some();
            // Closing the job handle terminates the entire child process tree because
            // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE is set on the job object.
            self.job_handle = None;

            if let Some(mut c) = self.child.take() {
                if !had_job && !matches!(c.try_wait(), Ok(Some(_))) {
                    let _ = c.kill();
                }
                if let Ok(status) = c.wait() {
                    if self.last_exit_status.is_none() {
                        self.last_exit_status = Some(status);
                    }
                }
            }
        }

        #[cfg(not(any(unix, windows)))]
        {
            let _ = grace;
            if let Some(mut c) = self.child.take() {
                let _ = c.kill();
                if let Ok(status) = c.wait() {
                    if self.last_exit_status.is_none() {
                        self.last_exit_status = Some(status);
                    }
                }
            }
        }

        self.terminated = true;
        unregister_active_pid(self.pid);
    }

    /// Terminates the process tree using [`DEFAULT_TERMINATE_GRACE`].
    pub fn stop(&mut self) {
        self.terminate(DEFAULT_TERMINATE_GRACE);
    }

    fn mark_clean_if_tree_gone(&mut self) {
        #[cfg(unix)]
        let tree_gone = !process_group_alive(self.pid as libc::pid_t);
        #[cfg(not(unix))]
        let tree_gone = true;

        if tree_gone {
            self.terminated = true;
            unregister_active_pid(self.pid);
            #[cfg(windows)]
            {
                self.job_handle = None;
            }
        }
    }
}

impl Drop for ManagedChild {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(unix)]
fn send_group_signal(pgid: libc::pid_t, sig: libc::c_int) {
    if pgid > 0 {
        unsafe {
            libc::kill(-pgid, sig);
        }
    }
}

#[cfg(unix)]
fn process_group_alive(pgid: libc::pid_t) -> bool {
    if pgid <= 0 {
        return false;
    }
    let rc = unsafe { libc::kill(-pgid, 0) };
    if rc == 0 {
        return true;
    }
    io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

// ---------------------------------------------------------------------------
// Global active-PID registry + panic hook for abnormal exit cleanup
// ---------------------------------------------------------------------------

fn active_pids() -> &'static Mutex<Vec<u32>> {
    static PIDS: OnceLock<Mutex<Vec<u32>>> = OnceLock::new();
    PIDS.get_or_init(|| Mutex::new(Vec::new()))
}

fn register_active_pid(pid: u32) {
    let mut guard = active_pids().lock().unwrap_or_else(|e| e.into_inner());
    if !guard.contains(&pid) {
        guard.push(pid);
    }
}

fn unregister_active_pid(pid: u32) {
    let mut guard = active_pids().lock().unwrap_or_else(|e| e.into_inner());
    guard.retain(|&p| p != pid);
}

/// Installs the global panic hook (idempotent) that terminates all active managed children.
pub fn install_panic_cleanup_hook() {
    static INSTALLED: Once = Once::new();
    INSTALLED.call_once(|| {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            kill_all_active_children();
            prev(info);
        }));
    });
}

/// Best-effort termination of all registered active managed child process trees.
pub fn kill_all_active_children() {
    let pids: Vec<u32> = {
        let mut guard = active_pids().lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *guard)
    };
    kill_registered_pids_best_effort(&pids);
}

#[cfg(unix)]
fn kill_registered_pids_best_effort(pids: &[u32]) {
    if pids.is_empty() {
        return;
    }
    for &pid in pids {
        send_group_signal(pid as libc::pid_t, libc::SIGTERM);
    }
    let deadline = Instant::now() + Duration::from_millis(100);
    while Instant::now() < deadline
        && pids
            .iter()
            .any(|&pid| process_group_alive(pid as libc::pid_t))
    {
        thread::sleep(Duration::from_millis(10));
    }
    for &pid in pids {
        if process_group_alive(pid as libc::pid_t) {
            send_group_signal(pid as libc::pid_t, libc::SIGKILL);
        }
    }
}

#[cfg(windows)]
fn kill_registered_pids_best_effort(pids: &[u32]) {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{OpenProcess, TerminateProcess, PROCESS_TERMINATE};
    for &pid in pids {
        unsafe {
            let handle = OpenProcess(PROCESS_TERMINATE, 0, pid);
            if !handle.is_null() {
                let _ = TerminateProcess(handle, 1);
                let _ = CloseHandle(handle);
            }
        }
    }
}

#[cfg(not(any(unix, windows)))]
fn kill_registered_pids_best_effort(_pids: &[u32]) {}

// ---------------------------------------------------------------------------
// Windows Job Object (JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE)
// ---------------------------------------------------------------------------

#[cfg(windows)]
#[derive(Debug)]
struct WindowsJobObject {
    handle: windows_sys::Win32::Foundation::HANDLE,
}

#[cfg(windows)]
unsafe impl Send for WindowsJobObject {}

#[cfg(windows)]
impl WindowsJobObject {
    fn assign_child(child: &Child) -> Result<Self, String> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::JobObjects::{
            AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
            SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
            JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        };

        unsafe {
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if job.is_null() {
                return Err("CreateJobObjectW failed".to_string());
            }

            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok = SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                (&mut info as *mut JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            );
            if ok == 0 {
                CloseHandle(job);
                return Err("SetInformationJobObject failed".to_string());
            }

            let assigned = AssignProcessToJobObject(job, child.as_raw_handle());
            if assigned == 0 {
                CloseHandle(job);
                return Err("AssignProcessToJobObject failed".to_string());
            }

            Ok(Self { handle: job })
        }
    }
}

#[cfg(windows)]
impl Drop for WindowsJobObject {
    fn drop(&mut self) {
        unsafe {
            windows_sys::Win32::Foundation::CloseHandle(self.handle);
        }
    }
}

#[cfg(test)]
mod tests {
    #[cfg(unix)]
    use super::*;

    #[cfg(unix)]
    fn pid_alive(pid: libc::pid_t) -> bool {
        if pid <= 0 {
            return false;
        }
        let rc = unsafe { libc::kill(pid, 0) };
        if rc == 0 {
            return true;
        }
        io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
    }

    #[cfg(unix)]
    fn wait_for_pid_file(path: &std::path::Path, timeout: Duration) -> libc::pid_t {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if let Ok(contents) = std::fs::read_to_string(path) {
                if let Ok(pid) = contents.trim().parse::<libc::pid_t>() {
                    if pid > 0 {
                        return pid;
                    }
                }
            }
            thread::sleep(Duration::from_millis(15));
        }
        panic!(
            "timed out waiting for grandchild pid file at {}",
            path.display()
        );
    }

    #[cfg(unix)]
    #[test]
    fn terminate_kills_grandchild_process_tree() {
        let temp = tempfile::tempdir().expect("tempdir");
        let pid_file = temp.path().join("grandchild.pid");
        let script = format!("sleep 60 & echo $! > '{}' ; wait", pid_file.display());

        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg(script);
        let mut child = ManagedChild::spawn(&mut cmd).expect("spawn sh");
        let child_pid = child.id();

        let grandchild_pid = wait_for_pid_file(&pid_file, Duration::from_secs(3));
        assert!(
            pid_alive(grandchild_pid),
            "grandchild {grandchild_pid} should be alive before terminate"
        );
        assert!(
            active_pids()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .contains(&child_pid),
            "child pid should be registered while running"
        );

        child.terminate(Duration::from_millis(500));

        assert!(!child.is_running());
        assert!(
            !pid_alive(grandchild_pid),
            "grandchild {grandchild_pid} should be gone after terminate"
        );
        assert!(
            !active_pids()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .contains(&child_pid),
            "child pid should be unregistered after terminate"
        );
    }

    #[cfg(unix)]
    #[test]
    fn terminate_escalates_to_sigkill_for_sigterm_ignoring_grandchild() {
        let temp = tempfile::tempdir().expect("tempdir");
        let pid_file = temp.path().join("stubborn.pid");
        let script = format!(
            "sh -c 'trap \"\" TERM; echo $$ > \"{}\"; exec sleep 60' & wait",
            pid_file.display()
        );

        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg(script);
        let mut child = ManagedChild::spawn(&mut cmd).expect("spawn sh");

        let grandchild_pid = wait_for_pid_file(&pid_file, Duration::from_secs(3));
        assert!(
            pid_alive(grandchild_pid),
            "stubborn grandchild {grandchild_pid} should be alive before terminate"
        );

        child.terminate(Duration::from_millis(150));

        assert!(!child.is_running());
        assert!(
            !pid_alive(grandchild_pid),
            "stubborn grandchild {grandchild_pid} should be SIGKILLed after grace timeout"
        );
    }

    #[cfg(unix)]
    #[test]
    fn drop_cleans_up_grandchild_process_tree() {
        let temp = tempfile::tempdir().expect("tempdir");
        let pid_file = temp.path().join("drop_grandchild.pid");
        let script = format!("sleep 60 & echo $! > '{}' ; wait", pid_file.display());

        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg(script);
        let child = ManagedChild::spawn(&mut cmd).expect("spawn sh");
        let child_pid = child.id();

        let grandchild_pid = wait_for_pid_file(&pid_file, Duration::from_secs(3));
        assert!(pid_alive(grandchild_pid));

        drop(child);

        assert!(
            !pid_alive(grandchild_pid),
            "grandchild {grandchild_pid} should be gone after ManagedChild drop"
        );
        assert!(!active_pids()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&child_pid));
    }

    #[cfg(unix)]
    #[test]
    fn best_effort_registry_killer_terminates_process_tree() {
        let temp = tempfile::tempdir().expect("tempdir");
        let pid_file = temp.path().join("panic_grandchild.pid");
        let script = format!("sleep 60 & echo $! > '{}' ; wait", pid_file.display());

        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg(script);
        let mut child = ManagedChild::spawn(&mut cmd).expect("spawn sh");
        let child_pid = child.id();

        let grandchild_pid = wait_for_pid_file(&pid_file, Duration::from_secs(3));
        assert!(pid_alive(grandchild_pid));

        // Invoke the panic-hook cleanup helper directly for only this test's PID so
        // sibling tests running in parallel are unaffected.
        kill_registered_pids_best_effort(&[child_pid]);

        let deadline = Instant::now() + Duration::from_secs(2);
        while pid_alive(grandchild_pid) && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(20));
        }
        assert!(
            !pid_alive(grandchild_pid),
            "grandchild {grandchild_pid} should be gone after best-effort group kill"
        );
        let _ = child.wait();
        child.stop();
        assert!(!active_pids()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&child_pid));
    }
}
