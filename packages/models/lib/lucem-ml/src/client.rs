//! A plugin in server mode: `<program> serve`, kept alive so its model stays loaded. Blocking:
//! the app calls it off the UI thread.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use crate::protocol::{Event, Request};

pub struct PluginProcess {
    pub program: String,
    /// The runtime it was started on (`LUCEM_BACKEND` given to it; `None`: inherited).
    runtime: Option<String>,
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

/// The compute runtime plugins are started on (`LUCEM_BACKEND` for them), when the program that
/// starts them has chosen one ([`set_plugin_runtime`]); otherwise they inherit the environment.
static PLUGIN_RUNTIME: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

/// Plugins started from now on run on `runtime` (`cuda`, `wgpu`, `cpu`): the app sets its own, so
/// a model never opens a second GPU runtime beside the app's (two runtimes on one GPU share its
/// memory, and the second runs out of it). A server already running on another runtime is
/// restarted on this one at its next request ([`PluginProcess::ensure`]).
pub fn set_plugin_runtime(runtime: Option<&str>) {
    if let Ok(mut r) = PLUGIN_RUNTIME.lock() {
        *r = runtime.map(str::to_string);
    }
}

/// The runtime plugins are started on now ([`set_plugin_runtime`]).
pub fn plugin_runtime() -> Option<String> {
    PLUGIN_RUNTIME.lock().ok().and_then(|r| r.clone())
}

impl PluginProcess {
    /// Starts `program serve` (on the runtime [`set_plugin_runtime`] chose, if any).
    pub fn start(program: &str) -> Result<Self, String> {
        let mut cmd = Command::new(program);
        cmd.arg("serve").stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::inherit());
        let runtime = plugin_runtime();
        if let Some(r) = &runtime {
            cmd.env("LUCEM_BACKEND", r);
        }
        let mut child = cmd.spawn().map_err(|e| format!("{program}: {e}"))?;
        let stdin = child.stdin.take().ok_or("no stdin")?;
        let stdout = BufReader::new(child.stdout.take().ok_or("no stdout")?);
        Ok(Self { program: program.to_string(), runtime, child, stdin, stdout })
    }

    /// The server of `program` in `slot`, started when there is none, when it stopped, or when it
    /// runs on another runtime than the one plugins start on now. A server started before the
    /// host chose its device (or before a switch in Settings) would otherwise stay on the runtime
    /// it inherited, and the one started after it stopped on the new one: two runs of the same
    /// model on two devices.
    pub fn ensure<'a>(slot: &'a mut Option<PluginProcess>, program: &str) -> Result<&'a mut PluginProcess, String> {
        let current = plugin_runtime();
        let keep = slot.as_mut().is_some_and(|p| p.program == program && p.runtime == current && p.alive());
        if !keep {
            // The old one goes first: its model leaves the GPU before the new one loads
            *slot = None;
            *slot = Some(Self::start(program)?);
        }
        slot.as_mut().ok_or_else(|| "the plugin did not start".to_string())
    }

    /// The runtime it was started on (`None`: the environment's).
    pub fn runtime(&self) -> Option<&str> {
        self.runtime.as_deref()
    }

    /// Whether the program is still running.
    pub fn alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    /// Sends a request and reads events until its answer; `progress` sees the progress events.
    pub fn request(
        &mut self,
        req: &Request,
        progress: &mut dyn FnMut(&str, Option<f32>),
    ) -> Result<serde_json::Value, String> {
        let line = serde_json::to_string(req).map_err(|e| e.to_string())?;
        writeln!(self.stdin, "{line}")
            .and_then(|_| self.stdin.flush())
            .map_err(|e| format!("{}: {e}", self.program))?;
        loop {
            let mut buf = String::new();
            let n = self.stdout.read_line(&mut buf).map_err(|e| e.to_string())?;
            if n == 0 {
                return Err(format!("{} stopped (see its messages in the terminal)", self.program));
            }
            let Ok(event) = serde_json::from_str::<Event>(buf.trim()) else { continue };
            match event {
                Event::Progress { stage, fraction } => progress(&stage, fraction),
                Event::Done { result } => return Ok(result),
                Event::Error { message } => return Err(message),
            }
        }
    }
}

impl Drop for PluginProcess {
    fn drop(&mut self) {
        let _ = writeln!(self.stdin, "{}", serde_json::to_string(&Request::Quit).unwrap_or_default());
        let _ = self.stdin.flush();
        // A server busy with a long request is not waited for
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    /// A stand-in plugin: answers every request with the `LUCEM_BACKEND` it was started with.
    fn fake_plugin() -> String {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("lucem-ml-client-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("lucem-ml-fake");
        let script = "#!/bin/sh\nwhile read -r line; do\n  case \"$line\" in *quit*) exit 0;; esac\n  echo \"{\\\"event\\\":\\\"done\\\",\\\"result\\\":\\\"${LUCEM_BACKEND:-inherited}\\\"}\"\ndone\n";
        std::fs::write(&path, script).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path.to_string_lossy().into_owned()
    }

    /// A server is kept between requests on the same runtime and restarted on the new one after
    /// the host switches: every run of a model goes to the device the host chose.
    #[test]
    fn a_server_follows_the_runtime_chosen() {
        let program = fake_plugin();
        let mut slot = None;
        let ask = |slot: &mut Option<PluginProcess>| {
            PluginProcess::ensure(slot, &program).unwrap().request(&Request::Info, &mut |_, _| {}).unwrap()
        };
        set_plugin_runtime(Some("cuda"));
        assert_eq!(ask(&mut slot), "cuda");
        let pid = slot.as_ref().unwrap().child.id();
        assert_eq!(ask(&mut slot), "cuda", "the second run goes to the same device");
        assert_eq!(slot.as_ref().unwrap().child.id(), pid, "and to the same server");
        set_plugin_runtime(Some("wgpu"));
        assert_eq!(ask(&mut slot), "wgpu", "after a switch the server is restarted on the new runtime");
        assert_ne!(slot.as_ref().unwrap().child.id(), pid);
        // A server that stopped is started again, on the runtime chosen
        slot.as_mut().unwrap().child.kill().unwrap();
        let _ = slot.as_mut().unwrap().child.wait();
        assert_eq!(ask(&mut slot), "wgpu");
        set_plugin_runtime(None);
    }
}
