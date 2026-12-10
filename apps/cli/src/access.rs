//! Who may connect to a `lucem runtime`, as dsp-kitchen's `dspk clients` and `dspk pair`: the
//! runtime's authority (`<folder>/.lucem/authority/`) signs each computer a client certificate,
//! presented in the handshake, and lists and revokes them by name.
//!
//! - `lucem clients enroll NAME`: a certificate and key written to a file, handed over;
//! - `lucem clients pair`: a one-time code; with it, `lucem pair` on the computer gets a
//!   certificate for a key it made itself (the key never leaves it), and a page signs in;
//! - `lucem clients list`, `lucem clients revoke NAME`.
//!
//! A code is a secret: shown on the terminal itself or written to a file only this user reads,
//! never to standard output or error (a service manager or a container keeps those); kitchen's
//! admin core (`kitchen_server::admin`) does that for every app.

use std::path::PathBuf;

use kitchen_network::pair::Permission;
use kitchen_server::admin;

use crate::Args;

const USAGE: &str = "lucem clients [--data DIR] [list | enroll NAME [--read] [--out FILE] | pair [--read] [--page URL] [--out FILE] | revoke NAME]";

/// `lucem clients`: the computers and pages the runtime of a folder lets in.
pub(crate) fn clients(mut args: Args) -> Result<(), String> {
    let data = PathBuf::from(args.take_value("--data")?.unwrap_or_else(|| ".".into()));
    let read = args.take_flag("--read");
    let out = args.take_value("--out")?.map(PathBuf::from);
    let page = args.take_value("--page")?.or_else(|| std::env::var("LUCEM_PAGE_URL").ok());
    let permission = if read { Permission::Read } else { Permission::Control };
    let authority = lucem_runtime::serve::authority(&data)?;
    let rest = args.positional_any()?;
    match rest.iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
        [] | ["list"] => {
            for c in authority.clients().map_err(|e| e.to_string())? {
                let state = if c.active() { "active" } else { "revoked" };
                println!("{}\t{}\t{state}", c.name, c.permission);
            }
            Ok(())
        }
        ["enroll", name] => {
            let out = out.unwrap_or_else(|| PathBuf::from(format!("{name}.lucem-identity.pem")));
            if out.exists() {
                return Err(format!(
                    "{} exists: choose another --out (an identity is never overwritten)",
                    out.display()
                ));
            }
            let enrollment = authority.enroll(name, permission).map_err(|e| e.to_string())?;
            enrollment.write(&out).map_err(|e| format!("{}: {e}", out.display()))?;
            eprintln!("enrolled {name} ({permission}): {} holds its certificate and key (mode 0600)", out.display());
            eprintln!(
                "hand it over, then on that computer: lucem pair <url> --identity {} --certificate HEX",
                out.display()
            );
            Ok(())
        }
        ["pair"] => {
            let code = lucem_runtime::serve::pairing_code(&authority, permission)?;
            // One link with the address and the certificate's hash of the runtime serving the
            // folder; a page's own address (--page, behind a proxy) opens the page
            let running = kitchen_server::admin::Running::read(&lucem_runtime::serve::state_dir(&data));
            let text = admin::pairing_text("lucem", &code, &permission.to_string(), page.as_deref(), running.as_ref());
            admin::show_secret(&text, out.as_deref())
        }
        ["revoke", name] => {
            authority.revoke(name).map_err(|e| e.to_string())?;
            eprintln!("revoked {name}: refused from its next connection on");
            Ok(())
        }
        _ => Err(USAGE.into()),
    }
}

/// `lucem pair`: this computer gets a client certificate from a `lucem runtime`, on the runtime's
/// own session:
///
/// - `lucem pair`: asks for the pairing link (`lucem runtime --pair` or `lucem clients pair`
///   printed it), read from the terminal so the code is in neither the shell's history nor the
///   process list;
/// - `lucem pair <url> <code> --certificate HEX`: the three pieces (scripts);
/// - `lucem pair <url> --identity FILE --certificate HEX`: a file `lucem clients enroll` wrote.
///
/// Kept in `~/.config/lucem/servers/`, readable by this user only.
pub(crate) fn pair(mut args: Args) -> Result<(), String> {
    let name = args.take_value("--name")?.unwrap_or_else(admin::computer_name);
    let certificate = args.take_value("--certificate")?;
    let identity = args.take_value("--identity")?.map(PathBuf::from);
    let needs_hash = || "--certificate HEX is required with a URL (`lucem runtime` prints it)".to_string();
    let rest = args.positional_any()?;
    let (server, _) = match (identity, rest.as_slice()) {
        (Some(identity), [url]) => {
            kitchen_server::remotes::keep_file(url, &certificate.ok_or_else(needs_hash)?, &identity)?
        }
        (None, []) => {
            let text = admin::ask_secret("pairing link (from `lucem runtime --pair` or `lucem clients pair`)")?;
            let link = kitchen_network::pair::PairLink::parse(&text).map_err(|e| e.to_string())?;
            eprintln!("pairing with {} as {name}…", link.session_addr());
            kitchen_server::remotes::pair_link(&link, &name)?
        }
        (None, [url, code]) => kitchen_server::remotes::pair(url, &certificate.ok_or_else(needs_hash)?, code, &name)?,
        _ => {
            return Err(
                "lucem pair  (asks for the link) | lucem pair <url> <code> --certificate HEX | lucem pair <url> --identity FILE --certificate HEX"
                    .into(),
            );
        }
    };
    eprintln!("paired with {} ({}); the app lists its images under lucem://{}/", server.name, server.url, server.addr);
    if let Some(identity) = &server.identity {
        eprintln!("this computer's identity: {} (mode 0600)", identity.display());
    }
    Ok(())
}
