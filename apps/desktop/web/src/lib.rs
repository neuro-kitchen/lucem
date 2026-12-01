//! lucem in a browser tab: the entry point only. Everything the app does is `lucem-views` and
//! `lucem-viewmodels`, the same as the desktop's; what differs in a browser is where images come
//! from: the runtime that served the page (`lucem runtime --web`, kitchen's runtime API over
//! WebTransport, Connect where UDP is blocked), or, for a page alone (GitHub Pages), its own
//! engine worker on the files the user picks.
//!
//! Built by `build.sh` (nightly: GPUI's web platform needs it) into `dist/`: `index.html` (a
//! loader that checks the browser and holds the WebTransport shim) and `mt/` (the threaded app).
#![cfg(target_family = "wasm")]

use std::sync::Arc;

use gpui_kit::component::TitleBar;
use gpui_kit::{App, AppContext as _, TitlebarOptions, WindowOptions};
use lucem_views::app::LucemApp;
use lucem_views::data::prefs::Prefs;
use lucem_views::data::store::Store;
use lucem_views::navigation::actions;
use std::rc::Rc;

use futures_util::StreamExt as _;
use kitchen_web::page::{self as web_client, Hello};
use lucem_views::screens::sign_in::SignIn;
use wasm_bindgen::prelude::*;

/// The font the page brings (a browser gives it none).
const FONT: &str = "Adwaita Sans";
/// The engine worker's script, next to the page (built by build.sh into dist/engine/).
const ENGINE_SCRIPT: &str = "./engine/engine-worker.js?module=./lucem_engine_web.js";
/// Where the page keeps its token (from pairing with the server).
const TOKEN_KEY: &str = "lucem-token";

unsafe extern "C" {
    /// Runs the static constructors (GPUI's actions, CubeCL's IR). Named so the linker does not
    /// wrap every export in a call to them (dsp-kitchen measured half a frame spent there).
    fn __wasm_call_ctors();
}

/// The value of `name` in the page's address (`?name=value`), decoded.
fn link_parameter(name: &str) -> Option<String> {
    let search = web_sys::window()?.location().search().ok()?;
    let value =
        search.trim_start_matches('?').split('&').find_map(|pair| pair.strip_prefix(name)?.strip_prefix('='))?;
    js_sys::decode_uri_component(value).ok().map(String::from).filter(|v| !v.is_empty())
}

/// What the loader chose to draw with (`window.lucemWeb.drawing`).
fn backend() -> gpui_kit::web::WebBackendPreference {
    use gpui_kit::web::WebBackendPreference as B;
    let chosen = web_sys::window()
        .and_then(|w| js_sys::Reflect::get(&w, &"lucemWeb".into()).ok())
        .and_then(|web| js_sys::Reflect::get(&web, &"drawing".into()).ok())
        .and_then(|d| d.as_string());
    match chosen.as_deref() {
        Some("webgpu") => B::WebGpu,
        Some("webgl") => B::WebGl,
        _ => B::Auto,
    }
}

fn storage() -> Option<web_sys::Storage> {
    web_sys::window()?.local_storage().ok()?
}

/// The pairing code of the link the page was opened with (`#pair=<code>`), taken out of the
/// address bar.
fn link_code() -> Option<String> {
    let window = web_sys::window()?;
    let hash = window.location().hash().ok()?;
    let code = hash.trim_start_matches('#').split('&').find_map(|p| p.strip_prefix("pair="))?.to_string();
    if let Ok(history) = window.history() {
        let clean = format!(
            "{}{}",
            window.location().pathname().unwrap_or_default(),
            window.location().search().unwrap_or_default()
        );
        let _ = history.replace_state_with_url(&wasm_bindgen::JsValue::NULL, "", Some(&clean));
    }
    (!code.is_empty()).then_some(code)
}

fn kept_token() -> Option<String> {
    storage().and_then(|s| s.get_item(TOKEN_KEY).ok().flatten())
}

/// A name of this browser's own for the server's list of paired clients.
fn browser_name() -> String {
    format!("browser-{:06x}", (js_sys::Math::random() * f64::from(0xff_ffff)) as u32)
}

/// Signs the page in to its server: with the kept token; else (or when the server no longer
/// accepts it: revoked) with a pairing code typed into the app's sign-in form, tried until one
/// works. The form says why a code did not.
/// The page's `host:port`: its served images are `lucem://<host>/…`.
fn page_host() -> String {
    web_sys::window().and_then(|w| w.location().host().ok()).unwrap_or_else(|| "page".into())
}

/// Connects with `hello`; the link (lucem's, named after the page's host) and a new token.
async fn connect(
    info: &kitchen_network::pair::ServeInfo,
    hello: Hello,
) -> Result<(Arc<lucem_views::data::remote::PageLink>, Option<String>), String> {
    let link = web_client::connect(info, hello, true).await?;
    let token = link.new_token().map(str::to_string);
    Ok((lucem_views::data::remote::PageLink::new(link, page_host()), token))
}

async fn sign_in(
    info: &kitchen_network::pair::ServeInfo,
    (window, app): (gpui_kit::AnyWindowHandle, gpui_kit::Entity<LucemApp>),
    cx: &mut gpui_kit::AsyncApp,
) -> Result<Arc<lucem_views::data::remote::PageLink>, String> {
    // The link `lucem runtime` printed (`…/#pair=<code>`): signs in with nothing to type. The code
    // leaves the address bar at once (it is spent anyway)
    if let Some(code) = link_code() {
        let name = browser_name();
        match connect(info, Hello::Code { code: code.clone(), name: name.clone() }).await {
            Ok((link, token)) => {
                if let (Some(token), Some(s)) = (token, storage()) {
                    let _ = s.set_item(TOKEN_KEY, &token);
                }
                return Ok(link);
            }
            Err(e) => log::info!("lucem: the link's code did not sign in ({e})"),
        }
    }
    if let Some(token) = kept_token() {
        match connect(info, Hello::Token(token.clone())).await {
            Ok((link, _)) => return Ok(link),
            Err(e) => {
                log::info!("lucem: the kept sign-in was refused ({e}): pairing again");
                if let Some(s) = storage() {
                    let _ = s.remove_item(TOKEN_KEY);
                }
            }
        }
    }
    let (codes, mut typed) = futures_channel::mpsc::unbounded::<String>();
    let server = info.server.clone().unwrap_or_else(|| "the server".into());
    let on_code: lucem_views::screens::sign_in::OnCode = Rc::new(move |code, _, _| {
        let _ = codes.unbounded_send(code);
    });
    let shell = app.read_with(cx, |a, _| a.shell.clone());
    let form = cx
        .update_window(window, |_, window, cx| {
            let form = cx.new(|cx| SignIn::new(server, on_code, window, cx));
            shell.update(cx, |s, cx| s.set_overlay(Some(form.clone().into()), window, cx));
            form
        })
        .map_err(|e| e.to_string())?;
    let name = browser_name();
    while let Some(code) = typed.next().await {
        match connect(info, Hello::Code { code: code.clone(), name: name.clone() }).await {
            Ok((link, token)) => {
                if let (Some(token), Some(s)) = (token, storage()) {
                    let _ = s.set_item(TOKEN_KEY, &token);
                }
                let _ =
                    cx.update_window(window, |_, window, cx| shell.update(cx, |s, cx| s.set_overlay(None, window, cx)));
                return Ok(link);
            }
            Err(e) => {
                let _ = form.update(cx, |f, cx| f.refused(format!("Not paired: {e}"), cx));
            }
        }
    }
    Err("the sign-in form closed".into())
}

#[wasm_bindgen(start)]
pub fn start() {
    lucem_core::init();
    lucem_app_hist::register();
    // A panic in a page aborts with "unreachable": say what it was first, on the console and on
    // the loader's note
    std::panic::set_hook(Box::new(|info| {
        let text = format!("lucem panicked: {info}");
        console_error(&text);
        // The loader shows it (its own catch would only see "unreachable")
        if let Some(w) = web_sys::window() {
            let _ = js_sys::Reflect::set(&w, &"lucemLastPanic".into(), &text.clone().into());
        }
    }));
    console_log("lucem: start");
    static CONSTRUCTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !CONSTRUCTED.swap(true, std::sync::atomic::Ordering::SeqCst) {
        // SAFETY: the linker's own function; called once, before anything reads a registry
        unsafe { __wasm_call_ctors() };
    }
    console_log("lucem: constructors ran");
    gpui_kit::platform::web_init();
    console_log("lucem: web platform ready");
    // With threads in the build, GPUI's background work (tile reads, which wait for the server)
    // runs on web workers
    let threads = cfg!(target_feature = "atomics");
    let platform = std::rc::Rc::new(gpui_kit::web::WebPlatform::new_with_backend(threads, backend()));
    let application = gpui_kit::Application::with_platform(platform);
    log::info!("lucem: threads in this build: {threads}, drawing: {:?}", backend());
    application.with_assets(lucem_views::ui::assets::app_assets()).run(|cx: &mut App| {
        cx.text_system().add_fonts(vec![std::borrow::Cow::Borrowed(include_bytes!("AdwaitaSans-Regular.ttf").as_slice())]).expect("the font");
        lucem_views::ui::assets::register_brand_fonts(cx);
        gpui_kit::init(cx);
        gpui_kit::component::Theme::global_mut(cx).font_family = FONT.into();
        actions::bind_keys(cx);
        console_log("lucem: application running");
        let store = cx.new(|_| Store::new(Prefs::default(), None));
        let options = WindowOptions { titlebar: Some(TitlebarOptions { title: Some("Lucem".into()), ..TitleBar::title_bar_options() }), ..Default::default() };
        let s = store.clone();
        let window = gpui_kit::open_window(options, cx, |window, cx| cx.new(|cx| LucemApp::new(s, window, cx))).expect("the browser window");
        // Served by `lucem runtime --web`: sign in, then the server menu lists its images; a link
        // can name one (`?open=<path under the data folder>`)
        let s = store.clone();
        cx.spawn(async move |cx| {
            let said = match web_client::serve_info().await {
                Ok(Some(info)) => match sign_in(&info, window, cx).await {
                    Ok(link) => {
                        let w = link.welcome().clone();
                        let host = link.host().to_string();
                        let transport = link.transport();
                        lucem_views::data::remote::set_page_link(link);
                        // The work of the last visit, as it was left (its images are the server's)
                        let _ = s.update(cx, |s, cx| {
                            s.restore_session(cx);
                            s.server_connected(cx);
                        });
                        if let Some(path) = link_parameter("open") {
                            let name = lucem_views::data::remote::remote_name(&host, &path);
                            let _ = s.update(cx, |s, cx| s.open(std::path::PathBuf::from(name), cx));
                        }
                        let runtime = if w.runtime.is_empty() { "no processing on the server".to_string() } else { format!("processing on its {}", w.runtime) };
                        format!("Connected to {} as {} ({}, {transport:?}, {runtime}): Connect to a lucem server… lists its images", w.server_name, w.peer_name, w.permission)
                    }
                    Err(e) => format!("Not connected to the server: {e}"),
                },
                // No server (the docs viewer): the page's own engine reads the files the user picks
                Ok(None) => match web_client::start_worker(ENGINE_SCRIPT).await {
                    Ok((link, why)) => {
                        lucem_views::data::remote::set_page_link(lucem_views::data::remote::PageLink::new(link, "local"));
                        let _ = s.update(cx, |s, cx| s.server_connected(cx));
                        let processing = if why.is_empty() { "processing in this browser".to_string() } else { why };
                        format!("Runs in this browser: Open image… picks a folder or files (read here, never uploaded); {processing}")
                    }
                    Err(e) => format!("The page's engine did not start: {e}"),
                },
                Err(e) => format!("The page could not ask its server: {e}"),
            };
            let _ = s.update(cx, |s, cx| s.set_status(said, cx));
        })
        .detach();
    });
}

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = console, js_name = error)]
    fn console_error(s: &str);
    #[wasm_bindgen(js_namespace = console, js_name = log)]
    fn console_log(s: &str);
}
