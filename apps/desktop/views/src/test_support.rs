//! The headless app for UI tests (dsp-kitchen's harness): the real app in a test window, a
//! built-in sample image (no data files). The core's tests use it, and so do the plugins'
//! (`lucem-app-core` with its `test-support` feature).

use std::time::Duration;

use gpui_kit::test::TestWindowExt as _;
use gpui_kit::{
    AnyWindowHandle, AppContext as _, Bounds, Entity, Point, TestAppContext, WindowBounds, WindowOptions, px, size,
};

use crate::app::LucemApp;
use crate::data::prefs::Prefs;
use crate::data::store::Store;

/// Opens the app (default preferences, never saved) in a 1400 × 900 test window.
pub fn open(cx: &mut TestAppContext) -> (AnyWindowHandle, Entity<Store>, Entity<LucemApp>) {
    own_config_folder();
    cx.executor().allow_parking();
    let (opening, store) = cx.update(|cx| {
        gpui_kit::init(cx);
        crate::navigation::actions::bind_keys(cx);
        let store = cx.new(|_| Store::new(Prefs::default(), None));
        let bounds = Bounds { origin: Point::default(), size: size(px(1400.), px(900.)) };
        let options = WindowOptions { window_bounds: Some(WindowBounds::Windowed(bounds)), ..Default::default() };
        let s = store.clone();
        (gpui_kit::open_window(options, cx, move |window, cx| cx.new(|cx| LucemApp::new(s, window, cx))), store)
    });
    cx.run_until_parked();
    let (window, app) = kitchen_ui::window::ready(opening).expect("open test window");
    (window, store, app)
}

/// Draws a frame and lets the UI settle.
pub fn frame(cx: &mut TestAppContext, window: AnyWindowHandle) {
    cx.update_window(window, |_, window, cx| window.render_frame(cx)).unwrap();
    cx.run_until_parked();
}

/// Waits (real time) until `done`, drawing frames meanwhile.
pub fn wait_until(
    cx: &mut TestAppContext,
    window: AnyWindowHandle,
    what: &str,
    mut done: impl FnMut(&mut TestAppContext) -> bool,
) {
    for _ in 0..1000 {
        frame(cx, window);
        if done(cx) {
            return;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    panic!("timed out waiting for {what}");
}

/// Opens the built-in sample volume and waits until it is shown.
pub fn open_sample(cx: &mut TestAppContext, window: AnyWindowHandle, store: &Entity<Store>) {
    cx.update(|cx| store.update(cx, |s, cx| s.open("sample:volume".into(), cx)));
    wait_until(cx, window, "the sample image", |cx| cx.update(|cx| store.read(cx).active_pyramid().is_some()));
}

/// The tests' own config folder (scripts, settings, Console files): never the person's
/// `~/.config/lucem`. `every_command_runs` runs "New Python script node" and the others; with no
/// project open they write to the config folder (found 2026-12-09: script_N files appeared in
/// the person's scripts folder after each test run). Set once, before any test opens the app.
fn own_config_folder() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let dir = std::env::temp_dir().join(format!("lucem-tests-config-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        // SAFETY: once, before the tests read it (every test opens the app through `open`)
        unsafe { std::env::set_var("XDG_CONFIG_HOME", &dir) };
    });
}
