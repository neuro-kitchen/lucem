//! Lucem: GPU workstation for histology and radiology (GPUI). The app is `lucem-app-core`.

use gpui_kit::component::TitleBar;
use gpui_kit::{AppContext as _, Bounds, TitlebarOptions, WindowBounds, WindowOptions, px, size};
use lucem_app_views::app::LucemApp;
use lucem_app_views::data::prefs::Prefs;
use lucem_app_views::data::store::Store;
use lucem_app_views::navigation::actions;

fn main() {
    // lucem's names on the wire, before any authority, TLS configuration or connection
    kitchen_network::set_service(kitchen_network::Service {
        name: lucem_core::wire::NAME,
        alpn: lucem_core::wire::ALPN,
        pair_alpn: lucem_core::wire::PAIR_ALPN,
    });
    // Profiling: every span goes to Tracy while it runs
    #[cfg(feature = "tracy")]
    {
        use tracing_subscriber::layer::SubscriberExt as _;
        let _ = tracing::subscriber::set_global_default(
            tracing_subscriber::registry().with(tracing_tracy::TracyLayer::default()),
        );
    }
    lucem_core::init();
    lucem_app_views::legacy::adopt();
    // The domain plugins this build has, registered before anything opens a project
    lucem_app_hist::register();
    // `lucem-app <path>` opens an image, an OME-Zarr container or a project
    let open = std::env::args().nth(1).map(std::path::PathBuf::from);
    gpui_kit::application().with_assets(lucem_app_views::ui::assets::app_assets()).run(move |cx| {
        gpui_kit::init(cx);
        lucem_app_views::ui::assets::register_brand_fonts(cx);
        actions::bind_keys(cx);
        cx.on_window_closed(|cx, _| cx.quit()).detach();
        let prefs_path = Prefs::path();
        let store = cx.new(|_| Store::new(Prefs::load(prefs_path.as_deref()), prefs_path));
        let options = WindowOptions {
            titlebar: Some(TitlebarOptions { title: Some("Lucem".into()), ..TitleBar::title_bar_options() }),
            window_bounds: Some(WindowBounds::Windowed(Bounds::centered(None, size(px(1480.), px(920.)), cx))),
            window_min_size: Some(size(px(900.), px(560.))),
            app_id: Some("org.neuro-kitchen.lucem".into()),
            // The app draws its own frame on Linux (rounded corners and a shadow while it floats):
            // the window behind them is transparent
            window_background: gpui_kit::WindowBackgroundAppearance::Transparent,
            window_decorations: Some(gpui_kit::WindowDecorations::Client),
            ..TitleBar::window_options()
        };
        let s = store.clone();
        let open = open.clone();
        // Once the window is open: the file named on the command line, else the work of the last
        // run, as it was left
        let then = move |_, _, cx: &mut gpui_kit::App| match open {
            Some(p) => {
                let p = std::fs::canonicalize(&p).unwrap_or(p);
                store.update(cx, |s, cx| s.open(p, cx));
            }
            None => {
                store.update(cx, |s, cx| s.restore_session(cx));
            }
        };
        kitchen_ui::window::open_then(options, cx, move |window, cx| cx.new(|cx| LucemApp::new(s, window, cx)), then);
        cx.activate(true);
    });
}
