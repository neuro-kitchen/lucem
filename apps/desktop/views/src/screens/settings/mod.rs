//! lucem's sections of Settings (Ctrl+,): the frame (kitchen-shell) draws Settings, with its own
//! Appearance first (theme, accent, text size), then these. Every setting says what it does and
//! what its default is, and takes effect at once.

use std::rc::Rc;

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants as _};
#[cfg(not(target_family = "wasm"))]
use gpui_kit::component::checkbox::Checkbox;
use gpui_kit::component::{Disableable as _, Icon, Selectable as _, Sizable as _, h_flex, v_flex};
use gpui_kit::{
    AnyElement, App, Context, Entity, FontWeight, IntoElement, ParentElement as _, SharedString, Styled as _,
    Subscription, Window, div, px,
};

use crate::data::prefs::Prefs;
use crate::data::store::Store;
#[cfg(not(target_family = "wasm"))]
use crate::data::tools::{self, Found, Tool, ToolPaths};
use crate::ui::theme::{self, PASTEBOARDS, color};
use crate::ui::widgets::{MenuSelect, stepper};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Section {
    Display,
    Views,
    Compute,
    Models,
    Tools,
    Performance,
    About,
}

impl Section {
    /// The Settings pages (Models is a page of the Programs window: [`Section::PROGRAMS`]).
    pub const ALL: [Section; 6] = [
        Section::Display,
        Section::Views,
        Section::Compute,
        Section::Tools,
        Section::Performance,
        Section::About,
    ];

    /// The pages lucem registers in the Programs window.
    pub const PROGRAMS: [Section; 1] = [Section::Models];

    /// The group it is listed under in Settings (none: General).
    pub fn group(self) -> Option<&'static str> {
        match self {
            Section::Compute | Section::Models | Section::Tools | Section::Performance => Some("Work"),
            Section::Display | Section::Views | Section::About => None,
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Section::Display => "Display",
            Section::Views => "Views",
            Section::Compute => "Compute",
            Section::Models => "Models",
            Section::Tools => "Environment",
            Section::Performance => "Performance",
            Section::About => "About",
        }
    }

    pub fn icon(self) -> IconName {
        match self {
            Section::Display => IconName::Monitor,
            Section::Views => IconName::LayoutGrid,
            Section::Compute => IconName::Cpu,
            Section::Models => IconName::Sparkles,
            Section::Tools => IconName::Wrench,
            Section::Performance => IconName::Gauge,
            Section::About => IconName::Info,
        }
    }
}

/// A setting's action.
type Run = Rc<dyn Fn(&mut Window, &mut App)>;

pub struct SettingsView {
    store: Entity<Store>,
    /// Each tool's `--version` (Tools), and the paths it was read for.
    #[cfg(not(target_family = "wasm"))]
    versions: Vec<(Tool, Result<String, String>)>,
    #[cfg(not(target_family = "wasm"))]
    versions_for: Option<ToolPaths>,
    /// What the last environment action said (sync, pin), and whether one runs.
    #[cfg(not(target_family = "wasm"))]
    env_note: Option<Result<String, String>>,
    #[cfg(not(target_family = "wasm"))]
    env_busy: bool,
    #[cfg(target_family = "wasm")]
    server_env: Option<Result<crate::data::server_api::ServerEnvInfo, String>>,
    #[cfg(target_family = "wasm")]
    server_env_loading: bool,
    /// The server's compute backends and the one in use (a page connected to a server).
    #[cfg(target_family = "wasm")]
    server_compute: Option<Result<crate::data::server_api::ServerCompute, String>>,
    #[cfg(target_family = "wasm")]
    server_compute_loading: bool,
    _subs: Vec<Subscription>,
}

impl SettingsView {
    pub fn new(store: Entity<Store>) -> Self {
        Self {
            store,
            #[cfg(not(target_family = "wasm"))]
            versions: Vec::new(),
            #[cfg(not(target_family = "wasm"))]
            versions_for: None,
            #[cfg(not(target_family = "wasm"))]
            env_note: None,
            #[cfg(not(target_family = "wasm"))]
            env_busy: false,
            #[cfg(target_family = "wasm")]
            server_env: None,
            #[cfg(target_family = "wasm")]
            server_env_loading: false,
            #[cfg(target_family = "wasm")]
            server_compute: None,
            #[cfg(target_family = "wasm")]
            server_compute_loading: false,
            _subs: Vec::new(),
        }
    }

    /// The settings of `section`.
    pub fn body(&mut self, section: Section, cx: &mut Context<Self>) -> AnyElement {
        let prefs = self.store.read(cx).prefs.clone();
        match section {
            Section::Display => Self::card(self.display(&prefs)),
            Section::Views => Self::card(self.views(&prefs, cx)),
            Section::Compute => Self::card(self.compute(&prefs, cx)),
            // Models lists programs as cards of its own (Programs window)
            Section::Models => self.models(&prefs, cx),
            Section::Tools => Self::card(self.tools(&prefs, cx)),
            Section::Performance => Self::card(self.performance(&prefs)),
            Section::About => Self::card(self.about(&prefs)),
        }
    }

    /// Changes the preferences; the look follows at once.
    fn set(store: &Entity<Store>, f: impl FnOnce(&mut Prefs), window: &mut Window, cx: &mut App) {
        store.update(cx, |s, cx| s.update_prefs(f, cx));
        let prefs = store.read(cx).prefs.clone();
        theme::configure(&prefs, window);
        theme::apply(window, cx);
    }

    /// A setting as every app's Settings draws it (kitchen-ui's `setting`): its name, what it does
    /// and its default on the left, the control on the right; a line under it.
    fn row(title: &str, what: &str, default: &str, control: impl IntoElement) -> gpui_kit::Div {
        let help = match (what.is_empty(), default.is_empty() || default == "—") {
            (_, true) => what.to_string(),
            (true, false) => format!("Default: {default}"),
            (false, false) => format!("{what} Default: {default}."),
        };
        kitchen_ui::widgets::setting(title.to_string(), help, control).border_b_1().border_color(color::border())
    }

    /// A page of rows as a card (kitchen-ui's `setting_group` look; the last row's line is hidden
    /// under the card's edge).
    fn card(page: AnyElement) -> AnyElement {
        div()
            .w_full()
            .rounded(px(theme::RADIUS_LG))
            .border_1()
            .border_color(color::border())
            .overflow_hidden()
            .child(div().mb(px(-1.)).child(page))
            .into_any_element()
    }

    /// Mutually exclusive choices as one row of buttons.
    fn choices(
        id: &'static str,
        options: &[&str],
        current: usize,
        on_pick: impl Fn(usize, &mut Window, &mut App) + 'static,
    ) -> impl IntoElement {
        let on_pick = Rc::new(on_pick);
        h_flex().gap(px(2.)).p(px(2.)).rounded(px(6.)).bg(color::control()).children(options.iter().enumerate().map(
            |(i, o)| {
                let f = on_pick.clone();
                Button::new(SharedString::from(format!("{id}-{i}")))
                    .ghost()
                    .small()
                    .label(o.to_string())
                    .selected(i == current)
                    .on_click(move |_, w, cx| f(i, w, cx))
            },
        ))
    }

    /// What the frame's Appearance does not have: a theme that follows the system, the pasteboard.
    fn display(&self, p: &Prefs) -> AnyElement {
        let st = self.store.clone();
        let theme_now = match p.theme {
            None => 0,
            Some(true) => 1,
            Some(false) => 2,
        };
        let s1 = st.clone();
        let theme = Self::choices("set-theme", &["System", "Dark", "Light"], theme_now, move |i, w, cx| {
            Self::set(&s1, |p| p.theme = [None, Some(true), Some(false)][i], w, cx)
        });
        let s3 = st.clone();
        let paste = Self::choices("set-paste", &PASTEBOARDS, p.pasteboard as usize, move |i, w, cx| {
            Self::set(&s3, |p| p.pasteboard = i as u8, w, cx)
        });
        v_flex()
            .child(Self::row("Theme", "Dark or light, or as the system is set (follows it while running). Appearance has the accent and the text size.", "Dark", theme))
            .child(Self::row("Pasteboard", "What is around the image. Grey shows the edges of dark images.", "Grey", paste))
            .into_any_element()
    }

    fn views(&self, p: &Prefs, cx: &App) -> AnyElement {
        let st = self.store.clone();
        let tool = self.store.read(cx).tool.clone();
        let toggle = |id: &'static str, on: bool, f: Run| {
            Self::choices(id, &["Off", "On"], usize::from(on), move |i, w, cx| {
                if (i == 1) != on {
                    f(w, cx)
                }
            })
        };
        let (s1, s2, s3, s4) = (st.clone(), st.clone(), st.clone(), st.clone());
        v_flex()
            .child(Self::row(
                "Rulers",
                "Rulers along the edges of a plane (Ctrl+R).",
                "Off",
                toggle(
                    "set-rulers",
                    tool.rulers,
                    Rc::new(move |_, cx| s1.update(cx, |s, cx| s.update_tool(|t| t.rulers = !t.rulers, cx))),
                ),
            ))
            .child(Self::row(
                "Crosshair",
                "The 3D cursor drawn across planes (the Probe tool moves it).",
                "Off",
                toggle(
                    "set-cross",
                    tool.crosshair,
                    Rc::new(move |_, cx| s2.update(cx, |s, cx| s.update_tool(|t| t.crosshair = !t.crosshair, cx))),
                ),
            ))
            .child(Self::row(
                "Link views",
                "Views of the same image move and zoom together.",
                "Off",
                toggle(
                    "set-link",
                    p.link_views,
                    Rc::new(move |_, cx| s3.update(cx, |s, cx| s.update_prefs(|p| p.link_views = !p.link_views, cx))),
                ),
            ))
            .child(Self::row(
                "Results over the image",
                "The pipeline's results drawn on the planes.",
                "On",
                toggle(
                    "set-results",
                    tool.show_results,
                    Rc::new(move |_, cx| {
                        s4.update(cx, |s, cx| s.update_tool(|t| t.show_results = !t.show_results, cx))
                    }),
                ),
            ))
            .into_any_element()
    }
}

mod compute;
#[allow(unused_imports)]
pub use compute::*;
mod models;
#[allow(unused_imports)]
pub use models::*;
mod environment;
#[allow(unused_imports)]
pub use environment::*;
