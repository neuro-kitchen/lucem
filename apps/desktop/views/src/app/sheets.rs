//! The status bar's readings, Explore's body, the About and Help sheets.

#[allow(unused_imports)]
use super::*;

/// lucem's readings in the frame's status bar: the focused view's position and values, its level
/// and zoom (draggable), Fit and 1:1, the cache, model installs and results being computed, the
/// device. Its own entity, so the pointer moving over the image redraws only this.
pub struct StatusReadings {
    pub(super) store: Entity<Store>,
    pub(super) explore: Entity<ExploreView>,
    /// The canvas followed, and the subscription that follows it.
    pub(super) watched: Option<(gpui_kit::EntityId, Subscription)>,
    pub(super) _subs: Vec<Subscription>,
}

impl StatusReadings {
    pub(super) fn new(store: Entity<Store>, explore: Entity<ExploreView>, cx: &mut Context<Self>) -> Self {
        let subs = vec![
            cx.subscribe(&store, |_, _, _: &AppEvent, cx| cx.notify()),
            cx.observe(&explore, |_, _, cx| cx.notify()),
        ];
        Self { store, explore, watched: None, _subs: subs }
    }
}

/// A status bar reading: an icon and its value, muted.
pub(super) fn meter(icon: IconName, text: String, tip: &'static str) -> impl IntoElement {
    h_flex()
        .id(tip)
        .gap(px(theme::XS))
        .items_center()
        .text_color(color::text_muted())
        .child(Icon::new(icon).small())
        .child(text)
        .tooltip(move |w, cx| gpui_kit::component::tooltip::Tooltip::new(tip).build(w, cx))
}

impl Render for StatusReadings {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let canvas = self.explore.read(cx).canvas.clone();
        if self.watched.as_ref().map(|w| w.0) != Some(canvas.entity_id()) {
            let sub = cx.observe(&canvas, |_, _, cx| cx.notify());
            self.watched = Some((canvas.entity_id(), sub));
        }
        let s = self.store.read(cx);
        let gpu_mb = lucem_core::memory::tracked_gpu_bytes() / (1024 * 1024);
        let device = match (&s.device, gpu_mb) {
            (Some(d), mb) if mb > 0 => format!("{} · {mb} MB", d.label),
            (Some(d), _) => d.label.clone(),
            (None, mb) if mb > 0 => format!("GPU · {mb} MB"),
            (None, _) => "GPU idle".to_string(),
        };
        let ram_limit_gb = lucem_core::memory::ram_memory_limit() as f64 / (1024.0 * 1024.0 * 1024.0);
        let explore = s.workspace == Workspace::Explore && !s.doc.images.is_empty();
        let st = canvas.read(cx).status(cx);
        let (c1, c2, c3) = (canvas.clone(), canvas.clone(), canvas.clone());
        // Model installs (the jobs themselves are in the frame's status bar)
        let pct = |f: Option<f32>| f.map_or(String::new(), |f| format!(" {:.0} %", f * 100.0));
        let busy = s.ml.busy.as_ref().map(|(what, f)| format!("{what}{}", pct(*f)));
        h_flex()
            .gap(px(theme::LG))
            .items_center()
            .text_xs()
            .when(explore, |d| {
                d.child(
                    div().max_w(px(420.)).truncate().font_family("monospace").text_color(color::text_muted()).child(
                        [st.position.clone(), st.values.clone()].into_iter().flatten().collect::<Vec<_>>().join("   "),
                    ),
                )
            })
            .children(busy.map(|b| div().text_color(color::accent_mark()).child(b)))
            .when(s.computing && crate::data::jobs::of("model").is_none(), |d| {
                d.child(div().text_color(color::warning()).child("computing results…"))
            })
            .when(explore, |d| {
                d.children(
                    st.level.clone().map(|l| div().font_family("monospace").text_color(color::text_muted()).child(l)),
                )
                .child(div().font_family("monospace").child(crate::ui::widgets::scrub_label(
                    "status-zoom",
                    format!("{:.1} %", st.zoom * 100.0),
                    move |d, _, cx| c1.update(cx, |c, cx| c.zoom_at(if d > 0.0 { 1.05 } else { 1.0 / 1.05 }, None, cx)),
                )))
                .child(
                    Button::new("status-fit")
                        .ghost()
                        .xsmall()
                        .label("Fit")
                        .tooltip("Fit the image (F · Ctrl+0)")
                        .on_click(move |_, _, cx| c2.update(cx, |c, cx| c.fit(cx))),
                )
                .child(
                    Button::new("status-100")
                        .ghost()
                        .xsmall()
                        .label("1:1")
                        .tooltip("Actual pixels (Ctrl+1)")
                        .on_click(move |_, _, cx| c3.update(cx, |c, cx| c.actual_size(cx))),
                )
                .when(st.cached_mb > 0, |d| {
                    d.child(meter(
                        IconName::HardDrive,
                        format!("{} MB / {:.1} GB", st.cached_mb, ram_limit_gb),
                        "Decoded tile & view cache vs. RAM memory budget (Settings › Compute)",
                    ))
                })
            })
            .child(meter(IconName::Gpu, device, "GPU device and active compute cache"))
            .child({
                let st_bell = self.store.clone();
                let unread = s.unread_notifications;
                let open = s.notifications_open;
                Button::new("status-notifications")
                    .ghost()
                    .xsmall()
                    .selected(open)
                    .icon(Icon::new(IconName::Bell))
                    .when(unread > 0, |b| b.label(unread.to_string()))
                    .tooltip(if unread > 0 { "Notifications (unread)" } else { "Notifications" })
                    .on_click(move |_, _, cx| st_bell.update(cx, |s, cx| s.toggle_notifications(cx)))
            })
    }
}

/// Explore's body: the home view until an image is open, then Explore.
pub struct ExploreBody {
    pub(super) store: Entity<Store>,
    pub(super) explore: Entity<ExploreView>,
    pub(super) _subs: Vec<Subscription>,
}

impl Render for ExploreBody {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if self.store.read(cx).doc.images.is_empty() {
            let (a, b) = (self.store.clone(), self.store.clone());
            crate::screens::home::home(
                &self.store,
                move |_, cx| commands::open_image(&a, cx),
                move |_, cx| commands::open_project(&b, cx),
                cx,
            )
            .into_any_element()
        } else {
            self.explore.clone().into_any_element()
        }
    }
}

/// The About Lucem modal (`Help › About Lucem`): theme-aware cell logo, Matemasie wordmark,
/// version, active compute runtime, and quick links to Docs & GitHub.
pub(super) type CloseFn = Rc<dyn Fn(&mut Window, &mut App)>;

pub struct AboutSheet {
    pub(super) store: Entity<Store>,
    pub(super) close: CloseFn,
}

impl AboutSheet {
    pub(super) fn new(store: Entity<Store>, close: CloseFn) -> Self {
        Self { store, close }
    }
}

impl Render for AboutSheet {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let close_bg = self.close.clone();
        let close_btn = self.close.clone();
        let s = self.store.read(cx);
        let device = s.device.as_ref().map_or_else(|| "Idle (auto-select on demand)".to_string(), |d| d.label.clone());
        let runtimes = lucem_core::ComputeTarget::available().iter().map(|t| t.name()).collect::<Vec<_>>().join(", ");
        #[cfg(target_family = "wasm")]
        let mode = if crate::data::remote::runs_alone() {
            "Browser standalone (WASM + WebGPU/WebGL2)"
        } else {
            "Browser client (connected to lucem runtime)"
        };
        #[cfg(not(target_family = "wasm"))]
        let mode = "Desktop native (GPUI)";
        div()
            .id("about-sheet-backdrop")
            .size_full()
            .bg(gpui_kit::black().opacity(0.55))
            .flex()
            .items_center()
            .justify_center()
            .on_click(move |_, w, cx| close_bg(w, cx))
            .child(
                v_flex()
                    .id("about-sheet-card")
                    .occlude()
                    .w(px(440.))
                    .rounded(px(theme::RADIUS_LG))
                    .border_1()
                    .border_color(color::border())
                    .bg(color::raised())
                    .p(px(theme::LG))
                    .gap(px(theme::MD))
                    .items_center()
                    .on_click(|_, _, cx| cx.stop_propagation())
                    .child(
                        h_flex().w_full().justify_end().child(
                            Button::new("about-close")
                                .ghost()
                                .xsmall()
                                .icon(Icon::new(IconName::Close))
                                .tooltip("Close (Esc)")
                                .on_click(move |_, w, cx| close_btn(w, cx)),
                        ),
                    )
                    .child(gpui_kit::img(crate::ui::assets::logo_path()).size(px(72.)).rounded(px(16.)))
                    .child(
                        v_flex()
                            .items_center()
                            .gap(px(4.))
                            .child(div().font_family(crate::ui::assets::BRAND_FONT).text_size(px(32.)).child("Lucem"))
                            .child(
                                div()
                                    .text_xs()
                                    .font_family("monospace")
                                    .text_color(color::text_muted())
                                    .child(format!("v{}", env!("CARGO_PKG_VERSION"))),
                            )
                            .child(
                                div()
                                    .text_sm()
                                    .text_color(color::text_muted())
                                    .child("GPU workstation for histology and radiology."),
                            ),
                    )
                    .child(
                        v_flex()
                            .w_full()
                            .rounded(px(theme::RADIUS))
                            .border_1()
                            .border_color(color::border())
                            .bg(color::panel())
                            .p(px(theme::MD))
                            .gap(px(theme::XS))
                            .text_xs()
                            .child(
                                h_flex()
                                    .justify_between()
                                    .child(div().text_color(color::text_muted()).child("Mode"))
                                    .child(div().text_color(color::text()).child(mode)),
                            )
                            .child(
                                h_flex()
                                    .justify_between()
                                    .child(div().text_color(color::text_muted()).child("Device"))
                                    .child(div().font_family("monospace").text_color(color::text()).child(device)),
                            )
                            .child(
                                h_flex()
                                    .justify_between()
                                    .child(div().text_color(color::text_muted()).child("Runtimes"))
                                    .child(div().font_family("monospace").text_color(color::text()).child(runtimes)),
                            ),
                    )
                    .child(
                        h_flex()
                            .gap(px(theme::SM))
                            .child(
                                Button::new("about-docs")
                                    .outline()
                                    .small()
                                    .icon(Icon::new(IconName::BookOpen))
                                    .label("Documentation")
                                    .on_click(|_, _, cx| cx.open_url("https://neuro-kitchen.github.io/lucem/")),
                            )
                            .child(
                                Button::new("about-github")
                                    .outline()
                                    .small()
                                    .icon(Icon::new(IconName::ExternalLink))
                                    .label("GitHub")
                                    .on_click(|_, _, cx| cx.open_url("https://github.com/neuro-kitchen/lucem")),
                            ),
                    ),
            )
    }
}

/// The Keyboard & mouse sheet (F1), shown over the frame, with live search and keycap badges.
pub struct HelpSheet {
    pub(super) close: CloseFn,
    pub(super) search: Entity<gpui_kit::component::input::InputState>,
    pub(super) _sub: Subscription,
}

impl HelpSheet {
    pub(super) fn new(close: CloseFn, window: &mut Window, cx: &mut Context<Self>) -> Self {
        use gpui_kit::component::input::{InputEvent, InputState};
        let search = cx.new(|cx| InputState::new(window, cx).placeholder("Search shortcuts, tools, or keys…"));
        let _sub = cx.subscribe(&search, |_, _, e: &InputEvent, cx| {
            if matches!(e, InputEvent::Change) {
                cx.notify();
            }
        });
        Self { close, search, _sub }
    }
}

impl Render for HelpSheet {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let (c1, c2) = (self.close.clone(), self.close.clone());
        let query = self.search.read(cx).value().trim().to_ascii_lowercase();
        let groups: Vec<(&str, Vec<(&str, &str)>)> = HELP
            .iter()
            .filter_map(|(group, rows)| {
                let matched: Vec<(&str, &str)> = rows
                    .iter()
                    .copied()
                    .filter(|(k, w)| {
                        query.is_empty()
                            || group.to_ascii_lowercase().contains(&query)
                            || k.to_ascii_lowercase().contains(&query)
                            || w.to_ascii_lowercase().contains(&query)
                    })
                    .collect();
                (!matched.is_empty()).then_some((*group, matched))
            })
            .collect();
        let total: usize = groups.iter().map(|(_, r)| r.len()).sum();
        div()
            .id("help-overlay")
            .absolute()
            // Takes the pointer: a click here never reaches the buttons under it
            .occlude()
            .size_full()
            .flex()
            .items_center()
            .justify_center()
            .bg(gpui_kit::hsla(0., 0., 0., 0.55))
            .on_click(move |_, w, cx| c1(w, cx))
            .child(
                v_flex()
                    .id("help")
                    .w(px(640.))
                    .max_h(px(640.))
                    .p(px(theme::LG))
                    .gap(px(theme::MD))
                    .rounded(px(theme::RADIUS_LG))
                    .border_1()
                    .border_color(color::border())
                    .bg(color::raised())
                    .on_click(|_, _, cx| cx.stop_propagation())
                    .child(
                        h_flex()
                            .gap(px(theme::SM))
                            .items_center()
                            .child(
                                div()
                                    .flex_1()
                                    .text_lg()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .child("Keyboard & mouse shortcuts"),
                            )
                            .child(
                                div().text_xs().text_color(color::text_muted()).child(format!("{total} shortcut(s)")),
                            )
                            .child(
                                Button::new("help-close-x")
                                    .ghost()
                                    .xsmall()
                                    .icon(Icon::new(IconName::Close))
                                    .on_click(move |_, w, cx| c2(w, cx)),
                            ),
                    )
                    .child(gpui_kit::component::input::Input::new(&self.search).small())
                    .child(
                        v_flex()
                            .id("help-scroll")
                            .flex_1()
                            .min_h_0()
                            .max_h(px(460.))
                            .overflow_y_scroll()
                            .gap(px(theme::MD))
                            .when(groups.is_empty(), |d| {
                                d.child(
                                    div()
                                        .py(px(theme::LG))
                                        .text_sm()
                                        .text_color(color::text_muted())
                                        .child(format!("No shortcuts matching \"{query}\".")),
                                )
                            })
                            .children(groups.into_iter().map(|(group, rows)| {
                                v_flex()
                                    .gap(px(theme::XS))
                                    .child(
                                        div()
                                            .text_xs()
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(color::text_muted())
                                            .child(group.to_uppercase()),
                                    )
                                    .children(rows.into_iter().map(|(keys, what)| {
                                        h_flex()
                                            .gap(px(theme::MD))
                                            .py(px(2.))
                                            .items_center()
                                            .child(
                                                div().w(px(220.)).flex_none().flex().child(
                                                    div()
                                                        .px(px(6.))
                                                        .py(px(2.))
                                                        .rounded(px(4.))
                                                        .border_1()
                                                        .border_color(color::border())
                                                        .bg(color::control())
                                                        .text_xs()
                                                        .font_family("monospace")
                                                        .child(keys),
                                                ),
                                            )
                                            .child(div().flex_1().text_sm().child(what))
                                    }))
                            })),
                    ),
            )
    }
}
