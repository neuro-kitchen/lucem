//! Settings' environments (Python, Rust) and About.

#[allow(unused_imports)]
use super::*;

impl SettingsView {
    /// The project's environments: the Python its scripts run in (the project's own, the active
    /// one or lucem's default), and the Rust toolchain pinned for its Rust scripts.
    #[cfg(not(target_family = "wasm"))]
    pub(super) fn environment(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let dir = tools::scripts_dir();
        let py = tools::python_env();
        let (py_line, py_detail) = match &py {
            Some(env) => (
                format!("{} · Python {}", env.source.title(), env.version().unwrap_or_else(|| "?".into())),
                format!("{} · {} packages", crate::domain::paths::short_path(&env.root), env.packages().len()),
            ),
            None => (
                "None yet".to_string(),
                "Scripts run with the Python found (Programs below). Make one so every computer runs them the same."
                    .to_string(),
            ),
        };
        let has_project_env = py.as_ref().is_some_and(|e| e.source == kitchen_shell::env::PythonSource::Project);
        let run = |label: &'static str,
                   id: &'static str,
                   primary: bool,
                   f: fn() -> Result<String, String>,
                   cx: &mut Context<Self>| {
            let b = Button::new(id).small().label(label).disabled(self.env_busy);
            let b = if primary { b.primary() } else { b.outline() };
            b.on_click(cx.listener(move |this, _, _, cx| {
                this.env_busy = true;
                this.env_note = None;
                cx.notify();
                cx.spawn(async move |this, cx| {
                    let r = cx.background_executor().spawn(async move { f() }).await;
                    this.update(cx, |s, cx| {
                        s.env_busy = false;
                        s.env_note = Some(r);
                        cx.notify();
                    })
                    .ok();
                })
                .detach();
            }))
        };
        let python = v_flex()
            .items_end()
            .gap(px(theme::XS))
            .child(div().text_xs().text_color(color::text()).child(py_line))
            .child(
                div()
                    .text_xs()
                    .font_family("monospace")
                    .text_color(color::text_muted())
                    .max_w(px(400.))
                    .child(py_detail),
            )
            .child(
                h_flex()
                    .gap(px(theme::XS))
                    .child(run(
                        if has_project_env { "Sync the project's" } else { "Make the project's" },
                        "env-sync-project",
                        !has_project_env,
                        tools::sync_project_env,
                        cx,
                    ))
                    .child(run("Sync lucem's default", "env-sync-default", false, tools::sync_default_env, cx)),
            );
        let pin = tools::rust_toolchain();
        let rust = v_flex()
            .items_end()
            .gap(px(theme::XS))
            .child(div().text_xs().text_color(color::text()).child(match &pin {
                Some(v) => format!("Pinned: Rust {v}"),
                None => "Not pinned: the default toolchain builds them".to_string(),
            }))
            .child(run(
                if pin.is_some() { "Pin the compiler found now" } else { "Pin the compiler found" },
                "env-pin-rust",
                pin.is_none(),
                tools::pin_rust,
                cx,
            ));
        let note = match &self.env_note {
            _ if self.env_busy => Some(div().text_xs().text_color(color::text_muted()).child("Working…")),
            Some(Ok(t)) => Some(
                div()
                    .text_xs()
                    .font_family("monospace")
                    .text_color(color::text_muted())
                    .child(t.lines().last().unwrap_or("Done").to_string()),
            ),
            Some(Err(e)) => Some(div().text_xs().text_color(color::danger()).child(e.clone())),
            None => None,
        };
        let warm_on = self.store.read(cx).prefs.warm_python_worker;
        let warm_count = crate::data::script::warm_worker_count();
        let st_warm = self.store.clone();
        let warm_ctrl = v_flex()
            .items_end()
            .gap(px(theme::XS))
            .child(
                h_flex()
                    .gap(px(theme::SM))
                    .items_center()
                    .child(
                        Checkbox::new("env-warm-worker")
                            .checked(warm_on)
                            .label(if warm_count > 0 {
                                format!("Keep warm ({warm_count} running)")
                            } else {
                                "Keep warm".to_string()
                            })
                            .on_click(move |on: &bool, _, cx| {
                                let on = *on;
                                crate::data::script::set_warm_workers_enabled(on);
                                st_warm.update(cx, |s, cx| s.update_prefs(|p| p.warm_python_worker = on, cx));
                            }),
                    )
                    .child(
                        Button::new("env-warm-restart")
                            .ghost()
                            .small()
                            .icon(Icon::new(IconName::RefreshCw))
                            .label("Restart")
                            .disabled(warm_count == 0)
                            .tooltip("Stop warm Python workers so the next run spawns a fresh interpreter")
                            .on_click(cx.listener(|_, _, _, cx| {
                                crate::data::script::restart_python_workers();
                                cx.notify();
                            })),
                    ),
            )
            .child(div().text_xs().font_family("monospace").text_color(color::text_muted()).child(format!(
                "Managed uv cache: {}",
                crate::domain::paths::short_path(&crate::data::script::managed_venvs_dir())
            )));
        let plugin_ops_dirs = crate::data::script::plugin_ops_dirs();
        let plugin_ops_path = plugin_ops_dirs
            .last()
            .map(|p| crate::domain::paths::short_path(p))
            .unwrap_or_else(|| "~/.config/lucem/plugins/ops".to_string());
        let plugin_ops_count = crate::data::script::discover_plugin_ops().len();
        let plugin_ops_ctrl = v_flex()
            .items_end()
            .gap(px(theme::XS))
            .child(
                div()
                    .text_xs()
                    .text_color(color::text())
                    .child(format!("{plugin_ops_count} drop-in script op(s) discovered")),
            )
            .child(div().text_xs().font_family("monospace").text_color(color::text_muted()).child(plugin_ops_path));
        v_flex()
            .child(div().pb(px(theme::SM)).text_xs().text_color(color::text_muted()).child(format!(
                "You can either point Lucem to an existing Python/.venv under Programs below, or let Lucem create and cache isolated .venv environments automatically using uv (in the project's scripts folder {} or the managed uv cache).",
                crate::domain::paths::short_path(&dir)
            )))
            .child(Self::row("Python", "The environment scripts and table code run in. Provide your own .venv/Python path below, or create/sync one with uv.", "", python))
            .child(Self::row("Warm Python worker", "Keeps Python and loaded ML/NumPy imports alive between tile runs so scripts execute in milliseconds. Scripts with PEP 723 dependencies auto-provision cached uv venvs.", "On", warm_ctrl))
            .child(Self::row("Plugin script ops", "Drop-in .py or .rs ops placed in plugins/ops (or $LUCEM_PLUGINS/ops) appear automatically in the Pipeline Script menu.", "", plugin_ops_ctrl))
            .child(Self::row("Rust", "The compiler the project's Rust scripts are built with (rust-toolchain.toml).", "", rust))
            .children(note)
            .into_any_element()
    }

    pub(super) fn performance(&self, p: &Prefs) -> AnyElement {
        let st = self.store.clone();
        let auto = crate::view::TileService::default_threads();
        let threads = if p.tile_threads == 0 { format!("Auto ({auto})") } else { p.tile_threads.to_string() };
        let threads = stepper("set-threads", threads, move |d, _, cx| {
            st.update(cx, |s, cx| {
                s.update_prefs(|p| p.tile_threads = (p.tile_threads as i64 + d as i64).clamp(0, 32) as usize, cx)
            })
        });
        v_flex()
            .child(Self::row("Tile readers", "Threads reading image tiles for the first view (new views use 2). Applies to views opened after the change; 0 is automatic.", &format!("Auto ({auto})"), threads))
            .into_any_element()
    }

    pub(super) fn about(&self, p: &Prefs) -> AnyElement {
        let st = self.store.clone();
        let path = Prefs::path().map_or("—".to_string(), |p| crate::domain::paths::short_path(&p));
        let reset = Button::new("set-reset").outline().small().label("Reset all settings").on_click(move |_, w, cx| {
            Self::set(
                &st,
                |p| {
                    let recent = std::mem::take(&mut p.recent);
                    *p = Prefs { recent, ..Prefs::default() };
                },
                w,
                cx,
            )
        });
        let _ = p;
        v_flex()
            .child(
                h_flex()
                    .w_full()
                    .py(px(theme::MD))
                    .gap(px(theme::MD))
                    .items_center()
                    .border_b_1()
                    .border_color(color::border())
                    .child(gpui_kit::img(crate::ui::assets::logo_path()).size(px(40.)).rounded(px(9.)))
                    .child(
                        v_flex()
                            .flex_1()
                            .min_w_0()
                            .gap(px(2.))
                            .child(div().font_family(crate::ui::assets::BRAND_FONT).text_size(px(20.)).child("Lucem"))
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(color::text_muted())
                                    .child("GPU workstation for histology and radiology images."),
                            ),
                    )
                    .child(
                        div()
                            .text_xs()
                            .font_family("monospace")
                            .text_color(color::text_muted())
                            .child(env!("CARGO_PKG_VERSION")),
                    ),
            )
            .child(Self::row("Settings file", &path, "per user", div()))
            .child(Self::row(
                "Compute runtimes",
                &format!(
                    "Compiled in: {}. The command line and plugins also read LUCEM_BACKEND.",
                    lucem_core::ComputeTarget::available().iter().map(|t| t.name()).collect::<Vec<_>>().join(", ")
                ),
                "",
                div(),
            ))
            .child(Self::row("Reset", "Every setting back to its default (recent files stay).", "—", reset))
            .into_any_element()
    }
}
