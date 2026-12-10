//! Settings' model plugins and tools.

#[allow(unused_imports)]
use super::*;

impl SettingsView {
    /// The model plugins found, their models, installing them and choosing the one used.
    pub(super) fn models(&self, p: &Prefs, cx: &App) -> AnyElement {
        let s = self.store.read(cx);
        let st = self.store.clone();
        let rescan = Button::new("set-ml-rescan")
            .ghost()
            .small()
            .icon(Icon::new(IconName::RefreshCw))
            .label("Look again")
            .on_click(move |_, _, cx| st.update(cx, |s, cx| s.scan_plugins(cx)));
        let chosen = s.ml.segmenter(p.ml_model.as_deref()).map(|(_, id, _)| id);
        let busy = s.ml.busy.clone();
        let mut col = v_flex().gap(px(theme::MD)).child(
            h_flex()
                .gap(px(theme::SM))
                .child(div().flex_1().min_w_0().text_xs().text_color(color::text_muted()).child("Models come as plugins: separate programs (lucem-ml-*), each with its own licence and runtime, so they never weigh on lucem."))
                .child(rescan),
        );
        if let Some((what, f)) = &busy {
            col = col.child(
                div()
                    .text_sm()
                    .text_color(color::accent_mark())
                    .child(format!("{what}{}", f.map_or(String::new(), |f| format!(" — {:.0} %", f * 100.0)))),
            );
        }
        #[cfg(target_family = "wasm")]
        if crate::data::remote::runs_alone() {
            return v_flex()
                .gap(px(theme::MD))
                .child(div().text_sm().font_weight(FontWeight::MEDIUM).text_color(color::text()).child("ML models require the desktop app or lucem runtime"))
                .child(
                    div()
                        .p(px(theme::MD))
                        .rounded(px(theme::RADIUS_LG))
                        .bg(color::panel())
                        .text_xs()
                        .text_color(color::text_muted())
                        .child("This page is running standalone in your browser (WebAssembly engine). Image viewing, OME-Zarr, 3D volume rendering, GPU/CPU pipelines, Figure maker, and classical histology all run locally in the browser. For deep-learning model plugins (StarDist, InstanSeg, SAM 2), run the desktop app (`lucem app`) or connect to `lucem runtime --web`, and install plugins with `lucem plugins install all`."),
                )
                .into_any_element();
        }
        if s.ml.scanning || !s.ml.scanned {
            col = col.child(div().text_sm().text_color(color::text_muted()).child("Looking for plugins…"));
        } else if s.ml.plugins.is_empty() {
            col = col.child(div().text_sm().child("No model plugin found.")).child(div().text_xs().text_color(color::text_muted()).child("Install prebuilt binaries with `lucem plugins install all`, or build from source (`cargo build --release -p lucem-ml-stardist`) into one of:"));
            for d in lucem_ml::plugin_dirs().into_iter().take(3) {
                col = col.child(
                    div()
                        .text_xs()
                        .font_family("monospace")
                        .text_color(color::text_muted())
                        .child(crate::domain::paths::short_path(&d)),
                );
            }
        }
        for (pi, plugin) in s.ml.plugins.iter().enumerate() {
            let mut card = v_flex()
                .gap(px(theme::SM))
                .p(px(theme::MD))
                .rounded(px(8.))
                .border_1()
                .border_color(color::border())
                .bg(color::raised())
                .child(
                    h_flex()
                        .gap(px(theme::SM))
                        .child(div().text_sm().font_weight(FontWeight::SEMIBOLD).child(plugin.name.clone()))
                        .child(
                            div()
                                .text_xs()
                                .text_color(color::text_muted())
                                .child(format!("{} · {}", plugin.version, plugin.licence)),
                        ),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(if plugin.runtime.ready { color::text_muted() } else { color::warning() })
                        .child(plugin.runtime.detail.clone()),
                );
            if !plugin.runtime.ready {
                let (st, program) = (self.store.clone(), plugin.program.clone());
                card = card.child(
                    h_flex().child(
                        Button::new(SharedString::from(format!("set-ml-runtime-{pi}")))
                            .small()
                            .primary()
                            .icon(Icon::new(IconName::Download))
                            .label("Install runtime")
                            .disabled(busy.is_some())
                            .on_click(move |_, _, cx| {
                                st.update(cx, |s, cx| {
                                    s.install_model(program.clone(), lucem_ml::RUNTIME_ID.to_string(), cx)
                                })
                            }),
                    ),
                );
            }
            if let Some(g) = &plugin.runtime.gpu {
                let mut line = h_flex().gap(px(theme::SM)).child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .text_xs()
                        .text_color(if g.installed && !g.usable { color::warning() } else { color::text_muted() })
                        .child(g.detail.clone()),
                );
                if !g.installed {
                    let (st, program) = (self.store.clone(), plugin.program.clone());
                    line = line.child(
                        Button::new(SharedString::from(format!("set-ml-gpu-{pi}")))
                            .small()
                            .outline()
                            .icon(Icon::new(IconName::Download))
                            .label(format!("Install GPU runtime ({:.0} MB)", g.bytes as f64 / 1e6))
                            .disabled(busy.is_some())
                            .on_click(move |_, _, cx| {
                                st.update(cx, |s, cx| {
                                    s.install_model(program.clone(), lucem_ml::RUNTIME_CUDA_ID.to_string(), cx)
                                })
                            }),
                    );
                }
                card = card.child(line);
            }
            for (mi, m) in plugin.models.iter().enumerate() {
                let size = if m.download_bytes() > 0 {
                    format!(" · {:.0} MB", m.download_bytes() as f64 / 1e6)
                } else {
                    String::new()
                };
                let (st, program, id) = (self.store.clone(), plugin.program.clone(), m.id.clone());
                let action = if m.installed {
                    let on = chosen.as_deref() == Some(m.id.as_str());
                    Button::new(SharedString::from(format!("set-ml-use-{pi}-{mi}")))
                        .small()
                        .ghost()
                        .label(if on { "In use" } else { "Use" })
                        .selected(on)
                        .on_click(move |_, _, cx| st.update(cx, |s, cx| s.set_ml_model(id.clone(), cx)))
                } else {
                    Button::new(SharedString::from(format!("set-ml-install-{pi}-{mi}")))
                        .small()
                        .outline()
                        .icon(Icon::new(IconName::Download))
                        .label("Install")
                        .disabled(busy.is_some() || !plugin.runtime.ready)
                        .on_click(move |_, _, cx| {
                            st.update(cx, |s, cx| s.install_model(program.clone(), id.clone(), cx))
                        })
                };
                card = card.child(
                    h_flex()
                        .gap(px(theme::MD))
                        .py(px(2.))
                        .child(v_flex().flex_1().min_w_0().child(div().text_sm().child(m.name.clone())).child(
                            div().text_xs().text_color(color::text_muted()).truncate().child(format!(
                                "{} · {}{size}",
                                m.task.title(),
                                m.description
                            )),
                        ))
                        .child(action),
                );
            }
            col = col.child(card);
        }
        for p in &s.ml.problems {
            col = col.child(div().text_xs().text_color(color::warning()).child(p.clone()));
        }
        col.into_any_element()
    }

    /// The programs scripts use: where each is found (Settings, its variable or the `PATH`) and
    /// its version; Choose… sets a path, Use PATH clears it. Nothing is installed by lucem.
    pub(super) fn tools(&mut self, p: &Prefs, cx: &mut Context<Self>) -> AnyElement {
        #[cfg(target_family = "wasm")]
        {
            let _ = p;
            if crate::data::remote::runs_alone() {
                return v_flex()
                    .gap(px(theme::MD))
                    .child(
                        div()
                            .text_sm()
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(color::text())
                            .child("Standalone browser viewer (no server)"),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(color::text_muted())
                            .child("This page is running standalone (e.g. GitHub Pages) with only the in-browser WASM engine. Connect to a lucem runtime --web host or use the native desktop app to configure Python/.venv environments and run local scripts."),
                    )
                    .into_any_element();
            }
            if self.server_env.is_none() && !self.server_env_loading {
                self.server_env_loading = true;
                cx.spawn(async move |this, cx| {
                    let res = crate::data::server_api::fetch_env().await;
                    let _ = this.update(cx, |s, cx| {
                        s.server_env_loading = false;
                        s.server_env = Some(res);
                        cx.notify();
                    });
                })
                .detach();
            }
            let refresh_btn = Button::new("srv-env-refresh")
                .ghost()
                .xsmall()
                .icon(Icon::new(IconName::RotateCcw))
                .label("Refresh")
                .on_click(cx.listener(|this, _, _, cx| {
                    this.server_env = None;
                    this.server_env_loading = false;
                    cx.notify();
                }));
            let mut col = v_flex().gap(px(theme::MD)).child(
                h_flex()
                    .items_center()
                    .gap(px(theme::SM))
                    .child(div().flex_1().min_w_0().text_xs().text_color(color::text_muted()).child("Connected to lucem runtime — managing the server's Python/.venv, uv, Rust, and plugin script ops."))
                    .child(refresh_btn),
            );
            match &self.server_env {
                None => {
                    col = col
                        .child(div().text_xs().text_color(color::text_muted()).child("Querying server environment…"));
                }
                Some(Err(e)) => {
                    col = col.child(
                        div()
                            .text_xs()
                            .text_color(color::danger())
                            .child(format!("Could not read server environment: {e}")),
                    );
                }
                Some(Ok(info)) => {
                    let py_ver = info.python.version.clone().unwrap_or_else(|| "Not found".into());
                    let py_src = info
                        .python
                        .configured
                        .clone()
                        .map(|p| format!("{p} (configured)"))
                        .unwrap_or_else(|| format!("{} (PATH)", info.python.executable));
                    let set_py = |label: &'static str,
                                  id: &'static str,
                                  target: Option<&'static str>,
                                  cx: &mut Context<Self>| {
                        Button::new(id).outline().xsmall().label(label).on_click(cx.listener(move |this, _, _, cx| {
                            let target = target.map(str::to_string);
                            this.server_env_loading = true;
                            cx.spawn(async move |this, cx| {
                                let res = crate::data::server_api::set_server_python(target).await;
                                let _ = this.update(cx, |s, cx| {
                                    s.server_env_loading = false;
                                    s.server_env = Some(res);
                                    cx.notify();
                                });
                            })
                            .detach();
                        }))
                    };
                    let py_ctrl = v_flex()
                        .items_end()
                        .gap(px(theme::XS))
                        .child(div().text_xs().text_color(color::text()).child(py_ver))
                        .child(div().text_xs().font_family("monospace").text_color(color::text_muted()).child(py_src))
                        .child(
                            h_flex()
                                .gap(px(theme::XS))
                                .child(set_py("Use PATH", "srv-py-path", None, cx))
                                .child(set_py("python3", "srv-py-3", Some("python3"), cx))
                                .child(set_py(".venv", "srv-py-venv", Some(".venv/bin/python"), cx)),
                        );
                    col = col
                        .child(Self::row(
                            "Server Python",
                            "Python interpreter used by server script nodes and warm workers.",
                            "PATH",
                            py_ctrl,
                        ))
                        .child(Self::row(
                            "uv package manager",
                            "Auto-provisions isolated venvs for scripts with PEP 723 dependencies.",
                            "",
                            div()
                                .text_xs()
                                .font_family("monospace")
                                .text_color(color::text())
                                .child(info.uv.version.clone().unwrap_or_else(|| "Not found".into())),
                        ))
                        .child(Self::row(
                            "Server Rust",
                            "Compiler used for server-side .rs script nodes.",
                            "",
                            div()
                                .text_xs()
                                .font_family("monospace")
                                .text_color(color::text())
                                .child(info.rust.version.clone().unwrap_or_else(|| "Not found".into())),
                        ));
                    let mut ops_col = v_flex().gap(px(theme::XS)).child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(color::text_muted())
                            .child(format!("SERVER PLUGIN OPS ({}) · {}", info.plugin_ops.len(), info.plugins_dir)),
                    );
                    if info.plugin_ops.is_empty() {
                        ops_col = ops_col.child(
                            div()
                                .text_xs()
                                .text_color(color::text_muted())
                                .child("Drop .py or .rs ops into plugins/ops on the server to see them here."),
                        );
                    } else {
                        for (i, op) in info.plugin_ops.iter().enumerate() {
                            let st = self.store.clone();
                            let path = std::path::PathBuf::from(&op.path);
                            ops_col = ops_col.child(
                                h_flex()
                                    .p(px(theme::SM))
                                    .gap(px(theme::SM))
                                    .items_center()
                                    .rounded(px(theme::RADIUS_SM))
                                    .bg(color::panel())
                                    .child(Icon::new(IconName::FileCode).small().text_color(color::accent_mark()))
                                    .child(
                                        v_flex()
                                            .flex_1()
                                            .min_w_0()
                                            .child(
                                                div()
                                                    .text_xs()
                                                    .font_weight(FontWeight::MEDIUM)
                                                    .text_color(color::text())
                                                    .child(format!("{} ({})", op.name, op.family)),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(10.))
                                                    .text_color(color::text_muted())
                                                    .truncate()
                                                    .child(op.description.clone()),
                                            ),
                                    )
                                    .child(
                                        Button::new(SharedString::from(format!("srv-op-add-{i}")))
                                            .outline()
                                            .xsmall()
                                            .label("Add to Pipeline")
                                            .on_click(move |_, _, cx| {
                                                st.update(cx, |s, cx| s.add_script_file(path.clone(), cx))
                                            }),
                                    ),
                            );
                        }
                    }
                    col = col.child(ops_col);
                }
            }
            return col.into_any_element();
        }
        #[cfg(not(target_family = "wasm"))]
        {
            if self.versions_for.as_ref() != Some(&p.tools) {
                self.versions_for = Some(p.tools.clone());
                cx.spawn(async move |this, cx| {
                    let v = cx
                        .background_executor()
                        .spawn(async { Tool::ALL.iter().map(|&t| (t, tools::version(t))).collect::<Vec<_>>() })
                        .await;
                    this.update(cx, |s, cx| {
                        s.versions = v;
                        cx.notify();
                    })
                    .ok();
                })
                .detach();
            }
            let mut col = v_flex().child(self.environment(cx)).child(div().pt(px(theme::LG)).pb(px(theme::SM)).text_xs().text_color(color::text_muted()).child("Programs. lucem uses them as they are on this computer: each is looked for at the path set here, then at its variable (LUCEM_PYTHON…), then on the PATH. A Python set here is used instead of the environment."));
            for tool in Tool::ALL {
                let found = tools::find(tool);
                let source = match &found {
                    Found::Settings(p) => format!("{} (set here)", crate::domain::paths::short_path(p)),
                    Found::Env(p) => format!("{} (from {})", crate::domain::paths::short_path(p), tool.env()),
                    Found::Path(p) => format!("{} (on the PATH)", crate::domain::paths::short_path(p)),
                    Found::Missing => "Not found".to_string(),
                };
                let version = self.versions.iter().find(|(t, _)| *t == tool).map(|(_, v)| v.clone());
                let (vtext, ok) = match &version {
                    Some(Ok(v)) => (v.clone(), true),
                    Some(Err(e)) => (e.clone(), false),
                    None => ("Checking…".to_string(), true),
                };
                let st = self.store.clone();
                let choose = Button::new(SharedString::from(format!("tool-choose-{}", tool.env())))
                    .outline()
                    .small()
                    .label("Choose…")
                    .on_click(move |_, _, cx| {
                        let rx = cx.prompt_for_paths(gpui_kit::PathPromptOptions {
                            files: true,
                            directories: false,
                            multiple: false,
                            prompt: Some(format!("{} program", tool.title()).into()),
                        });
                        let st = st.clone();
                        cx.spawn(async move |cx| {
                            if let Ok(Ok(Some(paths))) = rx.await
                                && let Some(path) = paths.into_iter().next()
                            {
                                st.update(cx, |s, cx| s.update_prefs(|p| *tool.slot(&mut p.tools) = Some(path), cx));
                            }
                        })
                        .detach();
                    });
                let st = self.store.clone();
                let set_here = matches!(found, Found::Settings(_));
                let clear = Button::new(SharedString::from(format!("tool-clear-{}", tool.env())))
                    .ghost()
                    .small()
                    .label("Use PATH")
                    .disabled(!set_here)
                    .on_click(move |_, _, cx| {
                        st.update(cx, |s, cx| s.update_prefs(|p| *tool.slot(&mut p.tools) = None, cx))
                    });
                let control = v_flex()
                    .items_end()
                    .gap(px(theme::XS))
                    .child(div().text_xs().font_family("monospace").text_color(color::text_muted()).child(source))
                    .child(div().text_xs().text_color(if ok { color::text() } else { color::danger() }).child(vtext))
                    .child(h_flex().gap(px(theme::XS)).child(clear).child(choose));
                col = col.child(Self::row(tool.title(), tool.what(), "", control));
            }
            col.into_any_element()
        }
    }
}
