//! Settings' compute: the server's backend and this computer's devices.

#[allow(unused_imports)]
use super::*;

impl SettingsView {
    /// The server's compute backend (a page connected to a server): its build's backends, which
    /// can run there, and a switch, as the desktop's own Backend row. Read in the background; the
    /// switch applies from the server's next run on.
    #[cfg(target_family = "wasm")]
    pub(super) fn server_compute(&mut self, cx: &mut Context<Self>) -> Option<AnyElement> {
        if crate::data::remote::runs_alone() {
            return None;
        }
        if self.server_compute.is_none() && !self.server_compute_loading {
            self.server_compute_loading = true;
            cx.spawn(async move |this, cx| {
                let res = crate::data::server_api::fetch_server_compute().await;
                let _ = this.update(cx, |s, cx| {
                    s.server_compute_loading = false;
                    s.server_compute = Some(res);
                    cx.notify();
                });
            })
            .detach();
        }
        let row = match &self.server_compute {
            None => Self::row(
                "Server backend",
                "Where the server computes (its runs, previews, cells and models).",
                "",
                div().text_xs().text_color(color::text_muted()).child("Asking the server…"),
            )
            .into_any_element(),
            Some(Err(e)) => Self::row(
                "Server backend",
                "Where the server computes (its runs, previews, cells and models).",
                "",
                div().text_xs().text_color(color::danger()).child(format!("Could not read it: {e}")),
            )
            .into_any_element(),
            Some(Ok(info)) => {
                let names: Vec<SharedString> = info
                    .backends
                    .iter()
                    .map(|b| {
                        SharedString::from(match &b.reason {
                            Some(why) => format!("{} ({why})", b.label),
                            None => b.label.clone(),
                        })
                    })
                    .collect();
                let current = info.backends.iter().position(|b| b.name == info.current);
                let backends = info.backends.clone();
                let view = cx.entity().downgrade();
                let pick = MenuSelect::new("set-server-runtime", names, current, move |i, _, cx| {
                    let Some(b) = backends.get(i).filter(|b| b.usable) else { return };
                    let name = b.name.clone();
                    let _ = view.update(cx, |this, cx| {
                        this.server_compute_loading = true;
                        cx.spawn(async move |this, cx| {
                            let res = crate::data::server_api::set_server_compute(&name).await;
                            let _ = this.update(cx, |s, cx| {
                                s.server_compute_loading = false;
                                s.server_compute = Some(res);
                                cx.notify();
                            });
                        })
                        .detach();
                    });
                });
                v_flex()
                    .child(Self::row("Server backend", "Where the server computes: its runs, previews, cells and model plugins. A switch applies from the next run on.", "", pick))
                    .child(Self::row("Server device", "", "", h_flex().gap(px(theme::SM)).child(div().size(px(8.)).rounded_full().bg(color::success())).child(div().text_sm().child(info.label.clone()))))
                    .into_any_element()
            }
        };
        Some(row)
    }

    /// The compute backend: chosen here, switched while running, tested with a checked read.
    pub(super) fn compute(&mut self, p: &Prefs, cx: &mut Context<Self>) -> AnyElement {
        #[cfg(target_family = "wasm")]
        let server = self.server_compute(cx);
        #[cfg(not(target_family = "wasm"))]
        let server: Option<AnyElement> = None;
        let s = self.store.read(cx);
        let targets: Vec<lucem_core::ComputeTarget> = lucem_core::ComputeTarget::available();
        // A dropdown with short names; a runtime that cannot run here says why in its entry
        let mut names: Vec<SharedString> = vec!["Automatic".into()];
        names.extend(targets.iter().map(|t| {
            let name = match t.name() {
                "wgpu" => "GPU · Vulkan / Metal",
                "cuda" => "GPU · CUDA",
                "cpu" => "CPU",
                "hip" => "GPU · ROCm",
                other => other,
            };
            SharedString::from(match t.unusable_reason() {
                Some(why) => format!("{name} ({why})"),
                None => name.to_string(),
            })
        }));
        let current =
            p.runtime.as_deref().and_then(|r| targets.iter().position(|t| t.name() == r)).map_or(0, |i| i + 1);
        let (st, keys) = (self.store.clone(), targets.iter().map(|t| t.name().to_string()).collect::<Vec<_>>());
        let pick = MenuSelect::new("set-runtime", names, Some(current), move |i, _, cx| {
            let r = if i == 0 { None } else { keys.get(i - 1).cloned() };
            st.update(cx, |s, cx| s.set_runtime(r, cx));
        });
        // The chosen one cannot run here: said right under it (`proximity`)
        let chosen_problem =
            p.runtime.as_deref().and_then(|r| lucem_core::ComputeTarget::parse(r).ok()).and_then(|t| {
                t.unusable_reason().map(|why| {
                    format!(
                        "{} cannot run here: {why}. The first runtime that runs is used instead.",
                        t.name().to_uppercase()
                    )
                })
            });
        // The device as a status: a dot and words (the dot never alone)
        let (dot, words) = match (&s.device, s.prefs.runtime.as_deref()) {
            (Some(d), _) => (color::success(), d.label.clone()),
            (None, _) => (color::text_muted(), "Idle · starts when a result or the 3D view needs it".to_string()),
        };
        let st = self.store.clone();
        let st2 = self.store.clone();
        let test = h_flex()
            .gap(px(theme::SM))
            .child(
                Button::new("set-test-device")
                    .outline()
                    .small()
                    .icon(Icon::new(IconName::Play))
                    .label("Test")
                    .on_click(move |_, _, cx| st.update(cx, |s, cx| s.test_device(cx))),
            )
            .child(
                Button::new("set-restart-device")
                    .ghost()
                    .small()
                    .icon(Icon::new(IconName::RotateCcw))
                    .label("Restart")
                    .tooltip("Close the device and open it again (after it stopped responding)")
                    .on_click(move |_, _, cx| {
                        st2.update(cx, |s, cx| {
                            s.drop_device(cx);
                            s.ensure_device(cx);
                        })
                    }),
            );
        v_flex()
            .children(server)
            .child(
                v_flex()
                    .child(Self::row(
                        if cfg!(target_family = "wasm") { "Browser backend" } else { "Backend" },
                        "Where images are computed. Switching applies at once: results are computed again.",
                        "Automatic",
                        pick,
                    ))
                    .children(
                        chosen_problem.map(|t| div().pb(px(theme::SM)).text_xs().text_color(color::warning()).child(t)),
                    ),
            )
            .child(Self::row(
                "Device",
                "",
                "",
                h_flex()
                    .gap(px(theme::SM))
                    .child(div().size(px(8.)).rounded_full().bg(dot))
                    .child(div().text_sm().child(words)),
            ))
            .child(Self::row("Check", "Run a quick check on the device.", "", test))
            .into_any_element()
    }
}
