//! Code on the table: a Python or Rust cell run on the rows shown, its steps, exported as a script.

#[allow(unused_imports)]
use super::*;

impl AnalyzeView {
    /// Runs the cell on the rows shown; the result becomes the table shown and a step.
    pub(super) fn run_code(&mut self, cx: &mut Context<Self>) {
        if self.running {
            return;
        }
        let Some(m) = self.model(cx) else { return };
        let order = self.order(&m, cx);
        let csv = m.csv(&order);
        let code = self.editor.read(cx).text(cx);
        let lang = self.lang;
        self.running = true;
        self.code_error = None;
        cx.notify();
        let work = cx.background_spawn(async move {
            script::run_table(lang, &code, &csv)
                .and_then(|out| parse_csv(&out).map_err(|e| e.to_string()))
                .map(|df| (df, code))
        });
        cx.spawn(async move |this, cx| {
            let done = work.await;
            let _ = this.update(cx, |v, cx| {
                v.running = false;
                match done {
                    Ok((df, code)) => {
                        let rows = df.height();
                        let generation = v.steps.len() as u64 + 1;
                        v.steps.push(Step { lang, code, rows });
                        v.result = Some((generation, df));
                        v.show_result = true;
                        v.store.update(cx, |s, cx| s.set_status(format!("Step {generation}: {rows} rows"), cx));
                    }
                    Err(e) => v.code_error = Some(e),
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub(super) fn export_steps(&self, cx: &mut Context<Self>) {
        let Some(first) = self.steps.first() else { return };
        let lang = first.lang;
        let codes: Vec<String> = self
            .steps
            .iter()
            .map(|s| {
                if s.lang == lang {
                    s.code.clone()
                } else {
                    format!(
                        "{} ({} step, run separately):\n{}",
                        if lang == Language::Python { "#" } else { "//" },
                        s.lang.title(),
                        s.code
                    )
                }
            })
            .collect();
        let folder = self.store.read(cx).folder().or_else(|| std::env::current_dir().ok()).unwrap_or_default();
        let path = lucem_app_viewmodels::data::result_path(&folder, &format!("table_steps.{}", lang.extension()));
        let msg = match std::fs::write(&path, script::export_steps(lang, &codes)) {
            Ok(()) => format!("Steps written to {}", path.display()),
            Err(e) => format!("Could not write the steps: {e}"),
        };
        self.store.update(cx, |s, cx| s.set_status(msg, cx));
    }
}

impl AnalyzeView {
    /// The code pane under the table.
    pub(super) fn code_pane(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let me = cx.entity().downgrade();
        let langs = Language::ALL.into_iter().map(|l| {
            let me = me.clone();
            Button::new(SharedString::from(format!("code-lang-{}", l.title())))
                .ghost()
                .xsmall()
                .label(l.title())
                .selected(self.lang == l)
                .on_click(move |_, window, cx| {
                    let _ = me.update(cx, |a, cx| a.set_lang(l, window, cx));
                })
        });
        let (run, tmpl, exp) = (me.clone(), me.clone(), me.clone());
        let lang = self.lang;
        v_flex()
            .flex_none()
            .h(px(250.))
            .border_t_1()
            .border_color(color::border())
            .bg(color::chrome())
            .capture_key_down(cx.listener(|a, e: &KeyDownEvent, _, cx| {
                if e.keystroke.key == "enter" && (e.keystroke.modifiers.control || e.keystroke.modifiers.platform) {
                    a.run_code(cx);
                    cx.stop_propagation();
                }
            }))
            .child(
                h_flex()
                    .flex_none()
                    .h(px(32.))
                    .px(px(theme::SM))
                    .gap(px(theme::XS))
                    .child(Icon::new(IconName::SquareTerminal).small())
                    .child(div().text_xs().font_weight(FontWeight::SEMIBOLD).child("Code on the table"))
                    .children(langs)
                    .child(
                        Button::new("code-run")
                            .primary()
                            .xsmall()
                            .icon(Icon::new(IconName::Play))
                            .label(if self.running { "Running…" } else { "Run  Ctrl+Enter" })
                            .disabled(self.running)
                            .on_click(move |_, _, cx| {
                                let _ = run.update(cx, |a, cx| a.run_code(cx));
                            }),
                    )
                    .child(Button::new("code-template").ghost().xsmall().label("Example").on_click(
                        move |_, window, cx| {
                            let _ = tmpl.update(cx, |a, cx| {
                                let t = script::table_template(lang);
                                a.editor.update(cx, |e, cx| e.set_text(t, window, cx));
                            });
                        },
                    ))
                    .child(
                        Button::new("code-export")
                            .ghost()
                            .xsmall()
                            .icon(Icon::new(IconName::Download))
                            .label("Export steps")
                            .disabled(self.steps.is_empty())
                            .on_click(move |_, _, cx| {
                                let _ = exp.update(cx, |a, cx| a.export_steps(cx));
                            }),
                    )
                    .child(div().flex_1())
                    .child(div().text_xs().text_color(color::text_muted()).child(match lang {
                        Language::Python => "`df`: Polars (else pandas); leave the result in `df` or `result`",
                        Language::Rust => "`df`: Table — num(), text(), filter(), with_num(), sort_by()",
                    })),
            )
            .children(self.code_error.clone().map(|e| {
                div()
                    .flex_none()
                    .max_h(px(64.))
                    .overflow_hidden()
                    .px(px(theme::SM))
                    .text_xs()
                    .font_family("monospace")
                    .text_color(color::danger())
                    .child(e)
            }))
            .child(div().flex_1().min_h_0().px(px(theme::SM)).pb(px(theme::SM)).child(self.editor.clone()))
    }
}
