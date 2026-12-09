//! Code on the table: kitchen-editor's Console on a table (Python, Rust or SQL steps) on the rows
//! shown; a step's answer becomes the table shown, and Convert to script opens the steps in the
//! Code view. It runs on the project's one Console session, the Code view's too. lucem gives the
//! rows, its examples and where scripts are written. On a computer only (the steps run programs).

#[allow(unused_imports)]
use super::*;
#[cfg(not(target_family = "wasm"))]
use std::rc::Rc;

#[cfg(not(target_family = "wasm"))]
use kitchen_editor::{ConsoleEvent, ConsoleView, Rows, Session, TableHost};


/// The rows Analyze shows (the Code view's scripts folder is lucem's).
#[cfg(not(target_family = "wasm"))]
struct Host {
    analyze: WeakEntity<AnalyzeView>,
    /// The table before the steps (its rows as CSV), kept while a step's answer is shown: every
    /// step reads it, not the answer before it.
    original: std::cell::RefCell<Option<Arc<String>>>,
    /// Its columns (name, holds numbers), for the examples.
    original_columns: std::cell::RefCell<Vec<(String, bool)>>,
}

#[cfg(not(target_family = "wasm"))]
impl TableHost for Host {
    fn rows(&self, cx: &mut App) -> Option<Rows> {
        let answer_shown = self.analyze.upgrade().is_some_and(|a| {
            let a = a.read(cx);
            a.show_result && a.result.is_some()
        });
        let kept = self.original.borrow().clone();
        let csv = match (answer_shown, kept) {
            (true, Some(csv)) => csv,
            _ => {
                let csv = self
                    .analyze
                    .update(cx, |a, cx| {
                        let m = a.model(cx)?;
                        let order = a.order(&m, cx);
                        let columns = m.names.iter().cloned().zip(m.numeric.iter().copied()).collect();
                        Some((m.csv(&order), columns))
                    })
                    .ok()??;
                let (csv, columns) = csv;
                *self.original_columns.borrow_mut() = columns;
                let csv = Arc::new(csv);
                *self.original.borrow_mut() = Some(csv.clone());
                csv
            }
        };
        Some(Box::new(move || parse_csv(&csv).map_err(|e| e.to_string())))
    }

    fn script_path(&self, name: &str, _: &App) -> std::path::PathBuf {
        // The Code view's folder, so the script opens there
        lucem_app_viewmodels::data::tools::scripts_dir().join(name)
    }

    /// The columns of the table before the steps, for the examples (while a step's answer is
    /// shown, the ones kept with its rows).
    fn columns(&self, cx: &App) -> Vec<(String, bool)> {
        let Some(a) = self.analyze.upgrade() else { return Vec::new() };
        let a = a.read(cx);
        let kept = self.original_columns.borrow();
        if a.show_result && a.result.is_some() && !kept.is_empty() {
            return kept.clone();
        }
        let Some((m, _, _)) = a.shown.as_ref() else { return Vec::new() };
        m.names.iter().cloned().zip(m.numeric.iter().copied()).collect()
    }
}

/// The project's Console session: its files in the project's `.lucem/console/` (else lucem's
/// settings folder). The Code view's Console shows it too ([`AnalyzeView::console_session`]).
#[cfg(not(target_family = "wasm"))]
pub(super) fn session(store: &Entity<Store>, cx: &App) -> Session {
    let folder = store.read(cx).folder();
    let dir = match &folder {
        Some(f) => lucem_app_viewmodels::data::project_layout(f).app_dir().join("console"),
        None => crate::data::prefs::Prefs::dir().unwrap_or_else(std::env::temp_dir).join("console"),
    };
    Session::new(&folder.unwrap_or_else(|| dir.clone()), &dir)
}

/// The pane: the Console on Analyze's table, on `session`.
#[cfg(not(target_family = "wasm"))]
pub(super) fn table_code(
    session: Session,
    window: &mut Window,
    cx: &mut Context<AnalyzeView>,
) -> Entity<ConsoleView> {
    let host = Rc::new(Host { analyze: cx.weak_entity(), original: Default::default(), original_columns: Default::default() });
    // Its examples are written for the table shown (kitchen's), each ending with a plot
    let pane = cx.new(|cx| ConsoleView::for_table(host, session, "lucem's Analyze", window, cx));
    cx.subscribe_in(&pane, window, |a, _, e: &ConsoleEvent, window, cx| {
        match e {
            ConsoleEvent::Answer { step, table } => {
                a.result = Some((*step as u64, DataFrame::clone(table)));
                a.show_result = true;
            }
            ConsoleEvent::Status(s) => a.store.update(cx, |st, cx| st.set_status(s.clone(), cx)),
            // The steps as a script: lucem opens it in its Code view
            ConsoleEvent::Convert { path } => {
                let path = path.display().to_string();
                a.store.update(cx, |_, cx| cx.emit(AppEvent::OpenScriptInCode(path)));
            }
            // An example's plot of its answer: a plot view beside the table
            ConsoleEvent::Plot { kind, mapping } if kind.drawn_live() => {
                a.add_plot(*kind, window, cx);
                if let Some(p) = a.plots.last_mut() {
                    p.mapping = mapping.clone();
                }
            }
            // Restart or Clear: the table before the steps again
            ConsoleEvent::Reset => a.show_result = false,
            ConsoleEvent::Plot { .. } | ConsoleEvent::Show { .. } | ConsoleEvent::Made => {}
        }
        cx.notify();
    })
    .detach();
    pane
}

impl AnalyzeView {
    /// The Console view's content (a dock panel, placed like the other views).
    pub(super) fn code_view(&self) -> gpui_kit::AnyElement {
        #[cfg(not(target_family = "wasm"))]
        return div().size_full().min_h_0().child(self.table_code.clone()).into_any_element();
        #[cfg(target_family = "wasm")]
        EmptyState::new(
            IconName::SquareTerminal,
            "Code on the table",
            "Steps run programs: open the table in lucem's desktop app.",
        )
        .into_any_element()
    }

    /// The Console view shown or taken out, as `code_open` says (the Code button and the
    /// menus set it; a view needs the window to be placed, so it follows on the next draw).
    pub(super) fn sync_code_view(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        match (self.code_open, self.code_panel.is_some()) {
            (true, false) => cx.defer_in(window, |a, window, cx| a.add_code(window, cx)),
            (false, true) => cx.defer_in(window, |a, window, cx| a.remove_code(window, cx)),
            _ => {}
        }
    }

    /// The steps run so far: (language, rows of the answer).
    pub(super) fn code_steps(&self, cx: &App) -> Vec<(&'static str, usize)> {
        #[cfg(not(target_family = "wasm"))]
        return self.table_code.read(cx).steps().iter().map(|s| (s.language.title(), s.rows)).collect();
        #[cfg(target_family = "wasm")]
        {
            let _ = cx;
            Vec::new()
        }
    }

    /// Step `i` back in the editor.
    pub(super) fn open_step(&mut self, i: usize, window: &mut Window, cx: &mut Context<Self>) {
        #[cfg(not(target_family = "wasm"))]
        self.table_code.update(cx, |t, cx| t.open_step(i, window, cx));
        #[cfg(target_family = "wasm")]
        let _ = (i, window);
        self.code_open = true;
        cx.notify();
    }
}
