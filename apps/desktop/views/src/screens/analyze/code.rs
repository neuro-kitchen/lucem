//! Code on the table: kitchen-editor's [`TableCode`] (Python, Rust or SQL steps) on the rows shown;
//! a step's answer becomes the table shown. lucem gives the rows, its examples and where steps are
//! exported. On a computer only (the steps run programs).

#[allow(unused_imports)]
use super::*;
#[cfg(not(target_family = "wasm"))]
use std::rc::Rc;

#[cfg(not(target_family = "wasm"))]
use kitchen_editor::table_code::{Rows, TableCode, TableCodeEvent, TableCodeHost, TableLanguage};

/// lucem's examples: its own columns (`class`, `area_um2`).
#[cfg(not(target_family = "wasm"))]
const EXAMPLES: [(TableLanguage, &str); 3] = [
    (
        TableLanguage::Python,
        "# `df` is the rows shown (Polars, else pandas). Leave the result in `df` (or `result`).\ndf = df.filter(pl.col(\"class\") == \"Region\") if \"pl\" in dir() else df\n",
    ),
    (
        TableLanguage::Rust,
        "// `df` is the rows shown: df.number(\"col\")?, df.text(\"col\")?, df.filter(|row| …), df.with(name, values).\nlet keep: Vec<bool> = df.text(\"class\")?.iter().map(|c| c == \"Region\").collect();\ndf = df.filter(|row| keep[row]);\n",
    ),
    (
        TableLanguage::Sql,
        "-- The rows shown are the table `t`; the query's answer becomes the table shown.\nSELECT class, count(*) AS n, avg(area_um2) AS mean_area_um2\nFROM t\nGROUP BY class\nORDER BY n DESC\n",
    ),
];

/// The rows Analyze shows, and the project's results folder.
#[cfg(not(target_family = "wasm"))]
struct Host {
    analyze: WeakEntity<AnalyzeView>,
    store: Entity<Store>,
}

#[cfg(not(target_family = "wasm"))]
impl TableCodeHost for Host {
    fn rows(&self, cx: &mut App) -> Option<Rows> {
        let csv = self
            .analyze
            .update(cx, |a, cx| {
                let m = a.model(cx)?;
                let order = a.order(&m, cx);
                Some(m.csv(&order))
            })
            .ok()??;
        Some(Box::new(move || parse_csv(&csv).map_err(|e| e.to_string())))
    }

    fn export_path(&self, name: &str, cx: &App) -> std::path::PathBuf {
        let folder = self.store.read(cx).folder().or_else(|| std::env::current_dir().ok()).unwrap_or_default();
        lucem_app_viewmodels::data::result_path(&folder, name)
    }
}

/// The pane, its files in the project's `.lucem/table-code/` (else lucem's settings folder).
#[cfg(not(target_family = "wasm"))]
pub(super) fn table_code(
    store: &Entity<Store>,
    window: &mut Window,
    cx: &mut Context<AnalyzeView>,
) -> Entity<TableCode> {
    let folder = store.read(cx).folder();
    let dir = match &folder {
        Some(f) => lucem_app_viewmodels::data::project_layout(f).app_dir().join("table-code"),
        None => crate::data::prefs::Prefs::dir().unwrap_or_else(std::env::temp_dir).join("table-code"),
    };
    let folder = folder.unwrap_or_else(|| dir.clone());
    let host = Rc::new(Host { analyze: cx.weak_entity(), store: store.clone() });
    let pane = cx.new(|cx| {
        EXAMPLES.into_iter().fold(TableCode::new(host, &folder, dir, "lucem's Analyze", window, cx), |t, (l, text)| {
            t.example(l, text, window, cx)
        })
    });
    cx.subscribe(&pane, |a, _, e: &TableCodeEvent, cx| {
        match e {
            TableCodeEvent::Ran { step, table } => {
                a.result = Some((*step as u64, DataFrame::clone(table)));
                a.show_result = true;
            }
            TableCodeEvent::Status(s) => a.store.update(cx, |st, cx| st.set_status(s.clone(), cx)),
        }
        cx.notify();
    })
    .detach();
    pane
}

impl AnalyzeView {
    /// The code pane under the table.
    pub(super) fn code_pane(&self) -> impl IntoElement + use<> {
        let pane = div().flex_none().h(px(250.)).border_t_1().border_color(color::border());
        #[cfg(not(target_family = "wasm"))]
        let pane = pane.child(self.table_code.clone());
        #[cfg(target_family = "wasm")]
        let pane = pane.child(EmptyState::new(
            IconName::SquareTerminal,
            "Code on the table",
            "Steps run programs: open the table in lucem's desktop app.",
        ));
        pane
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
