//! Scripts over a table (Python or Rust) and exporting steps as a script.

#[allow(unused_imports)]
use super::*;

// ----------------------------------------------------------------------------
// Code on tables
// ----------------------------------------------------------------------------

pub(super) const PYTHON_TABLE_RUNNER: &str = r#"import sys
folder = sys.argv[1]
code = open(folder + "/cell.py").read()
ns = {}
try:
    import polars as pl
    df = pl.read_csv(folder + "/in.csv")
    ns["pl"], kind = pl, "polars"
except ImportError:
    try:
        import pandas as pd
        df = pd.read_csv(folder + "/in.csv")
        ns["pd"], kind = pd, "pandas"
    except ImportError:
        import csv
        df = list(csv.DictReader(open(folder + "/in.csv")))
        kind = "rows"
ns["df"] = df
exec(compile(code, "cell", "exec"), ns)
out = ns.get("result", ns["df"])
if hasattr(out, "write_csv"):
    out.write_csv(folder + "/out.csv")
elif hasattr(out, "to_csv"):
    out.to_csv(folder + "/out.csv", index=False)
else:
    import csv
    rows = list(out)
    with open(folder + "/out.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        w.writeheader()
        w.writerows(rows)
"#;

/// What a Rust table cell is given: `df`, a [`Table`] (columns of numbers or text).
pub const RUST_TABLE_PRELUDE: &str = r#"#![allow(dead_code, unused, unused_mut)]
/// A column: numbers (`NaN` where empty) or text.
#[derive(Clone, Debug)]
pub enum Col { Num(Vec<f64>), Text(Vec<String>) }

/// A table: named columns of one length.
#[derive(Clone, Debug, Default)]
pub struct Table { pub names: Vec<String>, pub cols: Vec<Col> }

impl Table {
    pub fn len(&self) -> usize { self.cols.first().map_or(0, |c| match c { Col::Num(v) => v.len(), Col::Text(v) => v.len() }) }
    fn at(&self, name: &str) -> usize { self.names.iter().position(|n| n == name).unwrap_or_else(|| panic!("no column {name:?}; columns: {:?}", self.names)) }
    /// A column of numbers.
    pub fn num(&self, name: &str) -> Vec<f64> { match &self.cols[self.at(name)] { Col::Num(v) => v.clone(), Col::Text(v) => v.iter().map(|s| s.parse().unwrap_or(f64::NAN)).collect() } }
    /// A column as text.
    pub fn text(&self, name: &str) -> Vec<String> { match &self.cols[self.at(name)] { Col::Text(v) => v.clone(), Col::Num(v) => v.iter().map(|x| x.to_string()).collect() } }
    /// The rows where `keep` is true.
    pub fn filter(&self, keep: &[bool]) -> Table {
        let pick = |i: usize| keep.get(i).copied().unwrap_or(false);
        Table { names: self.names.clone(), cols: self.cols.iter().map(|c| match c {
            Col::Num(v) => Col::Num(v.iter().enumerate().filter(|(i, _)| pick(*i)).map(|(_, x)| *x).collect()),
            Col::Text(v) => Col::Text(v.iter().enumerate().filter(|(i, _)| pick(*i)).map(|(_, x)| x.clone()).collect()),
        }).collect() }
    }
    /// Adds (or replaces) a column of numbers.
    pub fn with_num(mut self, name: &str, v: Vec<f64>) -> Table { self.put(name, Col::Num(v)); self }
    /// Adds (or replaces) a column of text.
    pub fn with_text(mut self, name: &str, v: Vec<String>) -> Table { self.put(name, Col::Text(v)); self }
    fn put(&mut self, name: &str, c: Col) { match self.names.iter().position(|n| n == name) { Some(i) => self.cols[i] = c, None => { self.names.push(name.into()); self.cols.push(c); } } }
    /// Only these columns, in this order.
    pub fn select(&self, names: &[&str]) -> Table { Table { names: names.iter().map(|s| s.to_string()).collect(), cols: names.iter().map(|n| self.cols[self.at(n)].clone()).collect() } }
    /// Sorted by a column.
    pub fn sort_by(&self, name: &str, descending: bool) -> Table {
        let c = &self.cols[self.at(name)];
        let mut idx: Vec<usize> = (0..self.len()).collect();
        match c { Col::Num(v) => idx.sort_by(|&a, &b| v[a].total_cmp(&v[b])), Col::Text(v) => idx.sort_by(|&a, &b| v[a].cmp(&v[b])) }
        if descending { idx.reverse(); }
        Table { names: self.names.clone(), cols: self.cols.iter().map(|c| match c { Col::Num(v) => Col::Num(idx.iter().map(|&i| v[i]).collect()), Col::Text(v) => Col::Text(idx.iter().map(|&i| v[i].clone()).collect()) }).collect() }
    }
}

fn parse(text: &str) -> Table {
    let mut lines = text.lines();
    let names: Vec<String> = lines.next().unwrap_or("").split(',').map(|s| s.trim_matches('"').to_string()).collect();
    let rows: Vec<Vec<String>> = lines.filter(|l| !l.is_empty()).map(|l| l.split(',').map(|s| s.trim_matches('"').to_string()).collect()).collect();
    let cols = (0..names.len()).map(|c| {
        let v: Vec<String> = rows.iter().map(|r| r.get(c).cloned().unwrap_or_default()).collect();
        if v.iter().all(|s| s.is_empty() || s == "null" || s.parse::<f64>().is_ok()) { Col::Num(v.iter().map(|s| s.parse().unwrap_or(f64::NAN)).collect()) } else { Col::Text(v) }
    }).collect();
    Table { names, cols }
}

fn write(t: &Table) -> String {
    let mut o = t.names.join(",") + "\n";
    for i in 0..t.len() {
        let row: Vec<String> = t.cols.iter().map(|c| match c { Col::Num(v) => if v[i].is_nan() { String::new() } else { v[i].to_string() }, Col::Text(v) => if v[i].contains(',') { format!("\"{}\"", v[i]) } else { v[i].clone() } }).collect();
        o += &(row.join(",") + "\n");
    }
    o
}

fn run(mut df: Table) -> Result<Table, String> {
__USER_CODE__
    #[allow(unreachable_code)]
    Ok(df)
}

fn main() {
    let dir = std::path::PathBuf::from(std::env::args().nth(1).expect("folder"));
    let t = parse(&std::fs::read_to_string(dir.join("in.csv")).unwrap());
    match run(t) {
        Ok(out) => std::fs::write(dir.join("out.csv"), write(&out)).unwrap(),
        Err(e) => { eprintln!("{e}"); std::process::exit(1); }
    }
}
"#;

/// Starter code for a table cell.
pub fn table_template(lang: Language) -> &'static str {
    match lang {
        Language::Python => {
            "# `df` is the table (Polars, else pandas). Leave the result in `df` (or `result`).\ndf = df.filter(pl.col(\"class\") == \"Region\") if \"pl\" in dir() else df\n"
        }
        Language::Rust => {
            "// `df` is a Table: df.num(\"col\"), df.text(\"col\"), df.filter(&keep), df.with_num(name, v), df.sort_by(name, desc).\nlet keep: Vec<bool> = df.text(\"class\").iter().map(|c| c == \"Region\").collect();\ndf = df.filter(&keep);\n"
        }
    }
}

/// Runs a table cell on `csv` (with a header row), giving the result as CSV.
pub fn run_table(lang: Language, code: &str, csv: &str) -> Result<String, String> {
    let dir = scratch()?;
    std::fs::write(dir.join("in.csv"), csv).map_err(|e| e.to_string())?;
    let result = (|| {
        match lang {
            Language::Python => {
                std::fs::write(dir.join("cell.py"), code).map_err(|e| e.to_string())?;
                let runner = dir.join("runner.py");
                std::fs::write(&runner, PYTHON_TABLE_RUNNER).map_err(|e| e.to_string())?;
                run_program(crate::data::tools::python_command().arg(&runner).arg(&dir), "Python")?;
            }
            Language::Rust => {
                let bin = compile_rust(&RUST_TABLE_PRELUDE.replace("__USER_CODE__", code), &read_crates(code)?)?;
                run_program(Command::new(bin).arg(&dir), "Rust")?;
            }
        }
        std::fs::read_to_string(dir.join("out.csv")).map_err(|e| format!("no result table: {e}"))
    })();
    let _ = std::fs::remove_dir_all(&dir);
    result
}

/// A whole script of table steps, for export (each step as written, in order).
pub fn export_steps(lang: Language, steps: &[String]) -> String {
    let c = lang.comment();
    let mut out = format!("{c} Table steps exported from lucem's Analyze ({}).\n", lang.title());
    for (i, s) in steps.iter().enumerate() {
        out.push_str(&format!("\n{c} Step {}\n{}\n", i + 1, s.trim_end()));
    }
    out
}
