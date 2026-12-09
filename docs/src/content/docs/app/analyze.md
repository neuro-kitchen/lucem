---
title: Analyze
description: Tables and plots of what was measured.
sidebar:
  order: 3
---

Analyze lists what was measured on the image shown: its **regions and shapes**, its **cells**
and **tiles** (histology), and each result view's table.

![Analyze workspace data table with column filters and measurements](/lucem/screenshots/06_analysis_data-table.png)

## The table

- Filter each column (`> 10`, `1..20`, `= stroma`), search every column, sort by a header.
- Above the header, each column's summary: missing and distinct values, a histogram for numbers, the most common values for text (of the rows the filters keep). Click a summary to select its column; the bar above folds it.
- A row's thumbnail shows its shape on the image (**Show thumbnails** in the table's menu).
- Click a row to select that shape or cell; it shows in Explore.
- **Table → Export CSV** writes the rows shown.
- **Table → Code on the table** runs a Python, Rust or SQL step on the table as it was before the steps (`df`, `t` in SQL: never changed); its answer (`result`, a query's rows) is the table shown next. Restart or Clear shows the table before the steps again. **Example** writes a step for your table's own columns; its answer's card has a button that opens a plot of it.

## Views

The table, plots and the Console (Code) are views, as in Explore: tabs you drag into splits, arranged from **+** in
a tab. Plots draw the rows the table shows, filters included.

Plots are kitchen-plot's, the same list every neuro-kitchen app has, by family:

| Family | Plots |
|---|---|
| Distribution | Histogram, Density, ECDF, Boxplot, Violin |
| Correlation | Scatter, Hexbin, Density 2D, Heatmap and Correlogram (correlations of the number columns) |
| Ranking | Barplot: a measurement's mean ± 95 % CI per group, or the rows per group |
| Evolution | Line plot, Time series, Connected scatter, Area |

Each plot asks for its columns by role (X, Y, Groups); it starts with a number column named
`area…` and splits by `class` where it compares groups. A project saved by an older lucem
opens its plots as before (Box plot → Boxplot, Counts → Barplot).

A plot's tab switches its kind. The hierarchy (left) and the selection and summary pane (right)
show and hide from the ends of the bar.

![Interactive plots in the Analyze workspace](/lucem/screenshots/06_b_analysis_plots.png)
