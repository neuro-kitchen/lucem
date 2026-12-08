//! The rows: what the table is made from, the filters and search, the grid's source, selected rows
//! and their previews.

#[allow(unused_imports)]
use super::*;

impl AnalyzeView {
    /// What the region and cell tables are made from (no copy: the object lists are shared).
    pub(super) fn snapshot(&self, cx: &Context<Self>) -> Option<Snapshot> {
        let s = self.store.read(cx);
        let image = s.doc.active_image.clone()?;
        Some(Snapshot {
            annotations: s.doc.annotations_of(&image).cloned().collect(),
            cells: s.objects.cells.get(&image).cloned().unwrap_or_default(),
            tiles: s.objects.tiles.get(&image).cloned().unwrap_or_default(),
            um: s.active_pyramid().and_then(|p| p.pixel_size_um),
            hierarchy: s.hierarchy_if_current(&image),
            revisions: (s.annotations_rev, s.objects.rev),
            image,
        })
    }

    /// The filter of each column that has one.
    pub(super) fn filter_values(&self, m: &Model, cx: &Context<Self>) -> Vec<(usize, String)> {
        parse_filters(m, &self.filter.read(cx).value())
    }

    /// The rows of `m` that pass the filters and search, from the cache when the table, filters
    /// and search are those it was made for.
    pub(super) fn cached_order(&mut self, m: &Arc<Model>, cx: &Context<Self>) -> Arc<Vec<usize>> {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (Arc::as_ptr(m) as usize, self.filter_values(m, cx), self.search.read(cx).value().to_string()).hash(&mut h);
        let key = h.finish();
        if let Some((k, o)) = &self.order_cache
            && *k == key
        {
            return o.clone();
        }
        // Filters and search only: the grid applies its own sort (`order`), which starts from here.
        let o = Arc::new(m.order(&self.filter_values(m, cx), &self.search.read(cx).value(), None));
        self.order_cache = Some((key, o.clone()));
        o
    }

    /// The rows shown, in the grid's order: filters and search, then the grid's sort.
    pub(super) fn order(&mut self, m: &Arc<Model>, cx: &Context<Self>) -> Vec<usize> {
        let base = self.cached_order(m, cx);
        let rows = self.grid_rows(m, base, cx);
        rows.order(&RowView { sort: self.grid.read(cx).sort(), only: None }).as_ref().clone()
    }

    /// The grid's source for `m`'s rows `base`, made again (and given to the grid) when either
    /// changes; the grid keeps its sort.
    pub(super) fn grid_rows(
        &mut self,
        m: &Arc<Model>,
        base: Arc<Vec<usize>>,
        _cx: &Context<Self>,
    ) -> Arc<DataFrameRows> {
        let key = (Arc::as_ptr(m) as usize as u64) ^ ((Arc::as_ptr(&base) as usize as u64).rotate_left(32));
        if let Some((k, r)) = &self.grid_rows
            && *k == key
        {
            return r.clone();
        }
        let name = self.tab.clone().unwrap_or_else(|| "regions".into());
        let rows = Arc::new(DataFrameRows::new(m.clone(), base, name));
        self.grid_rows = Some((key, rows.clone()));
        rows
    }

    /// Feeds the grid the rows on screen when they changed (keeping its sort).
    pub(super) fn feed_grid(&mut self, cx: &mut Context<Self>) {
        let Some((m, base, has_previews)) = self.shown.clone() else { return };
        let before = self.grid_rows.as_ref().map(|(k, _)| *k);
        let rows = self.grid_rows(&m, base, cx);
        if before == self.grid_rows.as_ref().map(|(k, _)| *k) && self.grid.read(cx).row_count() == rows.total() {
            return;
        }
        let provider: Option<Arc<dyn kitchen_table::ThumbnailProvider>> = if has_previews {
            let s = self.store.read(cx);
            s.doc.active().and_then(|img| {
                let py = s.pyramids.get(&img.id)?.clone();
                let cursor_z = s.cursor().map_or(0, |c| c[0]);
                let displays: Vec<ChannelDisplay> = img
                    .channels
                    .iter()
                    .map(|c| ChannelDisplay {
                        visible: c.visible,
                        color: [c.color[0] as f32 / 255.0, c.color[1] as f32 / 255.0, c.color[2] as f32 / 255.0],
                        min: c.min,
                        max: c.max,
                        gamma: c.gamma,
                    })
                    .collect();
                let shapes: Vec<Option<(Annotation, [u8; 3])>> =
                    (0..m.rows()).map(|r| self.row_shape(&m, r, cx)).collect();
                Some(Arc::new(thumbnails::ObjectThumbnails::new(py, displays, cursor_z, shapes))
                    as Arc<dyn kitchen_table::ThumbnailProvider>)
            })
        } else {
            None
        };
        self.grid.update(cx, |g, cx| {
            let sort = g.sort();
            let thumb_state = g.thumbnail_state().unwrap_or_else(|| ThumbnailState {
                enabled: has_previews,
                width: PREVIEW,
                ..Default::default()
            });
            g.set_source(rows.columns(), rows.total(), rows.clone(), cx);
            g.set_thumbnails(provider, thumb_state, cx);
            g.set_sort(sort, cx);
        });
    }

    /// Rows picked in the grid (rows of the table): their shapes revealed, or their objects
    /// selected.
    pub(super) fn select_rows(&mut self, rows: &[usize], cx: &mut Context<Self>) {
        let Some((m, _, _)) = self.shown.clone() else { return };
        for (k, &r) in rows.iter().enumerate() {
            if let Some(id) = m.text_of("id").and_then(|ids| ids.get(r)).cloned() {
                self.store.update(cx, |s, cx| s.reveal_annotation(&id, cx));
            } else if let Some(o) = m.text_of("object").and_then(|o| o.get(r)).cloned() {
                self.store.update(cx, |s, cx| s.select_object(o, k > 0, cx));
            }
        }
        // Their previews
        let shapes: Vec<(Annotation, [u8; 3])> =
            rows.iter().take(24).filter_map(|&r| self.row_shape(&m, r, cx)).collect();
        self.request_previews(shapes, cx);
    }

    /// Writes the rows shown as CSV in the project's `results/` (or in the working folder's).
    pub(super) fn export(&self, csv: String, name: &str, rows: usize, cx: &mut Context<Self>) {
        let folder = self.store.read(cx).folder().or_else(|| std::env::current_dir().ok()).unwrap_or_default();
        let path = lucem_app_viewmodels::data::result_path(&folder, &format!("{}.csv", name.replace([' ', '/'], "_")));
        let msg = match std::fs::write(&path, csv) {
            Ok(()) => format!("Exported {rows} rows to {}", path.display()),
            Err(e) => format!("Export failed: {e}"),
        };
        self.store.update(cx, |s, cx| s.set_status(msg, cx));
    }

    // ------------------------------------------------------------------------
    // Previews
    // ------------------------------------------------------------------------

    /// The preview key of an annotation (its id and shape).
    pub(super) fn preview_key(a: &Annotation) -> String {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        format!("{:?}{:?}", a.shape, a.z).hash(&mut h);
        format!("{}#{:x}", a.id, h.finish())
    }

    /// The shape a row's preview outlines: its annotation, or a detected object's outline.
    pub(super) fn row_shape(&self, m: &Model, r: usize, cx: &Context<Self>) -> Option<(Annotation, [u8; 3])> {
        let s = self.store.read(cx);
        if let Some(id) = m.text_of("id").map(|ids| &ids[r]) {
            let a = s.doc.annotations.iter().find(|a| &a.id == id)?;
            return Some((a.clone(), s.doc.class(&a.class).map_or([255, 255, 0], |c| c.color)));
        }
        let key = m.text_of("object")?.get(r)?;
        let img = s.doc.active_image.clone()?;
        let (list, n) = match key.split_at(1) {
            ("c", n) => (s.objects.cells.get(&img)?, n),
            ("t", n) => (s.objects.tiles.get(&img)?, n),
            _ => return None,
        };
        let id: u32 = n.parse().ok()?;
        let o = list.iter().find(|o| o.id == id)?;
        let class = o.class.clone().unwrap_or_else(|| "Cell".into());
        let color = s.doc.class(&class).map_or([90, 200, 255], |c| c.color);
        Some((
            Annotation {
                id: key.clone(),
                image: img,
                shape: crate::domain::annotation::Shape::Polygon {
                    points: o.nucleus.clone().unwrap_or_else(|| o.roi.clone()),
                },
                class,
                note: String::new(),
                z: None,
            },
            color,
        ))
    }

    /// Makes the previews of the rows on screen that have none (off the UI thread).
    pub(super) fn request_previews(&mut self, shapes: Vec<(Annotation, [u8; 3])>, cx: &mut Context<Self>) {
        if self.preview_task.is_some() {
            return;
        }
        let s = self.store.read(cx);
        let Some(img) = s.doc.active().cloned() else { return };
        let Some(py) = s.pyramids.get(&img.id).cloned() else { return };
        let cursor_z = s.cursor().map_or(0, |c| c[0]);
        let displays: Vec<ChannelDisplay> = img
            .channels
            .iter()
            .map(|c| ChannelDisplay {
                visible: c.visible,
                color: [c.color[0] as f32 / 255.0, c.color[1] as f32 / 255.0, c.color[2] as f32 / 255.0],
                min: c.min,
                max: c.max,
                gamma: c.gamma,
            })
            .collect();
        let todo: Vec<(String, Annotation, [u8; 3])> = shapes
            .into_iter()
            .map(|(a, c)| (Self::preview_key(&a), a, c))
            .filter(|(k, _, _)| !self.previews.contains_key(k) && !self.pending.contains(k))
            .take(24)
            .collect();
        if todo.is_empty() {
            return;
        }
        for (k, _, _) in &todo {
            self.pending.insert(k.clone());
        }
        let work = cx.background_spawn(async move {
            todo.into_iter()
                .filter_map(|(k, a, c)| preview(&py, &displays, &a, c, cursor_z).map(|i| (k, i)))
                .collect::<Vec<_>>()
        });
        self.preview_task = Some(cx.spawn(async move |this, cx| {
            let done = work.await;
            let _ = this.update(cx, |v, cx| {
                for (k, i) in done {
                    v.pending.remove(&k);
                    v.previews.insert(k, i);
                }
                v.pending.clear();
                v.preview_task = None;
                cx.notify();
            });
        }));
    }

    // ------------------------------------------------------------------------
    // Code
    // ------------------------------------------------------------------------

    /// Shows the code pane (from the Analyze and Automate menus).
    pub fn open_code(&mut self, cx: &mut Context<Self>) {
        self.code_open = true;
        cx.notify();
    }

    pub(super) fn set_lang(&mut self, lang: Language, window: &mut Window, cx: &mut Context<Self>) {
        if self.lang == lang {
            return;
        }
        self.lang = lang;
        let code_lang = if lang == Language::Python { CodeLanguage::Python } else { CodeLanguage::Rust };
        self.editor = cx.new(|cx| CodeView::new(code_lang, script::table_template(lang), window, cx).editable(true));
        super::attach_server(&self.editor, code_lang, &self.store, cx);
        cx.notify();
    }
}
