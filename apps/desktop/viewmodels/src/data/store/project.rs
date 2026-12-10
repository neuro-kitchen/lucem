//! Projects and images: new, save, open, pyramids and their histograms.

#[allow(unused_imports)]
use super::*;

impl Store {
    // ------------------------------------------------------------------------
    // Projects
    // ------------------------------------------------------------------------

    /// A new, empty project (not saved anywhere yet).
    pub fn new_project(&mut self, cx: &mut Context<Self>) {
        let before = std::mem::take(&mut self.doc);
        self.undo.record(before, "New project".into());
        self.sel.layers.clear();
        self.project_file = None;
        crate::data::tools::set_scripts_dir(None);
        kitchen_shell::python_env::set_project(None);
        self.objects = Default::default();
        self.plugins = crate::plugin::PluginState::new();
        self.pyramids.clear();
        self.results.clear();
        self.sel.shapes.clear();
        self.after_change(Changed::Images, cx);
        self.set_status("New project", cx);
    }

    /// Saves the project as `<folder>/project.lucem.json` and keeps saving there.
    pub fn save_in(&mut self, folder: PathBuf, cx: &mut Context<Self>) {
        let file = folder.join(PROJECT_FILE);
        if self.doc.name == "Untitled"
            && let Some(n) = folder.file_name()
        {
            self.doc.name = n.to_string_lossy().into_owned();
        }
        // Image paths inside the folder become relative (the folder can move)
        let old = self.folder();
        for img in &mut self.doc.images {
            let abs = ProjectDoc::resolve(&img.path, old.as_deref());
            img.path = ProjectDoc::stored_path(&abs, Some(&folder));
        }
        match self.doc.save(&file) {
            Ok(()) => {
                self.project_file = Some(file.clone());
                crate::data::tools::set_scripts_dir(file.parent().map(|d| crate::data::script::scripts_dir(Some(d))));
                kitchen_shell::python_env::set_project(file.parent().map(|d| d.to_path_buf()));
                self.prefs.push_recent(&file);
                self.save_prefs();
                let images: Vec<String> = self.doc.images.iter().map(|i| i.id.clone()).collect();
                self.objects_persist(images, cx);
                for p in crate::plugin::plugins() {
                    p.saved(self, cx);
                }
                let _ = self.layout.save(&folder);
                record_project(&folder, &self.doc.images);
                self.set_status(format!("Project saved in {}", crate::domain::paths::short_path(&folder)), cx);
            }
            Err(e) => self.set_status(format!("Project not saved: {e}"), cx),
        }
        cx.emit(AppEvent::Document(Changed::Project));
    }

    pub(super) fn open_project(&mut self, file: PathBuf, cx: &mut Context<Self>) {
        match ProjectDoc::load(&file) {
            Ok(doc) => {
                self.undo = Default::default();
                self.sel.layers.clear();
                self.doc = doc;
                // A project saved under the old name is saved again as the new one
                let file = if file.file_name().is_some_and(|n| n == crate::domain::project::OLD_PROJECT_FILE) {
                    file.with_file_name(PROJECT_FILE)
                } else {
                    file
                };
                self.project_file = Some(file.clone());
                crate::data::tools::set_scripts_dir(file.parent().map(|d| crate::data::script::scripts_dir(Some(d))));
                kitchen_shell::python_env::set_project(file.parent().map(|d| d.to_path_buf()));
                self.pyramids.clear();
                self.results.clear();
                self.sel.shapes.clear();
                self.prefs.push_recent(&file);
                self.save_prefs();
                self.after_change(Changed::Images, cx);
                self.watch_scripts(cx);
                self.objects_load(cx);
                self.plugins = crate::plugin::PluginState::new();
                for p in crate::plugin::plugins() {
                    p.opened(self, cx);
                }
                if let Some(folder) = file.parent() {
                    self.layout = super::super::layout::Layout::load(folder);
                    self.layout_rev += 1;
                }
                self.set_workspace(Workspace::Explore, cx);
                self.set_status(format!("Opened project {}", self.doc.name), cx);
            }
            Err(e) => self.set_status(format!("Could not open the project: {e}"), cx),
        }
    }

    // ------------------------------------------------------------------------
    // Images
    // ------------------------------------------------------------------------

    /// Opens a project file or folder, an OME-Zarr container, an image file, or a sample
    /// (`sample:<name>`).
    pub fn open(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        let s = path.to_string_lossy();
        // `project.lumen.json`: a project saved under the old name (saved again as the new one)
        if s.ends_with(".lucem.json") || s.ends_with(".lumen.json") {
            return self.open_project(path, cx);
        }
        if path.is_dir() && path.join(PROJECT_FILE).is_file() {
            return self.open_project(path.join(PROJECT_FILE), cx);
        }
        if path.is_dir() && path.join(crate::domain::project::OLD_PROJECT_FILE).is_file() {
            return self.open_project(path.join(crate::domain::project::OLD_PROJECT_FILE), cx);
        }
        self.open_image(path, cx);
    }

    pub(super) fn open_image(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        // The same file again: show it
        if let Some(img) =
            self.doc.images.iter().find(|i| ProjectDoc::resolve(&i.path, self.folder().as_deref()) == path)
        {
            let id = img.id.clone();
            let _ = self.execute(Command::SelectImage { id }, cx);
            self.set_workspace(Workspace::Explore, cx);
            return;
        }
        let name = display_name(&path);
        self.opening.push(name.clone());
        self.set_status(format!("Opening {name}…"), cx);
        let task = cx.background_spawn({
            let path = path.clone();
            async move { open_pyramid(&path).map(|py| (default_channels(&py), py)) }
        });
        cx.spawn(async move |this, cx| {
            let result = task.await;
            let _ = this.update(cx, |s, cx| {
                s.opening.retain(|n| n != &name);
                match result {
                    Ok((channels, py)) => {
                        if !path.to_string_lossy().starts_with("sample:") {
                            s.prefs.push_recent(&path);
                            s.save_prefs();
                        }
                        let stored = ProjectDoc::stored_path(&path, s.folder().as_deref());
                        let summary = format!(
                            "{} · {} × {} px · {} channel(s) · {} level(s)",
                            py.name,
                            py.width(),
                            py.height(),
                            py.channels.len(),
                            py.levels.len()
                        );
                        let cmd = Command::AddImage { path: stored, name: py.name.clone(), channels };
                        if s.execute(cmd, cx).is_ok() {
                            let id = s.doc.images.last().map(|i| i.id.clone()).unwrap_or_default();
                            let py = Arc::new(py);
                            s.pyramids.insert(id.clone(), py.clone());
                            s.compute_histograms(&id, py, cx);
                            s.set_workspace(Workspace::Explore, cx);
                            s.set_status(format!("Opened {summary}"), cx);
                            cx.emit(AppEvent::ImageReady(id));
                        }
                    }
                    Err(e) => s.set_status(format!("Could not open {name}: {e}"), cx),
                }
                cx.notify();
            });
        })
        .detach();
    }

    /// Opens the images of the document that are not open yet (after opening a project, undo).
    pub(crate) fn ensure_pyramids(&mut self, cx: &mut Context<Self>) {
        let folder = self.folder();
        let missing: Vec<(String, PathBuf)> = self
            .doc
            .images
            .iter()
            .filter(|i| !self.pyramids.contains_key(&i.id) && !self.opening_ids.contains(&i.id))
            .map(|i| (i.id.clone(), ProjectDoc::resolve(&i.path, folder.as_deref())))
            .collect();
        self.pyramids.retain(|id, _| self.doc.image(id).is_some());
        for (id, path) in missing {
            self.opening_ids.insert(id.clone());
            let task = cx.background_spawn({
                let path = path.clone();
                async move { open_pyramid(&path) }
            });
            cx.spawn(async move |this, cx| {
                let result = task.await;
                let _ = this.update(cx, |s, cx| {
                    s.opening_ids.remove(&id);
                    match result {
                        Ok(py) => {
                            // Channels never shown before get their defaults
                            if s.doc.image(&id).is_some_and(|i| i.channels.len() != py.channels.len()) {
                                let channels = default_channels(&py);
                                if let Some(img) = s.doc.image_mut(&id) {
                                    img.channels = channels;
                                }
                            }
                            let py = Arc::new(py);
                            s.pyramids.insert(id.clone(), py.clone());
                            s.compute_histograms(&id, py, cx);
                            cx.emit(AppEvent::ImageReady(id));
                        }
                        Err(e) => {
                            // The docs viewer: a browser forgets picked files after a reload;
                            // picking them again reopens the session's images (see `prompt`)
                            #[cfg(target_family = "wasm")]
                            if super::super::remote::runs_alone() && !path.to_string_lossy().contains("/samples/") {
                                s.set_status(format!("Pick the folder (File › Open…) again to reopen {}: a browser forgets picked files after a reload", crate::domain::paths::short_path(&path)), cx);
                                cx.notify();
                                return;
                            }
                            s.set_status(format!("Could not open {}: {e}", crate::domain::paths::short_path(&path)), cx)
                        }
                    }
                    cx.notify();
                });
            })
            .detach();
        }
    }

    /// Histograms of every channel of `id` (coarsest level), in the background.
    pub(super) fn compute_histograms(&mut self, id: &str, py: Arc<Pyramid>, cx: &mut Context<Self>) {
        let id = id.to_string();
        let task = cx.background_spawn(async move {
            let level = py.coarsest();
            let l = py.levels[level].clone();
            (0..py.channels.len())
                .map(|c| {
                    // Every plane of a volume, not only the first
                    let v = py.read_block(level, c, [0, 0, 0], [l.depth, l.height, l.width]).unwrap_or_default();
                    let lo = v.iter().copied().filter(|x| x.is_finite()).fold(f32::MAX, f32::min);
                    let hi = v.iter().copied().filter(|x| x.is_finite()).fold(f32::MIN, f32::max);
                    let (lo, hi) = if hi > lo { (lo, hi) } else { (0.0, 1.0) };
                    ChannelHistogram { bins: geometry::histogram(&v, lo, hi, HIST_BINS), lo, hi }
                })
                .collect::<Vec<_>>()
        });
        cx.spawn(async move |this, cx| {
            let h = task.await;
            let _ = this.update(cx, |s, cx| {
                s.histograms.insert(id, h);
                cx.notify();
            });
        })
        .detach();
    }

    pub fn active_pyramid(&self) -> Option<&Arc<Pyramid>> {
        self.doc.active_image.as_ref().and_then(|id| self.pyramids.get(id))
    }

    /// The 3D cursor of the shown image, `[z, y, x]` in level-0 voxels (the centre until moved).
    pub fn cursor(&self) -> Option<[usize; 3]> {
        self.cursor_of(self.doc.active_image.as_deref()?)
    }

    /// The 3D cursor of image `id`.
    pub fn cursor_of(&self, id: &str) -> Option<[usize; 3]> {
        let py = self.pyramids.get(id)?;
        let dims = [py.depth(), py.height(), py.width()];
        let at = self.cursors.get(id).copied().unwrap_or([dims[0] / 2, dims[1] / 2, dims[2] / 2]);
        Some(std::array::from_fn(|a| at[a].min(dims[a].saturating_sub(1))))
    }

    /// Moves the 3D cursor of the shown image (clamped to it).
    pub fn set_cursor(&mut self, at: [usize; 3], cx: &mut Context<Self>) {
        let Some(id) = self.doc.active_image.clone() else { return };
        self.set_cursor_of(&id, at, cx);
    }

    /// Moves the 3D cursor of image `id` (clamped to it).
    pub fn set_cursor_of(&mut self, id: &str, at: [usize; 3], cx: &mut Context<Self>) {
        let id = id.to_string();
        let Some(py) = self.pyramids.get(&id) else { return };
        let dims = [py.depth(), py.height(), py.width()];
        let at: [usize; 3] = std::array::from_fn(|a| at[a].min(dims[a].saturating_sub(1)));
        if self.cursor_of(&id) != Some(at) {
            self.cursors.insert(id, at);
            cx.emit(AppEvent::Cursor);
            cx.notify();
        }
    }

    /// Moves the 3D cursor along one axis (`0` z, `1` y, `2` x) by `delta` voxels.
    pub fn nudge_cursor(&mut self, axis: usize, delta: i64, cx: &mut Context<Self>) {
        let Some(mut at) = self.cursor() else { return };
        at[axis] = (at[axis] as i64 + delta).max(0) as usize;
        self.set_cursor(at, cx);
    }

    /// The plane annotations drawn now belong to: the cursor's for a volume, `None` for a 2D image.
    pub fn drawing_plane(&self) -> Option<usize> {
        self.active_pyramid().filter(|p| p.is_volume()).and(self.cursor()).map(|c| c[0])
    }
}

/// `project.json` beside the data (what the project is: its images) and `.lucem/` with its
/// `.gitignore`. Not in a browser.
#[cfg(not(target_family = "wasm"))]
fn record_project(folder: &std::path::Path, images: &[crate::domain::project::ImageRef]) {
    use kitchen_shell::project::{DataFile, ProjectFile};
    let layout = crate::data::project_layout(folder);
    if let Err(e) = layout.ensure() {
        tracing::warn!("{}: {e}", layout.app_dir().display());
        return;
    }
    for img in images {
        let path = ProjectDoc::resolve(&img.path, Some(folder));
        let bytes = std::fs::metadata(&path).map(|m| if m.is_dir() { 0 } else { m.len() }).unwrap_or(0);
        let data = DataFile { path, bytes, quick_sha256: None };
        if let Err(e) = ProjectFile::record_data(&layout, data, concat!("lucem ", env!("CARGO_PKG_VERSION"))) {
            tracing::warn!("{}: {e}", layout.project_file().display());
            return;
        }
    }
}

#[cfg(target_family = "wasm")]
fn record_project(_: &std::path::Path, _: &[crate::domain::project::ImageRef]) {}
