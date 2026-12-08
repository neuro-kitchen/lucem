//! Script and model nodes: adding, reloading, watching the scripts folder.

#[allow(unused_imports)]
use super::*;

impl Store {
    // ------------------------------------------------------------------------
    // Script nodes
    // ------------------------------------------------------------------------

    /// New scripts against the graph: one still the template whose node is gone is removed; one
    /// whose node came back (undo) is written again.
    pub(crate) fn sync_new_scripts(&mut self) {
        if self.new_scripts.is_empty() {
            return;
        }
        let used: std::collections::HashSet<String> = self
            .doc
            .graph
            .nodes
            .iter()
            .filter_map(|n| match &n.kind {
                NodeKind::Script { path, .. } => Some(path.clone()),
                _ => None,
            })
            .collect();
        self.new_scripts.retain(|(path, template)| {
            let in_graph = used.contains(path.to_string_lossy().as_ref());
            match std::fs::read_to_string(path) {
                Ok(text) if !in_graph && text == *template => {
                    let _ = std::fs::remove_file(path);
                    true
                }
                // Written in: the person's now
                Ok(text) => text == *template,
                Err(_) if in_graph => std::fs::write(path, template).is_ok(),
                Err(_) => true,
            }
        });
    }

    /// A new script node (Python or Rust) from the template, in the project's `scripts/` folder
    /// (or the user's), selected in the Pipeline so its code opens in the Inspector's editor.
    pub fn add_script_node(&mut self, lang: crate::data::script::Language, cx: &mut Context<Self>) {
        #[cfg(target_family = "wasm")]
        {
            if crate::data::remote::runs_alone() {
                let _ = lang;
                self.set_status("Standalone viewer has no server: connect to lucem runtime --web or use the desktop app for scripts", cx);
                return;
            }
            let ext = lang.extension();
            self.set_status(format!("Creating {} script on server…", lang.title()), cx);
            cx.spawn(async move |this, cx| match crate::data::server_api::new_server_script(ext).await {
                Ok((path, content)) => {
                    let _ = this.update(cx, |s, cx| s.add_script_from_text(path, &content, cx));
                }
                Err(e) => {
                    let _ = this.update(cx, |s, cx| s.set_status(format!("Could not create server script: {e}"), cx));
                }
            })
            .detach();
            return;
        }
        #[cfg(not(target_family = "wasm"))]
        {
            use crate::data::script;
            let dir = script::scripts_dir(self.folder().as_deref());
            let path = match script::new_script(&dir, lang) {
                Ok(p) => p,
                Err(e) => return self.set_status(format!("Could not write the script: {e}"), cx),
            };
            self.new_scripts.push((path.clone(), script::template(lang)));
            self.add_script_file(path, cx);
        }
    }

    #[cfg(target_family = "wasm")]
    pub(super) fn add_script_from_text(&mut self, path: String, content: &str, cx: &mut Context<Self>) {
        let h = match crate::data::script::read_header(content) {
            Ok(h) => h,
            Err(e) => return self.set_status(format!("{path}: {e}"), cx),
        };
        let kind = NodeKind::Script {
            path: path.clone(),
            inputs: h.inputs,
            output: h.output,
            params: h.params,
            enabled: true,
        };
        let y = self.doc.graph.next_row();
        let before: std::collections::HashSet<String> = self.doc.graph.nodes.iter().map(|n| n.id.clone()).collect();
        if self.execute(Command::AddNode { kind, x: 300.0, y, id: None, after: None }, cx).is_ok()
            && let Some(id) = self.doc.graph.nodes.iter().find(|n| !before.contains(&n.id)).map(|n| n.id.clone())
        {
            self.set_workspace(Workspace::Pipeline, cx);
            cx.emit(AppEvent::RevealNode(id));
            self.set_status(format!("Opened {path} in the Pipeline script editor"), cx);
        }
    }

    /// A script node running an existing `.py` or `.rs` file.
    pub fn add_script_file(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        #[cfg(target_family = "wasm")]
        {
            if crate::data::remote::runs_alone() {
                let _ = path;
                self.set_status("Standalone viewer has no server: connect to lucem runtime --web or use the desktop app for scripts", cx);
                return;
            }
            let path_str = path.to_string_lossy().into_owned();
            cx.spawn(async move |this, cx| match crate::data::server_api::read_server_script(&path_str).await {
                Ok(content) => {
                    let _ = this.update(cx, |s, cx| s.add_script_from_text(path_str, &content, cx));
                }
                Err(e) => {
                    let _ = this.update(cx, |s, cx| s.set_status(format!("Could not read server script: {e}"), cx));
                }
            })
            .detach();
            return;
        }
        #[cfg(not(target_family = "wasm"))]
        {
            use crate::data::script;
            if script::Language::of(&path).is_none() {
                return self.set_status(
                    format!("{}: a script is a .py or .rs file", crate::domain::paths::short_path(&path)),
                    cx,
                );
            }
            let header =
                std::fs::read_to_string(&path).map_err(|e| e.to_string()).and_then(|t| script::read_header(&t));
            let h = match header {
                Ok(h) => h,
                Err(e) => return self.set_status(format!("{}: {e}", crate::domain::paths::short_path(&path)), cx),
            };
            let kind = NodeKind::Script {
                path: path.to_string_lossy().into_owned(),
                inputs: h.inputs,
                output: h.output,
                params: h.params,
                enabled: true,
            };
            let y = self.doc.graph.next_row();
            let before: std::collections::HashSet<String> = self.doc.graph.nodes.iter().map(|n| n.id.clone()).collect();
            if self.execute(Command::AddNode { kind, x: 0.0, y, id: None, after: self.sel.node.clone() }, cx).is_ok() {
                self.set_status(
                    format!(
                        "Script {} added: edit it in the Inspector, Save and run",
                        crate::domain::paths::short_path(&path)
                    ),
                    cx,
                );
                if let Some(id) = self.doc.graph.nodes.iter().find(|n| !before.contains(&n.id)).map(|n| n.id.clone()) {
                    self.set_workspace(Workspace::Pipeline, cx);
                    cx.emit(AppEvent::RevealNode(id));
                }
            }
        }
    }

    /// A Model node running `model` (a plugin's); Segment Anything is prompted by the drawing
    /// class' boxes and points until another class is chosen.
    pub fn add_model_node(&mut self, model: String, interactive: bool, cx: &mut Context<Self>) {
        let Some(image) = self.doc.active_image.clone() else {
            return self.set_status("Open an image first: the model runs on it", cx);
        };
        let prompts = interactive.then(|| self.tool.class.clone());
        // One selected region annotation: the model runs inside it
        let picked: Vec<&crate::domain::annotation::Annotation> = self
            .doc
            .annotations_of(&image)
            .filter(|a| self.sel.shapes.contains(&a.id) && a.shape.is_region())
            .collect();
        let roi = (picked.len() == 1).then(|| crate::domain::graph::Roi::Annotation { id: picked[0].id.clone() });
        let kind = NodeKind::Model { image, channels: Vec::new(), model: model.clone(), roi, prompts, enabled: true };
        let y = self.doc.graph.next_row();
        if self.execute(Command::AddNode { kind, x: 0.0, y, id: None, after: None }, cx).is_ok() {
            self.set_status(format!("Model {model} added on the shown image; connect it to a view (or a measure)"), cx);
        }
    }

    /// Reads a script node's header again (its ports and numbers; values of numbers kept).
    pub fn reload_script(&mut self, id: &str, cx: &mut Context<Self>) {
        let Some(NodeKind::Script { path, params, enabled, .. }) = self.doc.graph.node(id).map(|n| n.kind.clone())
        else {
            return;
        };
        match std::fs::read_to_string(&path)
            .map_err(|e| e.to_string())
            .and_then(|t| crate::data::script::read_header(&t))
        {
            Ok(h) => {
                let params = h
                    .params
                    .into_iter()
                    .map(|p| params.iter().find(|q| q.name == p.name).cloned().unwrap_or(p))
                    .collect();
                let kind = NodeKind::Script { path, inputs: h.inputs, output: h.output, params, enabled };
                if self.doc.graph.node(id).map(|n| &n.kind) != Some(&kind) {
                    let _ = self.execute(Command::SetScript { id: id.to_string(), kind }, cx);
                } else {
                    self.recompute(cx);
                }
            }
            Err(e) => self.set_status(format!("{path}: {e}"), cx),
        }
    }

    /// Watches the files of script nodes (once a second): a saved file is read again and runs.
    pub(crate) fn watch_scripts(&mut self, cx: &mut Context<Self>) {
        let any = self.doc.graph.nodes.iter().any(|n| matches!(n.kind, NodeKind::Script { .. }));
        if self.script_watch || !any {
            return;
        }
        self.script_watch = true;
        cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor().timer(std::time::Duration::from_secs(1)).await;
                let alive = this.update(cx, |s, cx| {
                    let scripts: Vec<(String, String)> = s
                        .doc
                        .graph
                        .nodes
                        .iter()
                        .filter_map(|n| {
                            if let NodeKind::Script { path, .. } = &n.kind {
                                Some((n.id.clone(), path.clone()))
                            } else {
                                None
                            }
                        })
                        .collect();
                    if scripts.is_empty() {
                        s.script_watch = false;
                        return false;
                    }
                    for (id, path) in scripts {
                        let Ok(t) = std::fs::metadata(&path).and_then(|m| m.modified()) else { continue };
                        if s.script_seen.insert(id.clone(), t).is_some_and(|old| old != t) {
                            s.reload_script(&id, cx);
                        }
                    }
                    true
                });
                if !matches!(alive, Ok(true)) {
                    break;
                }
            }
        })
        .detach();
    }

    /// Folds a row of the Layers tree shut, or opens it.
    pub fn toggle_layer_open(&mut self, key: &str, cx: &mut Context<Self>) {
        if !self.layers_collapsed.remove(key) {
            self.layers_collapsed.insert(key.to_string());
        }
        cx.notify();
    }
}
