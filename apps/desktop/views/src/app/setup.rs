//! Building the app: the store's events, the frame's workspaces, commands, menus, Settings and plugins.

#[allow(unused_imports)]
use super::*;

impl LucemApp {
    pub fn new(store: Entity<Store>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        {
            let prefs = &store.read(cx).prefs;
            theme::configure(prefs, window);
            crate::data::script::set_warm_workers_enabled(prefs.warm_python_worker);
        }
        theme::apply(window, cx);
        // kitchen's Pipeline workspace, on the project's graph (lucem's host: its ops, sources, runs)
        let pipeline = {
            let host: Rc<dyn kitchen_pipeline::PipelineHost> = Rc::new(LucemPipeline::new(store.clone()));
            let first = LucemPipeline::pipeline_of(&store, cx);
            cx.new(|cx| PipelineWorkspace::new(host, first, window, cx))
        };
        let pipeline_follows = {
            let doc = pipeline.read(cx).doc().clone();
            follow_store(&store, &doc, cx)
        };
        // Explore can dock the same Pipeline under its views
        let explore = cx.new(|cx| ExploreView::new(store.clone(), pipeline.clone(), window, cx));
        let analyze = cx.new(|cx| AnalyzeView::new(store.clone(), window, cx));
        // kitchen's Code workspace, on a computer and in a page (as dsp-kitchen's): the project's
        // scripts (else the user's) on a computer; in a page, scripts kept in the browser and run
        // on the page's runtime. A script marked `@lucem.op` is a pipeline step.
        let code = {
            kitchen_editor::keys::bind_keys(cx);
            #[cfg(not(target_family = "wasm"))]
            let (dir, script_store): (std::path::PathBuf, Rc<dyn kitchen_editor::ScriptStore>) = (
                crate::data::script::scripts_dir(store.read(cx).folder().as_deref()),
                Rc::new(kitchen_editor::FileStore),
            );
            #[cfg(target_family = "wasm")]
            let (dir, script_store): (std::path::PathBuf, Rc<dyn kitchen_editor::ScriptStore>) = (
                std::path::PathBuf::from(crate::platform::SCRIPTS_DIR),
                Rc::new(
                    kitchen_editor::MemoryStore::new(crate::platform::kept_scripts())
                        .on_save(|p, t| crate::platform::keep_script(p, t)),
                ),
            );
            let types: Vec<String> = lucem_operations::PortType::ALL.iter().map(|p| p.name().to_string()).collect();
            let names: Vec<&str> = lucem_operations::PortType::ALL.iter().map(|p| p.name()).collect();
            let options =
                kitchen_scripts::Options::new("lucem", &names, lucem_operations::PortType::Image.name()).alias("lumen");
            let st = store.clone();
            cx.new(|cx| {
                #[allow(unused_mut)]
                let mut ws = kitchen_editor::CodeWorkspace::with_store(
                    dir,
                    script_store,
                    Some(options),
                    types,
                    move |cx| {
                        let s = st.read(cx);
                        let image = s.doc.active_image.as_ref().and_then(|id| s.doc.image(id));
                        serde_json::json!({
                            "project": s.folder().map(|f| f.display().to_string()),
                            "image": image.map(|i| i.path.clone()),
                            "channels": image.map(|i| i.channels.iter().map(|c| c.label.clone()).collect::<Vec<_>>()),
                            "node": s.sel.node,
                        })
                    },
                    window,
                    cx,
                );
                // A page: a script runs on the runtime that served it (`scripts.run`, a page paired
                // with control); a page on its own runs none
                #[cfg(target_family = "wasm")]
                ws.set_async_runner(Rc::new(|script, text, input| {
                    let name = script.path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                    Box::pin(async move {
                        if crate::data::remote::runs_alone() {
                            return Err("Scripts run in the desktop app or on a server: open this page from \
                                        `lucem runtime --web` to run them; here they are written and kept"
                                .to_string());
                        }
                        let v = crate::data::server_api::run_server_script(&name, &text, &input).await?;
                        let text = |k: &str| v[k].as_str().unwrap_or_default().to_string();
                        Ok(kitchen_editor::RunOutput {
                            ok: v["ok"].as_bool().unwrap_or(false),
                            stdout: text("stdout"),
                            stderr: text("stderr"),
                            result: v.get("result").filter(|r| !r.is_null()).cloned(),
                            errors: v["errors"]
                                .as_array()
                                .map(|a| {
                                    a.iter()
                                        .filter_map(|e| {
                                            Some((e["line"].as_u64()? as usize, e["message"].as_str()?.to_string()))
                                        })
                                        .collect()
                                })
                                .unwrap_or_default(),
                        })
                    })
                }));
                ws
            })
        };
        let figure = cx.new(|cx| FigureView::new(store.clone(), window, cx));
        // Model plugins are looked for once, in the background
        store.update(cx, |s, cx| s.scan_plugins(cx));

        // In a page, what the server has (its plugin ops, its models) is asked once it is signed
        // in: lucem-app-web calls Store::server_connected
        // The commands, then the frame that draws them
        let registry = Registry::default();
        let shell_cell: Rc<std::cell::OnceCell<gpui_kit::WeakEntity<Shell>>> = Rc::default();
        let (help, about) = {
            let cell = shell_cell.clone();
            let close: CloseFn = {
                let cell = cell.clone();
                Rc::new(move |window, cx| {
                    if let Some(s) = cell.get().and_then(|w| w.upgrade()) {
                        s.update(cx, |s, cx| s.set_overlay(None, window, cx));
                    }
                })
            };
            let help_sheet = cx.new(|cx| HelpSheet::new(close.clone(), window, cx));
            let about_sheet = cx.new(|_| AboutSheet::new(store.clone(), close));
            let cell_h = cell.clone();
            let toggle_help: CloseFn = Rc::new(move |window, cx| {
                if let Some(s) = cell_h.get().and_then(|w| w.upgrade()) {
                    s.update(cx, |s, cx| {
                        let view = (!s.has_overlay()).then(|| help_sheet.clone().into());
                        s.set_overlay(view, window, cx)
                    });
                }
            });
            let toggle_about: CloseFn = Rc::new(move |window, cx| {
                if let Some(s) = cell.get().and_then(|w| w.upgrade()) {
                    s.update(cx, |s, cx| {
                        let view = (!s.has_overlay()).then(|| about_sheet.clone().into());
                        s.set_overlay(view, window, cx)
                    });
                }
            });
            (toggle_help, toggle_about)
        };
        let ctx = Ctx {
            store: store.clone(),
            shell: shell_cell.clone(),
            pipeline: pipeline.downgrade(),
            analyze: analyze.downgrade(),
            toggle_help: help,
            toggle_about: about,
        };
        commands::register(&registry, &ctx);
        PipelineWorkspace::register(pipeline.downgrade(), &registry);
        code.update(cx, |c, _| c.register(&registry, code.downgrade()));
        registry.extend(AnalyzeView::commands(analyze.downgrade()));
        AnalyzeView::provide(&registry, analyze.downgrade());

        let explore_body = cx.new(|cx| ExploreBody {
            store: store.clone(),
            explore: explore.clone(),
            _subs: vec![cx.subscribe(&store, |_, _, _: &AppEvent, cx| cx.notify())],
        });
        let workspace = |w: Workspace, view: gpui_kit::AnyView, menus| {
            WorkspaceSpec::new(commands::workspace_id(w), w.title(), w.icon(), view).hint(w.hint()).menus(menus)
        };
        #[allow(unused_mut)]
        let mut workspaces = vec![workspace(Workspace::Explore, explore_body.into(), commands::explore_menus())];
        // Pipeline and Code are the frame's shared workspaces: icons at the right of the title bar,
        // the same keys in every app (Ctrl/⌘+Alt+P, Ctrl/⌘+Alt+C)
        // kitchen's menus, then lucem's: each domain plugin's tab (Histology), scripts as nodes
        let pipeline_menus = {
            let mut m = PipelineWorkspace::menu_specs();
            for tab in crate::screens::pipeline::catalog::plugin_tabs() {
                m.push(kitchen_shell::MenuSpec::new(tab.title, vec![kitchen_shell::MenuItem::provided(tab.provider)]));
            }
            m.push(kitchen_shell::MenuSpec::new(
                "Script",
                vec![
                    kitchen_shell::MenuItem::command("script.new_python"),
                    kitchen_shell::MenuItem::command("script.new_rust"),
                ],
            ));
            m
        };
        workspaces.push(WorkspaceSpec::pipeline(pipeline.clone()).menus(pipeline_menus));
        workspaces.push(workspace(Workspace::Analyze, analyze.clone().into(), AnalyzeView::menu_specs()));
        // The Console under the editor: Analyze's table by name (`cells`, `regions`…), its columns
        // written in the project's `.lucem/variables/` when code uses them. Desktop only
        #[cfg(not(target_family = "wasm"))]
        {
            let fallback = crate::data::prefs::Prefs::dir().unwrap_or_else(std::env::temp_dir);
            let (st_dir, an, st_open, st_sent, fb) =
                (store.clone(), analyze.clone(), store.clone(), store.clone(), fallback.clone());
            let host = Rc::new(kitchen_editor::TablesHost {
                dir: Rc::new(move |cx| match st_dir.read(cx).folder() {
                    Some(f) => lucem_app_viewmodels::data::project_layout(&f).variables_dir(),
                    None => fb.join("variables"),
                }),
                tables: Rc::new(move |cx| an.read(cx).console_table().into_iter().collect()),
                open: Rc::new(move |name, cx| {
                    let name = name.to_string();
                    st_open.update(cx, |s, cx| s.set_status(format!("{name}: the table in Analyze"), cx));
                }),
                sent: Rc::new(move |tables, cx| {
                    let names: Vec<String> = tables.iter().map(|t| t.name.clone()).collect();
                    st_sent.update(cx, |s, cx| {
                        s.set_status(
                            format!("Code handed over {} (kept in the Console's folder)", names.join(", ")),
                            cx,
                        )
                    });
                }),
            });
            // Analyze's session: one Console for the project, each view its own history
            let session = analyze.read(cx).console_session(cx);
            let console = cx.new(|cx| kitchen_editor::ConsoleView::on_session(host, session, window, cx));
            code.update(cx, |c, _| c.set_console(console));
        }
        // Its View menu items, status bar items and keys come with it
        workspaces.push(kitchen_editor::CodeWorkspace::in_frame(
            WorkspaceSpec::code(code.clone()),
            &code,
            &registry,
            cx,
        ));
        workspaces.push(workspace(Workspace::Figure, figure.clone().into(), FigureView::menu_specs()));
        let settings_view = cx.new(|_| SettingsView::new(store.clone()));
        let sections = Section::ALL
            .into_iter()
            .map(|sec| {
                let view = settings_view.clone();
                let s = SettingsSection::new(sec.title(), sec.icon(), move |_, cx| {
                    view.update(cx, |v, cx| v.body(sec, cx))
                });
                match sec.group() {
                    Some(g) => s.group(g),
                    None => s,
                }
            })
            .collect::<Vec<_>>();
        let readings = cx.new(|cx| StatusReadings::new(store.clone(), explore.clone(), cx));
        let mut spec = ShellSpec::new("Lucem", registry.clone(), workspaces);
        spec.app_menu = commands::app_menu();
        spec.help_menu = vec![
            kitchen_shell::MenuItem::command("help.about"),
            kitchen_shell::MenuItem::Separator,
            kitchen_shell::MenuItem::command("help.keys"),
        ];
        spec.help_links = vec![
            kitchen_shell::HelpLink::docs("Lucem", "https://neuro-kitchen.github.io/lucem/"),
            kitchen_shell::HelpLink::issues("https://github.com/neuro-kitchen/lucem/issues"),
        ];
        spec.settings = sections;
        // lucem's own models (never another app's), in the Programs window
        spec.programs = Section::PROGRAMS
            .into_iter()
            .map(|sec| {
                let view = settings_view.clone();
                kitchen_shell::ProgramsPage::new(sec.title(), sec.icon(), move |_, cx| {
                    view.update(cx, |v, cx| v.body(sec, cx))
                })
                .folder(|_| lucem_ml::plugin_dirs().into_iter().next())
            })
            .collect();
        // ty, ruff, rust-analyzer: found, their health, Install (kitchen's page)
        #[cfg(not(target_family = "wasm"))]
        if let Some(dir) = crate::data::prefs::Prefs::dir() {
            spec.programs.push(kitchen_editor::language_servers_page::page(dir.join("python-tools.json")));
        }
        spec.layout_toggles = vec![];
        spec.remote = Some(RemoteSpec {
            label: crate::platform::host_label().into(),
            icon: IconName::Server,
            menu: vec![
                kitchen_shell::MenuItem::command("remote.this"),
                kitchen_shell::MenuItem::Separator,
                kitchen_shell::MenuItem::command("remote.connect"),
                kitchen_shell::MenuItem::provided("remote.images"),
            ],
        });
        spec.status_items = Some(Rc::new(move |_, _| readings.clone().into_any_element()));
        let shell = cx.new(|cx| Shell::new(spec, window, cx));
        let _ = shell_cell.set(shell.downgrade());

        // Keys: every command's, as `keybindings.toml` says in `[commands]` (the canvas binds its
        // own, `[canvas]`); the file is written with every default when it is missing
        for bad in kitchen_shell::keys::bind_commands(&registry, cx) {
            eprintln!("key binding: {bad}");
        }
        if let Some(path) = crate::data::prefs::Prefs::keybindings_path()
            && let Err(e) = kitchen_shell::keys::write_default_keybindings(&path, "lucem-app")
        {
            tracing::warn!("could not write {}: {e}", path.display());
        }
        // A page on its own: what is dropped on the window opens (no dialog, no browser prompt)
        #[cfg(target_family = "wasm")]
        {
            let (drops, store) = (crate::data::remote::drops(), store.clone());
            cx.spawn(async move |_, cx| {
                while let Ok(files) = drops.recv().await {
                    if crate::data::remote::runs_alone() {
                        let taken = crate::data::remote::take_files(files).await;
                        let _ = store.update(cx, |s, cx| s.open_picked(taken, cx));
                    } else {
                        let _ = store.update(cx, |s, cx| {
                            s.set_status("This page opens its server's images: File › Open file…", cx)
                        });
                    }
                }
            })
            .detach();
        }
        // settings.toml edited outside the app: applied while it runs (the look now)
        #[cfg(not(target_family = "wasm"))]
        if let Some(path) = crate::data::prefs::Prefs::path().map(|p| crate::data::prefs::Prefs::settings_path(&p)) {
            let mut seen = std::fs::read_to_string(&path).unwrap_or_default();
            cx.spawn_in(window, async move |this, cx| {
                loop {
                    cx.background_executor().timer(std::time::Duration::from_secs(2)).await;
                    let text = std::fs::read_to_string(&path).unwrap_or_default();
                    if text.is_empty() || text == seen {
                        continue;
                    }
                    let applied = this.update_in(cx, |this, window, cx| {
                        match crate::data::settings::Settings::parse(&text) {
                            Ok((settings, notices)) => {
                                let prefs = this.store.update(cx, |s, cx| {
                                    s.update_prefs(|p| settings.apply_to(p), cx);
                                    s.set_status(
                                        notices
                                            .into_iter()
                                            .next()
                                            .unwrap_or_else(|| "Settings applied from settings.toml".into()),
                                        cx,
                                    );
                                    s.prefs.clone()
                                });
                                theme::configure(&prefs, window);
                                theme::apply(window, cx);
                            }
                            Err(e) => {
                                this.store.update(cx, |s, cx| s.set_status(format!("Settings not applied: {e}"), cx))
                            }
                        }
                        // What the app wrote back (the same values): not an edit
                        std::fs::read_to_string(&path).unwrap_or_default()
                    });
                    match applied {
                        Ok(written) => seen = written,
                        Err(_) => break,
                    }
                }
            })
            .detach();
        }
        let mut notices = crate::data::settings::take_notices();
        notices.extend(kitchen_shell::keys::take_notices());
        for notice in &notices {
            eprintln!("{notice}");
        }
        if let Some(first) = notices.into_iter().next() {
            store.update(cx, |s, cx| s.set_status(first, cx));
        }

        // The frame and the store follow each other: workspace, status line, project, look
        #[allow(unused_mut)]
        let mut subs = vec![
            pipeline_follows,
            cx.subscribe(&shell, |this, _, e: &ShellEvent, cx| match e {
                ShellEvent::WorkspaceChanged(id) => {
                    if let Some(w) = Workspace::ALL.into_iter().find(|w| commands::workspace_id(*w) == *id) {
                        this.store.update(cx, |s, cx| s.set_workspace(w, cx));
                    }
                }
                ShellEvent::LookChanged(look) => {
                    let look = *look;
                    this.store.update(cx, |s, cx| {
                        s.update_prefs(
                            |p| {
                                p.theme = Some(look.dark);
                                p.accent = look.accent;
                                p.font_size = look.font_size;
                            },
                            cx,
                        )
                    });
                }
            }),
            // A page's "Open image…": the server's images, over the frame; or Visual Op Gallery
            cx.subscribe_in(&store, window, |this, _, e: &AppEvent, window, cx| match e {
                AppEvent::ServerImages => {
                    let shell = this.shell.downgrade();
                    let close: crate::screens::server_picker::images::Close = Rc::new(move |window, cx| {
                        if let Some(s) = shell.upgrade() {
                            s.update(cx, |s, cx| s.set_overlay(None, window, cx));
                        }
                    });
                    let list = cx.new(|cx| {
                        crate::screens::server_picker::images::ServerImages::new(this.store.clone(), close, cx)
                    });
                    this.shell.update(cx, |s, cx| s.set_overlay(Some(list.into()), window, cx));
                }
                AppEvent::OpenOpGallery => {
                    this.store.update(cx, |s, cx| {
                        let open = !s.visual_strip_open;
                        s.set_visual_strip(open, cx);
                        if open && s.workspace != Workspace::Explore {
                            s.set_workspace(Workspace::Explore, cx);
                        }
                    });
                }
                _ => {}
            }),
            cx.subscribe(&store, |this, _, e: &AppEvent, cx| {
                this.sync_shell(e, cx);
                if matches!(e, AppEvent::Status)
                    && let Some(toast) = this.store.read(cx).active_toast.clone()
                    && toast.id != this.last_toast_id
                {
                    let id = toast.id;
                    let delay = if toast.is_error { 8 } else { 5 };
                    this.last_toast_id = id;
                    let store = this.store.clone();
                    this.toast_timer = Some(cx.spawn(async move |_, cx| {
                        cx.background_executor().timer(std::time::Duration::from_secs(delay)).await;
                        store.update(cx, |s, cx| s.dismiss_toast(Some(id), cx));
                    }));
                }
                cx.notify();
            }),
            // A theme that follows the system follows it while running
            cx.observe_window_appearance(window, |this, window, cx| {
                let prefs = this.store.read(cx).prefs.clone();
                if prefs.theme.is_none() {
                    theme::configure(&prefs, window);
                    theme::apply(window, cx);
                }
            }),
        ];
        // The Code workspace's scripts: commands again when they change, a node when added to the
        // pipeline; a script asked for elsewhere (a Script node) opens in it
        {
            let registry = registry.clone();
            subs.push(cx.subscribe(&code, move |this, code, e: &kitchen_editor::CodeEvent, cx| match e {
                kitchen_editor::CodeEvent::ScriptsChanged => {
                    code.update(cx, |c, _| c.register(&registry, code.downgrade()))
                }
                kitchen_editor::CodeEvent::AddToPipeline(spec) => {
                    let port = |ty: &str| {
                        lucem_operations::PortType::ALL
                            .iter()
                            .copied()
                            .find(|p| p.name() == ty)
                            .unwrap_or(lucem_operations::PortType::Image)
                    };
                    let kind = crate::domain::graph::NodeKind::Script {
                        path: spec.script.display().to_string(),
                        inputs: spec
                            .inputs
                            .iter()
                            .map(|p| crate::domain::graph::ScriptPort { name: p.name.clone(), port: port(&p.ty) })
                            .collect(),
                        output: spec.outputs.first().map_or(lucem_operations::PortType::Image, |p| port(&p.ty)),
                        params: Vec::new(),
                        enabled: true,
                    };
                    this.store.update(cx, |s, cx| {
                        let after = s.sel.node.clone();
                        if let Err(e) = s.execute(
                            crate::domain::command::Command::AddNode { kind, x: 0., y: 0., id: None, after },
                            cx,
                        ) {
                            s.set_status(format!("The script was not added: {e}"), cx);
                        } else {
                            s.set_workspace(Workspace::Pipeline, cx);
                        }
                    });
                }
                kitchen_editor::CodeEvent::Finished { .. } => {}
            }));
            let code = code.downgrade();
            subs.push(cx.subscribe_in(&store, window, move |this, _, e: &AppEvent, window, cx| {
                let AppEvent::OpenScriptInCode(path) = e else { return };
                let path = std::path::PathBuf::from(path);
                let _ = code.update(cx, |c, cx| {
                    c.rescan(cx);
                    if let Some(i) = c.scripts().iter().position(|s| s.path == path) {
                        c.select(i, window, cx);
                    }
                });
                this.store.update(cx, |s, cx| s.set_workspace(Workspace::Code, cx));
            }));
        }
        let op_hover_preview = cx.new(|cx| crate::ui::op_gallery::OpHoverPreview::new(store.clone(), cx));
        let this = Self {
            store,
            shell,
            registry,
            explore,
            pipeline,
            analyze,
            code,
            figure,
            op_hover_preview,
            last_toast_id: 0,
            toast_timer: None,
            _subs: subs,
        };
        this.sync_shell(&AppEvent::Workspace, cx);
        this.sync_shell(&AppEvent::Status, cx);
        this
    }
}
