//! lucem's commands, declared once (kitchen-shell's [`Registry`]): each has an id, a title, an
//! icon, a line saying what it does, a group, a key, when it can run (and why not) and what it
//! does. The menus, the keys, the search (Ctrl+K) and an agent's tools all come from this list,
//! so none drifts from the others.
//!
//! Ids are dotted by area: `file.*`, `edit.*`, `view.*`, `image.*`, `tool.*`, `shapes.*`,
//! `process.*`, `hist.*`, `script.*`, `settings.*`, `remote.*`. Entries that follow what the
//! project holds (its images, channels, recent files, the models that fit) are menu providers
//! running a command with arguments (`file.open {path}`, `image.select {id}`…).
//! The Pipeline's and Analyze's own commands live with their views
//! (`kitchen_pipeline::PipelineWorkspace::register`, [`crate::screens::analyze::AnalyzeView::commands`]).

use std::rc::Rc;

use gpui_kit::assets::IconName;
use gpui_kit::{App, Entity, PathPromptOptions, SharedString, WeakEntity, Window};
use kitchen_shell::{CommandSpec, MenuItem, MenuSpec, Registry, Shell};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::data::store::{AppEvent, Arrangement, MaskOperation, Store, ViewKind, ViewRequest};
use crate::domain::boolean::ShapeOp;
use crate::domain::command::Command;
use crate::domain::tool::{Tool, ToolState};
use crate::navigation::route::Workspace;
use crate::screens::pipeline::catalog::{Template, operations};

/// What the commands act on.
#[derive(Clone)]
pub struct Ctx {
    pub store: Entity<Store>,
    /// The frame (set once it exists: commands only run after).
    pub shell: Rc<std::cell::OnceCell<WeakEntity<Shell>>>,
    pub pipeline: WeakEntity<kitchen_pipeline::PipelineWorkspace>,
    #[cfg(not(target_family = "wasm"))]
    pub analyze: WeakEntity<crate::screens::analyze::AnalyzeView>,
    /// Shows or hides the Keyboard & mouse sheet.
    pub toggle_help: Rc<dyn Fn(&mut Window, &mut App)>,
    /// Shows or hides the About Lucem modal.
    pub toggle_about: Rc<dyn Fn(&mut Window, &mut App)>,
}

impl Ctx {
    /// Runs `f` on the frame.
    pub fn shell(&self, cx: &mut App, f: impl FnOnce(&mut Shell, &mut gpui_kit::Context<Shell>)) {
        if let Some(s) = self.shell.get().and_then(|w| w.upgrade()) {
            s.update(cx, f);
        }
    }
}

/// The command id of an operation of the catalog (`process.op.gaussian_blur`).
pub fn op_id(label: &str) -> String {
    let slug: String = label.to_lowercase().chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
    format!("process.op.{}", slug.split('_').filter(|s| !s.is_empty()).collect::<Vec<_>>().join("_"))
}

/// The command id of a tool (`tool.rectangle`).
pub fn tool_id(t: Tool) -> String {
    format!("tool.{}", t.name().to_lowercase().replace(|c: char| !c.is_ascii_alphanumeric(), "_"))
}

fn needs_image(store: &Entity<Store>) -> impl Fn(&App) -> Result<(), String> + 'static {
    let store = store.clone();
    move |cx| if store.read(cx).doc.active().is_some() { Ok(()) } else { Err("Open an image first".into()) }
}

// ----------------------------------------------------------------------------
// File dialogs
// ----------------------------------------------------------------------------

fn prompt(store: Entity<Store>, directories: bool, files: bool, prompt: &'static str, save_folder: bool, cx: &mut App) {
    // A browser page has no file dialog: it opens what its server offers, or (the docs viewer,
    // running alone) the files the user picks, read by its engine
    if !crate::platform::LOCAL_FILES {
        let _ = (files, prompt);
        if save_folder {
            store.update(cx, |s, cx| {
                s.set_status(
                    "Saving a project is done by the desktop app for now (the page keeps the session itself)",
                    cx,
                )
            });
            return;
        }
        #[cfg(target_family = "wasm")]
        if crate::data::remote::runs_alone() {
            // Open file…: the file chooser (no question from the browser); Open project…: the
            // folder chooser (a project's place, or an OME-Zarr: the browser asks once)
            let project = prompt.starts_with("Open project");
            cx.spawn(async move |cx| {
                let picked = crate::data::remote::pick_files(project).await;
                let _ = store.update(cx, |s, cx| s.open_picked(picked, cx));
            })
            .detach();
            return;
        }
        store.update(cx, |_, cx| cx.emit(AppEvent::ServerImages));
        return;
    }
    let rx =
        cx.prompt_for_paths(PathPromptOptions { files, directories, multiple: false, prompt: Some(prompt.into()) });
    cx.spawn(async move |cx| match rx.await {
        Ok(Ok(Some(paths))) => {
            if let Some(path) = paths.into_iter().next() {
                store.update(cx, |s, cx| if save_folder { s.save_in(path, cx) } else { s.open(path, cx) });
            }
        }
        Ok(Err(e)) => store.update(cx, |s, cx| s.set_status(format!("File dialog failed: {e}"), cx)),
        _ => {}
    })
    .detach();
}

/// Asks for an image or OME-Zarr container (a folder) and opens it.
pub fn open_image(store: &Entity<Store>, cx: &mut App) {
    prompt(store.clone(), true, true, "Open file (an image or OME-Zarr)", false, cx);
}

/// Asks for a project (its folder or `project.lucem.json`) and opens it.
pub fn open_project(store: &Entity<Store>, cx: &mut App) {
    prompt(store.clone(), true, true, "Open project (or an OME-Zarr)", false, cx);
}

fn save_project(store: &Entity<Store>, cx: &mut App) {
    prompt(store.clone(), true, false, "Save the project in this folder", true, cx);
}

/// Applies `op` to what Explore shows: before its first result, or as a new chain from the first
/// visible channel.
fn apply_op(store: &Entity<Store>, op: lucem_operations::Op, cx: &mut App) {
    store.update(cx, |s, cx| {
        let Some(img) = s.doc.active().cloned() else {
            s.set_status("Open an image first", cx);
            return;
        };
        let view = s.doc.graph.views().find(|v| s.doc.graph.images_of(&v.id).contains(&img.id)).map(|v| v.id.clone());
        let channel = img.channels.iter().position(|c| c.visible).unwrap_or(0);
        let title = op.title();
        if s.execute(Command::ApplyOp { op, view, image: img.id.clone(), channel }, cx).is_ok() {
            s.set_status(format!("{title} added to the pipeline"), cx);
        }
    });
}

// ----------------------------------------------------------------------------
// Arguments
// ----------------------------------------------------------------------------

/// A file to open.
#[derive(Deserialize, JsonSchema)]
struct PathArgs {
    /// An image, an OME-Zarr container or a project (its folder or `project.lucem.json`).
    path: String,
}

/// An image of the project.
#[derive(Deserialize, JsonSchema)]
struct ImageArgs {
    /// Its id.
    id: String,
}

/// A channel of the shown image.
#[derive(Deserialize, JsonSchema)]
struct ChannelArgs {
    /// Its index (0 is the first).
    index: usize,
}

/// A kind of view.
#[derive(Deserialize, JsonSchema)]
struct ViewArgs {
    /// "Plane", "Ortho", "3D" or "Channels" (as the View menu names them).
    kind: String,
}

/// An arrangement of the views.
#[derive(Deserialize, JsonSchema)]
struct ArrangeArgs {
    /// "Tabs", "Side by side", "Stacked" or "Grid" (as the View menu names them).
    how: String,
}

/// Where an operation goes.
#[derive(Deserialize, JsonSchema, Default)]
struct OpArgs {
    /// A node on the Pipeline's canvas instead of a step on the channel Explore shows.
    #[serde(default)]
    node: bool,
}

fn kind_named(name: &str) -> Result<ViewKind, String> {
    ViewKind::ALL
        .into_iter()
        .find(|k| k.title().eq_ignore_ascii_case(name))
        .ok_or_else(|| format!("no view kind {name:?}"))
}

// ----------------------------------------------------------------------------
// The commands
// ----------------------------------------------------------------------------

/// Registers lucem's commands and menu providers (the Pipeline's and Analyze's register their own).
pub fn register(registry: &Registry, c: &Ctx) {
    let s = &c.store;
    let st = |f: fn(&mut Store, &mut gpui_kit::Context<Store>)| {
        let store = s.clone();
        move |_: &mut Window, cx: &mut App| store.update(cx, f)
    };
    let tool = |f: fn(&mut ToolState)| {
        let store = s.clone();
        move |_: &mut Window, cx: &mut App| store.update(cx, |s, cx| s.update_tool(f, cx))
    };
    let tool_on = |f: fn(&ToolState) -> bool| {
        let store = s.clone();
        move |cx: &App| f(&store.read(cx).tool)
    };
    let view = |r: ViewRequest| {
        let store = s.clone();
        move |_: &mut Window, cx: &mut App| store.update(cx, |s, cx| s.request_view(r, cx))
    };
    let (s1, s2, s3, s4, s5) = (s.clone(), s.clone(), s.clone(), s.clone(), s.clone());
    let mut list = vec![
        // File
        CommandSpec::new("file.new", "New project", IconName::FilePlus, st(|s, cx| s.new_project(cx)))
            .group("File")
            .hint("Close the project and start an empty one")
            .key("secondary-n"),
        CommandSpec::new("file.open_image", "Open image file…", IconName::ImagePlus, move |_, cx| {
            open_image(&s1, cx)
        })
        .group("File")
        .hint("A single image file: TIFF, PNG, JPEG")
        .key("secondary-o"),
        CommandSpec::new("file.open_project", "Open OME-Zarr / folder…", IconName::FolderOpen, move |_, cx| {
            open_project(&s2, cx)
        })
        .group("File")
        .hint("An OME-Zarr directory or Lucem project folder")
        .key("secondary-shift-o"),
        CommandSpec::new("file.save_in", "Save project in folder…", IconName::Save, move |_, cx| {
            save_project(&s3, cx)
        })
        .group("File")
        .hint("Writes project.lucem.json, pipeline.json and layout.json in a folder")
        .key("secondary-shift-s"),
        CommandSpec::with_args::<PathArgs>("file.open", "Open a file", IconName::FolderOpen, move |a, _, cx| {
            s4.update(cx, |s, cx| s.open(a.path.into(), cx));
            Ok(Value::Null)
        })
        .group("File")
        .hint("Open an image, an OME-Zarr container or a project by its path"),
        CommandSpec::new("file.import_geojson", "Import GeoJSON…", IconName::FileInput, move |_, cx| {
            let rx = cx.prompt_for_paths(PathPromptOptions {
                files: true,
                directories: false,
                multiple: false,
                prompt: Some("GeoJSON file".into()),
            });
            let st = s5.clone();
            cx.spawn(async move |cx| {
                if let Ok(Ok(Some(paths))) = rx.await
                    && let Some(p) = paths.into_iter().next()
                {
                    st.update(cx, |s, cx| s.import_geojson(p, cx));
                }
            })
            .detach();
        })
        .group("File")
        .hint("Shapes from a GeoJSON file onto the shown image")
        .enabled(needs_image(s)),
        CommandSpec::new(
            "file.export_geojson",
            "Export as GeoJSON",
            IconName::FileOutput,
            st(|s, cx| s.export_geojson(cx)),
        )
        .group("File")
        .hint("The shown image's shapes as GeoJSON")
        .enabled(needs_image(s)),
        CommandSpec::new("file.tune", "Tune this device", IconName::Gauge, st(|s, cx| s.tune_device(cx)))
            .group("File")
            .hint("Benchmark this GPU once for lucem's operators and models, in the background"),
        CommandSpec::new(
            "file.close_image",
            "Close image",
            IconName::Close,
            st(|s, cx| {
                if let Some(id) = s.doc.active_image.clone() {
                    s.remove_image(id, cx);
                }
            }),
        )
        .group("File")
        .hint("Close the active image (the file on disk is not touched)")
        .key("secondary-w")
        .enabled(needs_image(s)),
    ];
    // Edit
    let (u1, u2, d1) = (s.clone(), s.clone(), s.clone());
    list.extend([
        CommandSpec::new("edit.undo", "Undo", IconName::Undo2, st(|s, cx| s.undo(false, cx)))
            .group("Edit")
            .hint("Undo the last change")
            .key("secondary-z")
            .enabled(move |cx| if u1.read(cx).can_undo() { Ok(()) } else { Err("Nothing to undo".into()) }),
        CommandSpec::new("edit.redo", "Redo", IconName::Redo2, st(|s, cx| s.undo(true, cx)))
            .group("Edit")
            .hint("Redo what was undone")
            .key("secondary-shift-z")
            .enabled(move |cx| if u2.read(cx).can_redo() { Ok(()) } else { Err("Nothing to redo".into()) }),
        CommandSpec::new(
            "edit.delete_selection",
            "Delete selected",
            IconName::Trash,
            st(|s, cx| s.delete_selection(cx)),
        )
        .group("Edit")
        .hint("The selected shapes (Del on the image)")
        .enabled(move |cx| if d1.read(cx).sel.shapes.is_empty() { Err("Select shapes first".into()) } else { Ok(()) }),
    ]);
    // View: what is drawn over the image, the views, the panels
    list.extend([
        CommandSpec::new("view.shapes", "Shapes", IconName::Shapes, tool(|t| t.show_annotations = !t.show_annotations))
            .group("View")
            .hint("Show the shapes over the image (A on the image)")
            .checked(tool_on(|t| t.show_annotations)),
        CommandSpec::new(
            "view.fill",
            "Fill regions",
            IconName::PaintBucket,
            tool(|t| t.fill_annotations = !t.fill_annotations),
        )
        .group("View")
        .hint("Fill closed shapes (Shift+F on the image)")
        .checked(tool_on(|t| t.fill_annotations)),
        CommandSpec::new("view.names", "Names", IconName::Type, tool(|t| t.show_names = !t.show_names))
            .group("View")
            .hint("Shapes' names (Shift+N on the image)")
            .checked(tool_on(|t| t.show_names)),
        CommandSpec::new(
            "view.results",
            "Results over the image",
            IconName::ChartColumn,
            tool(|t| t.show_results = !t.show_results),
        )
        .group("View")
        .hint("Show or hide the pipeline's results")
        .checked(tool_on(|t| t.show_results)),
        CommandSpec::new(
            "view.crosshair",
            "Crosshair (3D cursor)",
            IconName::Crosshair,
            tool(|t| t.crosshair = !t.crosshair),
        )
        .group("View")
        .hint("The 3D cursor drawn across planes")
        .checked(tool_on(|t| t.crosshair)),
        CommandSpec::new("view.rulers", "Rulers", IconName::Ruler, tool(|t| t.rulers = !t.rulers))
            .group("View")
            .hint("Rulers along the edges of a plane")
            .key("secondary-r")
            .checked(tool_on(|t| t.rulers)),
        CommandSpec::new("view.link", "Link views", IconName::Link, view(ViewRequest::ToggleLink))
            .group("View")
            .hint("Views of the same image move and zoom together")
            .checked({
                let s = s.clone();
                move |cx| s.read(cx).prefs.link_views
            }),
        CommandSpec::new(
            "view.pipeline_dock",
            "Pipeline under the views",
            IconName::Workflow,
            view(ViewRequest::TogglePipeline),
        )
        .group("View")
        .hint("The Pipeline as a panel of Explore")
        .checked({
            let s = s.clone();
            move |cx| s.read(cx).prefs.pipeline_dock
        }),
        CommandSpec::new("view.left", "Layers panel", IconName::Layers2, view(ViewRequest::ToggleLeft))
            .group("View")
            .hint("Show or hide the Layers panel")
            .key("secondary-["),
        CommandSpec::new("view.right", "Side panel", IconName::PanelRight, view(ViewRequest::ToggleRight))
            .group("View")
            .hint("Show or hide the studio panels")
            .key("secondary-]"),
        CommandSpec::new(
            "view.reset_layout",
            "Reset panel layout",
            IconName::RotateCcw,
            view(ViewRequest::ResetLayout),
        )
        .group("View")
        .hint("The panels back where they start"),
        CommandSpec::new("view.close", "Close this view", IconName::Close, view(ViewRequest::ClosePane))
            .group("View")
            .hint("Close the focused view")
            .enabled(needs_image(s)),
    ]);
    let (v1, v2, v3) = (s.clone(), s.clone(), s.clone());
    list.extend([
        CommandSpec::with_args::<ViewArgs>("view.show", "This view shows", IconName::LayoutGrid, move |a, _, cx| {
            let k = kind_named(&a.kind)?;
            v1.update(cx, |s, cx| s.request_view(ViewRequest::Show(k), cx));
            Ok(Value::Null)
        })
        .group("View")
        .hint("What the focused view shows: a plane, three planes, 3D or the channels side by side")
        .enabled(needs_image(s)),
        CommandSpec::with_args::<ViewArgs>("view.add", "Add a view", IconName::SquarePlus, move |a, _, cx| {
            let k = kind_named(&a.kind)?;
            v2.update(cx, |s, cx| s.request_view(ViewRequest::Add(k), cx));
            Ok(Value::Null)
        })
        .group("View")
        .hint("A new view of the image beside the others")
        .enabled(needs_image(s)),
        CommandSpec::with_args::<ArrangeArgs>(
            "view.arrange",
            "Arrange the views",
            IconName::LayoutDashboard,
            move |a, _, cx| {
                let how = Arrangement::ALL
                    .into_iter()
                    .find(|h| h.title().eq_ignore_ascii_case(&a.how))
                    .ok_or_else(|| format!("no arrangement {:?}", a.how))?;
                v3.update(cx, |s, cx| s.request_view(ViewRequest::Arrange(how), cx));
                Ok(Value::Null)
            },
        )
        .group("View")
        .hint("Tabs, side by side, stacked or a grid")
        .enabled(needs_image(s)),
    ]);
    // Image: channels and the project's images
    let (i1, i2, i3) = (s.clone(), s.clone(), s.clone());
    list.extend([
        CommandSpec::with_args::<ChannelArgs>(
            "image.channel",
            "Show or hide a channel",
            IconName::Eye,
            move |a, _, cx| {
                i1.update(cx, |s, cx| {
                    let image = s.doc.active_image.clone().ok_or("Open an image first")?;
                    let mut display = s
                        .doc
                        .image(&image)
                        .and_then(|i| i.channels.get(a.index).cloned())
                        .ok_or_else(|| format!("no channel {}", a.index))?;
                    display.visible = !display.visible;
                    s.execute(Command::SetChannel { image, channel: a.index, display }, cx)
                        .map_err(|e| e.to_string())?;
                    Ok(Value::Null)
                })
            },
        )
        .group("Image")
        .hint("Toggle a channel of the shown image")
        .enabled(needs_image(s)),
        CommandSpec::with_args::<ImageArgs>("image.select", "Show an image", IconName::Image, move |a, _, cx| {
            i2.update(cx, |s, cx| {
                s.execute(Command::SelectImage { id: a.id }, cx).map(|_| Value::Null).map_err(|e| e.to_string())
            })
        })
        .group("Image")
        .hint("Show another image of the project"),
        CommandSpec::new("image.remove", "Remove from the project (the file stays)", IconName::Trash, move |_, cx| {
            i3.update(cx, |s, cx| {
                if let Some(id) = s.doc.active_image.clone() {
                    s.remove_image(id, cx);
                }
            })
        })
        .group("Image")
        .hint("Take the shown image out of the project; its file is not touched")
        .enabled(needs_image(s)),
    ]);
    // Tools: one command each (their keys work on the image, so typing never switches tools)
    for t in Tool::BAR.iter().flatten().copied() {
        let (store, on) = (s.clone(), s.clone());
        let mut cmd = CommandSpec::new(tool_id(t), t.name(), t.icon(), move |_, cx| {
            store.update(cx, |s, cx| {
                s.set_tool(t, cx);
                s.set_workspace(Workspace::Explore, cx);
            })
        })
        .group("Tools")
        .hint(format!("{} · key {} on the image", t.hint(), t.key().to_uppercase()))
        .checked(move |cx| on.read(cx).tool.tool == t);
        if t == Tool::Segment {
            let store = s.clone();
            cmd = cmd.enabled(move |cx| {
                let s = store.read(cx);
                if s.ml.segmenter(s.prefs.ml_model.as_deref()).is_some() {
                    Ok(())
                } else {
                    Err("Install Segment Anything in Settings › Models".into())
                }
            });
        }
        list.push(cmd);
    }
    // The brush's size from the keyboard: commands, so GPUI's keymap matches the keys (whatever the
    // layout reports for `=` and `-`) wherever the focus is
    list.extend([
        CommandSpec::new("tool.brush_bigger", "Brush bigger", IconName::Plus, tool(|t| t.resize_brush(1.0)))
            .group("Tools")
            .hint("A larger brush, eraser and wand (also ] on the image)")
            .key("secondary-="),
        CommandSpec::new("tool.brush_smaller", "Brush smaller", IconName::Minus, tool(|t| t.resize_brush(-1.0)))
            .group("Tools")
            .hint("A smaller brush, eraser and wand (also [ on the image)")
            .key("secondary--"),
    ]);
    // Shapes: combine the selected regions; masks
    for op in ShapeOp::ALL {
        let (store, sel) = (s.clone(), s.clone());
        let icon = match op {
            ShapeOp::Add => IconName::SquaresUnite,
            ShapeOp::Subtract => IconName::SquaresSubtract,
            ShapeOp::Intersect => IconName::SquaresIntersect,
            ShapeOp::Xor => IconName::SquaresExclude,
        };
        list.push(
            CommandSpec::new(format!("shapes.{}", op.title().to_lowercase()), op.hint(), icon, move |_, cx| {
                store.update(cx, |s, cx| s.combine_shapes(op, cx))
            })
            .group("Shapes")
            .hint("The selected regions as one")
            .enabled(move |cx| {
                if sel.read(cx).sel.shapes.len() >= 2 { Ok(()) } else { Err("Select two regions or more".into()) }
            }),
        );
    }
    {
        let (store, sel) = (s.clone(), s.clone());
        list.push(
            CommandSpec::new(
                "shapes.tile_grid",
                "Create tile grid inside shape (256 px)",
                IconName::LayoutGrid,
                move |_, cx| store.update(cx, |s, cx| s.create_tile_grid(256.0, 0.0, true, cx)),
            )
            .group("Shapes")
            .hint("Fill the selected region(s) with a clipped 256 px tile grid (QuPath-style)")
            .enabled(move |cx| {
                if !sel.read(cx).sel.shapes.is_empty() { Ok(()) } else { Err("Select a region shape first".into()) }
            }),
        );
    }
    let masks: [(&str, &str, usize, IconName, MaskOperation); 6] = [
        ("union", "Union", 2, IconName::SquaresUnite, MaskOperation::Union),
        ("intersect", "Intersect", 2, IconName::SquaresIntersect, MaskOperation::Intersect),
        ("subtract", "Subtract", 2, IconName::SquaresSubtract, MaskOperation::Subtract),
        ("invert", "Invert", 1, IconName::Contrast, MaskOperation::Invert),
        ("grow", "Grow 2 px", 1, IconName::Expand, MaskOperation::Op(lucem_operations::Op::Dilate { radius: 2 })),
        ("shrink", "Shrink 2 px", 1, IconName::Shrink, MaskOperation::Op(lucem_operations::Op::Erode { radius: 2 })),
    ];
    for (id, title, need, icon, op) in masks {
        let (store, sel) = (s.clone(), s.clone());
        list.push(
            CommandSpec::new(format!("mask.{id}"), title, icon, move |_, cx| {
                store.update(cx, |s, cx| s.apply_mask_operation(op.clone(), cx))
            })
            .group("Masks")
            .hint("Of the selected masks")
            .enabled(move |cx| {
                if sel.read(cx).selected_masks().len() >= need {
                    Ok(())
                } else {
                    Err(format!("Select {need} mask{} first", if need > 1 { "s" } else { "" }))
                }
            }),
        );
    }
    // Process: every operation (a step on the shown channel, or a node on the Pipeline's canvas)
    let pipeline = c.pipeline.clone();
    for cat in operations() {
        for it in cat.items {
            let Template::Op(op) = it.template.clone() else { continue };
            let (store, pipeline, node_op) = (s.clone(), pipeline.clone(), lucem_operations::contract::op_id(&op));
            let op_hint = format!("{} · {} [{}]", op.description(), it.hint, op.keywords());
            list.push(
                CommandSpec::with_args::<OpArgs>(op_id(&it.label), it.label.clone(), cat.icon, move |a, _, cx| {
                    let on_canvas = a.node || store.read(cx).workspace == Workspace::Pipeline;
                    if on_canvas {
                        let _ = pipeline
                            .update(cx, |p, cx| p.canvas().clone().update(cx, |c, cx| c.add_op(&node_op, None, cx)));
                    } else {
                        apply_op(&store, op.clone(), cx);
                    }
                    Ok(Value::Null)
                })
                .group(cat.name)
                .hint(op_hint),
            );
        }
    }
    let (f1, f2, g1) = (c.clone(), s.clone(), s.clone());
    list.push(
        CommandSpec::new("process.gallery", "Visual op gallery…", IconName::LayoutGrid, move |_, cx| {
            g1.update(cx, |_, cx| cx.emit(AppEvent::OpenOpGallery));
        })
        .group("Process")
        .hint("Preview 14 operations live on your image with Before ↔ After hover transition")
        .enabled(needs_image(s)),
    );
    list.push(
        CommandSpec::new("process.find", "Find an operation…", IconName::Search, move |window, cx| {
            let pipeline = f2.read(cx).workspace == Workspace::Pipeline;
            let filter: kitchen_shell::search::Filter = Rc::new(|c: &CommandSpec| c.id.starts_with("process.op."));
            let title = if pipeline { "Add a node" } else { "Find an operation" };
            f1.shell(cx, |sh, cx| sh.open_search_with(Some((title.into(), filter)), window, cx));
        })
        .group("Process")
        .hint("Search the operations only")
        .key("f3")
        .read_only(),
    );
    // Analyze: the measurements table (a domain plugin adds what finds and measures)
    let a1 = s.clone();
    list.push(
        CommandSpec::new("analyze.table", "Measurements table", IconName::Table2, move |_, cx| {
            a1.update(cx, |s, cx| s.set_workspace(Workspace::Analyze, cx))
        })
        .group("Analyze")
        .hint("The Analyze workspace")
        .read_only(),
    );
    for p in crate::plugin::views() {
        list.extend(p.commands(s));
    }
    // Example 03: a pipeline as a button (saved as a recipe, pinned, pressed on the shown image)
    #[cfg(not(target_family = "wasm"))]
    list.extend(recipe_commands(s));
    // Automate: scripts
    let (p1, p2) = (s.clone(), s.clone());
    list.extend([
        CommandSpec::new("script.new_python", "New Python script node…", IconName::SquareTerminal, move |_, cx| {
            p1.update(cx, |s, cx| s.add_script_node(crate::data::script::Language::Python, cx))
        })
        .group("Automate")
        .hint("A step written in Python"),
        CommandSpec::new("script.new_rust", "New Rust script node…", IconName::SquareTerminal, move |_, cx| {
            p2.update(cx, |s, cx| s.add_script_node(crate::data::script::Language::Rust, cx))
        })
        .group("Automate")
        .hint("A step written in Rust (crates allowed)"),
    ]);
    #[cfg(not(target_family = "wasm"))]
    {
        let (an, an_store) = (c.analyze.clone(), s.clone());
        list.push(
            CommandSpec::new("analyze.code", "Code on the measurement table", IconName::Code, move |_, cx| {
                an_store.update(cx, |s, cx| s.set_workspace(Workspace::Analyze, cx));
                let _ = an.update(cx, |a, cx| a.open_code(cx));
            })
            .group("Automate")
            .hint("Python or Rust over the table"),
        );
    }
    // What an agent needs to see and point: a snapshot, the shapes, drawing and naming them
    let (n1, n2, n3, n4, n5, n6) = (s.clone(), s.clone(), s.clone(), s.clone(), s.clone(), s.clone());
    list.extend([
        CommandSpec::with_args::<SnapshotArgs>("view.snapshot", "Snapshot of the image", IconName::Camera, move |a, _, cx| snapshot(n1.read(cx), a.max_side.unwrap_or(1024).clamp(64, 2048)))
            .group("View")
            .hint("The shown image as a picture (its channels as displayed, the shapes outlined), with every shape's id, class and box in image pixels")
            .enabled(needs_image(s))
            .read_only(),
        CommandSpec::with_args::<ListArgs>("shapes.list", "List the shapes", IconName::Shapes, move |a, _, cx| Ok(shapes_of(n2.read(cx), a.class.as_deref())))
            .group("Shapes")
            .hint("The shapes of the shown image: id, class, kind, box and area in image pixels (and µm)")
            .enabled(needs_image(s))
            .read_only(),
        CommandSpec::with_args::<DrawArgs>("shapes.draw", "Draw a shape", IconName::Shapes, move |a, _, cx| n3.update(cx, |s, cx| draw_shape(s, a, cx)))
            .group("Shapes")
            .hint("A rectangle or ellipse (two corners), a polygon (three points or more) or a point, in image pixels, of a class (made when new)")
            .enabled(needs_image(s)),
        CommandSpec::with_args::<IdsClassArgs>("shapes.set_class", "Set the shapes' class", IconName::Tag, move |a, _, cx| {
            n4.update(cx, |s, cx| {
                ensure_class(s, &a.class, cx);
                s.execute(Command::SetAnnotationsClass { ids: a.ids.clone(), class: a.class.clone() }, cx).map_err(|e| e.to_string())?;
                Ok(json!({ "ids": a.ids, "class": a.class }))
            })
        })
        .group("Shapes")
        .hint("Moves shapes (by id) to a class, made when new: \"call that region tissue\""),
        CommandSpec::with_args::<IdsArgs>("shapes.delete", "Delete shapes", IconName::Trash, move |a, _, cx| {
            n5.update(cx, |s, cx| s.execute(Command::RemoveAnnotations { ids: a.ids.clone() }, cx).map(|_| json!({ "deleted": a.ids })).map_err(|e| e.to_string()))
        })
        .group("Shapes")
        .hint("Removes shapes by id"),
        CommandSpec::with_args::<ClassArgs>("classes.add", "Add a class", IconName::Plus, move |a, _, cx| {
            n6.update(cx, |s, cx| {
                let color = a.color.unwrap_or_else(|| crate::data::objects::hashed_color(&a.name));
                s.execute(Command::SetClass { class: crate::domain::annotation::ClassDoc { name: a.name.clone(), color, visible: true, opacity: 1.0 } }, cx).map_err(|e| e.to_string())?;
                Ok(json!({ "class": a.name, "color": color }))
            })
        })
        .group("Shapes")
        .hint("A shape class (or recolours one with that name)"),
    ]);

    // Help, Settings sections, where lucem runs
    let (h, ab, m1, r1) = (c.toggle_help.clone(), c.toggle_about.clone(), c.clone(), s.clone());
    list.extend([
        CommandSpec::new("help.about", "About Lucem", IconName::Info, move |w, cx| ab(w, cx))
            .group("Help")
            .hint("Version, compute runtime, and links")
            .read_only(),
        CommandSpec::new("help.keys", "Keyboard & mouse", IconName::Keyboard, move |w, cx| h(w, cx))
            .group("Help")
            .hint("Every key and gesture")
            .key("f1")
            .read_only(),
        CommandSpec::new("help.docs", "Documentation", IconName::BookOpen, |_, cx| {
            cx.open_url("https://neuro-kitchen.github.io/lucem/")
        })
        .group("Help")
        .hint("Open the Lucem documentation in your browser")
        .read_only(),
        CommandSpec::new("help.issues", "Report an issue", IconName::ExternalLink, |_, cx| {
            cx.open_url("https://github.com/neuro-kitchen/lucem/issues")
        })
        .group("Help")
        .hint("Open GitHub Issues to report a bug or request a feature")
        .read_only(),
        CommandSpec::new("settings.models", "Models…", IconName::Sparkles, move |window, cx| {
            m1.shell(cx, |sh, cx| {
                let i = sh.settings_index("Models");
                sh.show_settings(i, window, cx)
            })
        })
        .group("App")
        .hint("Install and choose the model plugins (Settings › Models)")
        .read_only(),
        CommandSpec::new("remote.this", "This computer", IconName::Monitor, |_, _| {})
            .group("App")
            .hint("lucem runs on this computer")
            .checked(|_| true)
            .read_only(),
        CommandSpec::new("remote.connect", "Connect to a lucem server…", IconName::Server, move |_, cx| {
            r1.update(cx, |s, cx| s.set_status("Asking the paired servers for their images…", cx));
            let st = r1.clone();
            let task = cx.background_executor().spawn(async { crate::data::remote::refresh() });
            cx.spawn(async move |cx| {
                let said = task.await;
                st.update(cx, |s, cx| s.set_status(said, cx));
            })
            .detach();
        })
        .group("App")
        .hint(
            "List the images of the servers this computer is paired with (lucem pair); open them from the server menu",
        )
        .enabled(|_| {
            if !crate::data::remote::has_servers() {
                Err("No paired servers: `lucem pair <host:port> <code>` pairs this computer with one".into())
            } else {
                Ok(())
            }
        }),
    ]);
    registry.extend(list);
    providers(registry, s);
    for p in crate::plugin::views() {
        p.providers(registry, s);
    }
}

/// A snapshot's size.
#[derive(Deserialize, JsonSchema)]
struct SnapshotArgs {
    /// Its longest side in pixels (default 1024).
    #[serde(default)]
    max_side: Option<usize>,
}

/// A pipeline saved as a recipe.
#[cfg(not(target_family = "wasm"))]
#[derive(Deserialize, JsonSchema, Default)]
struct SaveRecipeArgs {
    /// Its name: lowercase letters, digits and _ (`cell_detect`); its op is `recipe:<name>`.
    #[serde(default)]
    name: Option<String>,
    /// For people (`Cell detect`).
    #[serde(default)]
    title: Option<String>,
    /// The parameters it lets its caller set, as `node.param` (`mask.value`); the rest are fixed.
    #[serde(default)]
    expose: Vec<String>,
}

/// A recipe.
#[cfg(not(target_family = "wasm"))]
#[derive(Deserialize, JsonSchema)]
struct RecipeArgs {
    /// Its name (`cell_detect`).
    name: String,
    /// Its exposed parameters to set, by name; the rest keep their saved values.
    #[serde(default)]
    params: std::collections::BTreeMap<String, kitchen_contract::ParamValue>,
}

/// Saving, pinning and running recipes.
#[cfg(not(target_family = "wasm"))]
fn recipe_commands(s: &Entity<Store>) -> Vec<CommandSpec> {
    let (s1, s2, s3) = (s.clone(), s.clone(), s.clone());
    vec![
        CommandSpec::with_args::<SaveRecipeArgs>(
            "pipeline.save_as_recipe",
            "Save as recipe",
            IconName::BookmarkPlus,
            move |a, _, cx| {
                s1.update(cx, |s, cx| {
                    let name = a.name.unwrap_or_else(|| format!("recipe_{}", s.recipes().len() + 1));
                    s.save_as_recipe(&name, a.title, &a.expose, cx).map(|id| json!({ "op": id }))
                })
            },
        )
        .group("Automate")
        .hint("The selected node's result, as one op you can pin to Explore"),
        CommandSpec::with_args::<RecipeArgs>(
            "recipe.pin",
            "Pin a recipe to Explore",
            IconName::Pin,
            move |a, _, cx| {
                let pinned = s2.update(cx, |s, cx| s.pin_recipe(&a.name, cx));
                Ok(json!({ "pinned": pinned }))
            },
        )
        .group("Automate")
        .hint("Show it in Explore's Analyze menu, or no longer"),
        CommandSpec::with_args::<RecipeArgs>("recipe.run", "Run a recipe", IconName::Play, move |a, _, cx| {
            s3.update(cx, |s, cx| s.run_recipe(&a.name, a.params, cx)).map(|()| json!({ "started": a.name }))
        })
        .group("Analyze")
        .hint("On the shown image; its objects show on the image and in Analyze")
        .enabled(needs_image(s)),
    ]
}

/// Which shapes.
#[derive(Deserialize, JsonSchema)]
struct ListArgs {
    /// Only this class.
    #[serde(default)]
    class: Option<String>,
}

/// A shape to draw.
#[derive(Deserialize, JsonSchema)]
struct DrawArgs {
    /// "rect", "ellipse" (two corners of its box), "polygon" (3 points or more) or "point".
    kind: String,
    /// Points in image pixels (level 0), `[x, y]`.
    points: Vec<[f64; 2]>,
    /// Its class (made when new; default "Region").
    #[serde(default)]
    class: Option<String>,
}

/// Shapes and a class.
#[derive(Deserialize, JsonSchema)]
struct IdsClassArgs {
    ids: Vec<String>,
    class: String,
}

/// Shapes by id.
#[derive(Deserialize, JsonSchema)]
struct IdsArgs {
    ids: Vec<String>,
}

/// A class.
#[derive(Deserialize, JsonSchema)]
struct ClassArgs {
    name: String,
    /// `[r, g, b]` (default: from the name).
    #[serde(default)]
    color: Option<[u8; 3]>,
}

/// Makes the class `name` when there is none.
fn ensure_class(s: &mut Store, name: &str, cx: &mut gpui_kit::Context<Store>) {
    if s.doc.class(name).is_none() {
        let class = crate::domain::annotation::ClassDoc {
            name: name.to_string(),
            color: crate::data::objects::hashed_color(name),
            visible: true,
            opacity: 1.0,
        };
        let _ = s.execute(Command::SetClass { class }, cx);
    }
}

/// Draws a shape of the shown image and returns its id.
fn draw_shape(s: &mut Store, a: DrawArgs, cx: &mut gpui_kit::Context<Store>) -> Result<Value, String> {
    use crate::domain::annotation::{Annotation, Shape};
    let image = s.doc.active_image.clone().ok_or("Open an image first")?;
    let p = &a.points;
    let corners = || -> Result<(f64, f64, f64, f64), String> {
        if p.len() < 2 {
            return Err("two corners: [[x0, y0], [x1, y1]]".into());
        }
        Ok((p[0][0].min(p[1][0]), p[0][1].min(p[1][1]), p[0][0].max(p[1][0]), p[0][1].max(p[1][1])))
    };
    let shape = match a.kind.to_ascii_lowercase().as_str() {
        "rect" | "rectangle" => {
            let (x0, y0, x1, y1) = corners()?;
            Shape::Rect { x: x0, y: y0, w: x1 - x0, h: y1 - y0 }
        }
        "ellipse" => {
            let (x0, y0, x1, y1) = corners()?;
            Shape::Ellipse { cx: (x0 + x1) / 2.0, cy: (y0 + y1) / 2.0, rx: (x1 - x0) / 2.0, ry: (y1 - y0) / 2.0 }
        }
        "polygon" if p.len() >= 3 => Shape::Polygon { points: p.clone() },
        "polygon" => return Err("a polygon needs three points or more".into()),
        "point" if !p.is_empty() => Shape::Point { x: p[0][0], y: p[0][1] },
        other => return Err(format!("unknown kind {other:?}: rect, ellipse, polygon or point")),
    };
    let class = a.class.unwrap_or_else(|| "Region".to_string());
    ensure_class(s, &class, cx);
    let before: std::collections::HashSet<String> = s.doc.annotations.iter().map(|a| a.id.clone()).collect();
    s.execute(
        Command::AddAnnotation {
            annotation: Annotation {
                id: String::new(),
                image,
                shape,
                class: class.clone(),
                note: String::new(),
                z: None,
            },
        },
        cx,
    )
    .map_err(|e| e.to_string())?;
    let id = s.doc.annotations.iter().find(|a| !before.contains(&a.id)).map(|a| a.id.clone()).unwrap_or_default();
    Ok(json!({ "id": id, "class": class }))
}

/// The shapes of the shown image: id, class, kind, box (image pixels) and area (px², µm²).
fn shapes_of(s: &Store, class: Option<&str>) -> Value {
    let Some(image) = s.doc.active_image.clone() else { return json!([]) };
    let um = s.pyramids.get(&image).and_then(|p| p.pixel_size_um);
    let list: Vec<Value> = s
        .doc
        .annotations
        .iter()
        .filter(|a| a.image == image && class.is_none_or(|c| a.class == c))
        .map(|a| {
            let (x0, y0, x1, y1) = a.shape.bounds();
            let outline = a.shape.outline();
            let area = if a.shape.is_region() && outline.len() > 2 {
                outline.iter().zip(outline.iter().cycle().skip(1)).map(|(p, q)| p[0] * q[1] - q[0] * p[1]).sum::<f64>().abs() / 2.0
            } else {
                0.0
            };
            let kind = serde_json::to_value(&a.shape).ok().and_then(|v| v.as_object().and_then(|m| m.keys().next().cloned())).unwrap_or_default();
            json!({ "id": a.id, "class": a.class, "kind": kind, "bbox_px": [x0, y0, x1, y1], "area_px2": area, "area_um2": um.map(|u| area * u * u) })
        })
        .collect();
    json!({ "image": image, "pixel_size_um": um, "shapes": list })
}

/// Base64 (standard alphabet, padded).
fn base64(bytes: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for c in bytes.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        out.push(A[(n >> 18) as usize & 63] as char);
        out.push(A[(n >> 12) as usize & 63] as char);
        out.push(if c.len() > 1 { A[(n >> 6) as usize & 63] as char } else { '=' });
        out.push(if c.len() > 2 { A[n as usize & 63] as char } else { '=' });
    }
    out
}

/// The shown image as a PNG at most `max_side` pixels on its longest side: a level of its pyramid
/// that fits (one read of that level; nothing at full resolution), its channels as displayed, the
/// shapes outlined in their class colours; with the shapes' ids, classes and boxes in image pixels
/// and the scale between the two.
fn snapshot(s: &Store, max_side: usize) -> Result<Value, String> {
    use lucem_view::{ChannelDisplay, composite_bgra};
    let image = s.doc.active_image.clone().ok_or("Open an image first")?;
    let py = s.pyramids.get(&image).ok_or("The image is still opening")?;
    let img = s.doc.image(&image).ok_or("no such image")?;
    let level = (0..py.levels.len())
        .find(|&l| py.levels[l].width.max(py.levels[l].height) <= max_side)
        .unwrap_or(py.coarsest());
    let l = py.levels[level].clone();
    let plane = l.depth / 2;
    let mut planes = Vec::new();
    for (ch, c) in img.channels.iter().enumerate().filter(|(_, c)| c.visible) {
        let d = ChannelDisplay {
            visible: true,
            color: [c.color[0] as f32 / 255.0, c.color[1] as f32 / 255.0, c.color[2] as f32 / 255.0],
            min: c.min,
            max: c.max,
            gamma: c.gamma,
        };
        planes.push((py.read_region_at(level, ch, plane, 0, 0, l.width, l.height).map_err(|e| e.to_string())?, d));
    }
    let refs: Vec<(&[f32], ChannelDisplay)> = planes.iter().map(|(v, d)| (v.as_slice(), *d)).collect();
    let (w, h) = (l.width, l.height);
    let bgra = if refs.is_empty() { vec![0u8; w * h * 4] } else { composite_bgra(&refs, w * h) };
    let mut rgb: Vec<u8> = bgra.chunks_exact(4).flat_map(|p| [p[2], p[1], p[0]]).collect();
    // The shapes, outlined (level-0 pixels → this level)
    let ds = l.downsample;
    let mut put = |x: i64, y: i64, c: [u8; 3]| {
        if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
            let i = (y as usize * w + x as usize) * 3;
            rgb[i..i + 3].copy_from_slice(&c);
        }
    };
    for a in s.doc.annotations.iter().filter(|a| a.image == image) {
        let color = s.doc.class(&a.class).map(|c| c.color).unwrap_or([255, 255, 0]);
        let pts: Vec<(f64, f64)> = a.shape.outline().iter().map(|p| (p[0] / ds, p[1] / ds)).collect();
        let closed = a.shape.is_region();
        let segments = if closed { pts.len() } else { pts.len().saturating_sub(1) };
        for k in 0..segments {
            let (p, q) = (pts[k], pts[(k + 1) % pts.len()]);
            let steps = ((q.0 - p.0).abs().max((q.1 - p.1).abs()).ceil() as usize).max(1);
            for t in 0..=steps {
                let f = t as f64 / steps as f64;
                let (x, y) = ((p.0 + (q.0 - p.0) * f).round() as i64, (p.1 + (q.1 - p.1) * f).round() as i64);
                // Two pixels wide, to read at this size
                put(x, y, color);
                put(x + 1, y, color);
                put(x, y + 1, color);
            }
        }
        if pts.len() == 1 {
            let (x, y) = (pts[0].0.round() as i64, pts[0].1.round() as i64);
            for dy in -3..=3 {
                for dx in -3..=3 {
                    put(x + dx, y + dy, color);
                }
            }
        }
    }
    let mut png = Vec::new();
    image::ImageEncoder::write_image(
        image::codecs::png::PngEncoder::new(&mut png),
        &rgb,
        w as u32,
        h as u32,
        image::ExtendedColorType::Rgb8,
    )
    .map_err(|e| e.to_string())?;
    let full = &py.levels[0];
    let mut out = shapes_of(s, None);
    if let Some(m) = out.as_object_mut() {
        m.insert("image".into(), json!({ "data": base64(&png), "mime_type": "image/png" }));
        m.insert("snapshot_px".into(), json!([w, h]));
        m.insert("image_px".into(), json!([full.width, full.height]));
        m.insert("image_px_per_snapshot_px".into(), json!(ds));
        m.insert("note".into(), json!("Shapes are outlined in their class colours. Positions (bbox_px, points for shapes_draw) are in image pixels: a snapshot pixel (x, y) is image pixel (x · image_px_per_snapshot_px, y · image_px_per_snapshot_px)."));
    }
    Ok(out)
}

/// The menu entries that follow what the project holds.
fn providers(registry: &Registry, s: &Entity<Store>) {
    let store = s.clone();
    registry.provide("remote.images", |_| {
        let mut out = Vec::new();
        for (addr, found) in crate::data::remote::last_listed() {
            out.push(MenuItem::Separator);
            match found {
                Ok(images) if images.is_empty() => out.push(MenuItem::label(format!("{addr}: no images"))),
                Ok(images) => {
                    out.push(MenuItem::label(addr.clone()));
                    out.extend(images.iter().take(40).map(|p| {
                        MenuItem::run(
                            p.clone(),
                            "file.open",
                            json!({"path": crate::data::remote::remote_name(&addr, p)}),
                        )
                        .icon(IconName::Image)
                    }));
                }
                Err(e) => out.push(MenuItem::label(e)),
            }
        }
        out
    });
    registry.provide("file.recent", move |cx| {
        let recent = store.read(cx).prefs.recent.clone();
        if recent.is_empty() {
            return vec![];
        }
        let mut out = vec![MenuItem::Separator, MenuItem::label("Recent")];
        out.extend(
            recent
                .iter()
                .take(8)
                .map(|p| MenuItem::run(crate::data::store::display_name(p), "file.open", json!({"path": p}))),
        );
        out
    });
    let store = s.clone();
    registry.provide("image.channels", move |cx| {
        let s = store.read(cx);
        let Some(img) = s.doc.active() else { return vec![MenuItem::label("No image open")] };
        img.channels
            .iter()
            .enumerate()
            .map(|(k, c)| MenuItem::run(c.label.clone(), "image.channel", json!({"index": k})).checked(c.visible))
            .collect()
    });
    let store = s.clone();
    registry.provide("image.images", move |cx| {
        let s = store.read(cx);
        s.doc
            .images
            .iter()
            .map(|i| {
                MenuItem::run(i.name.clone(), "image.select", json!({"id": i.id}))
                    .icon(IconName::Image)
                    .checked(s.doc.active_image.as_deref() == Some(i.id.as_str()))
            })
            .collect()
    });
    #[cfg(not(target_family = "wasm"))]
    {
        let store = s.clone();
        registry.provide("recipes.pinned", move |cx| {
            let s = store.read(cx);
            let saved = s.recipes();
            let pinned: Vec<MenuItem> = s
                .prefs
                .pinned_recipes
                .iter()
                .filter_map(|n| saved.iter().find(|r| &r.name == n))
                .map(|r| MenuItem::run(r.title.clone(), "recipe.run", json!({ "name": r.name })).icon(IconName::Play))
                .collect();
            if pinned.is_empty() {
                vec![MenuItem::label("No pinned recipes (Pipeline › Save as recipe, then pin it)")]
            } else {
                pinned
            }
        });
        let store = s.clone();
        registry.provide("recipes.all", move |cx| {
            let s = store.read(cx);
            s.recipes()
                .into_iter()
                .map(|r| {
                    let on = s.prefs.pinned_recipes.contains(&r.name);
                    MenuItem::run(r.title.clone(), "recipe.pin", json!({ "name": r.name })).checked(on)
                })
                .collect()
        });
    }
    registry.provide("view.kinds", |_| {
        ViewKind::ALL
            .iter()
            .map(|k| {
                MenuItem::run(format!("{}: {}", k.title(), k.hint()), "view.show", json!({"kind": k.title()}))
                    .icon(k.icon())
            })
            .collect()
    });
    registry.provide("view.add_kinds", |_| {
        let mut out: Vec<MenuItem> = ViewKind::ALL
            .iter()
            .map(|k| {
                MenuItem::run(format!("Add a {} view", k.title()), "view.add", json!({"kind": k.title()}))
                    .icon(k.icon())
            })
            .collect();
        out.push(MenuItem::command("view.close"));
        out.push(MenuItem::Separator);
        out.extend(
            Arrangement::ALL
                .iter()
                .map(|h| MenuItem::run(format!("Arrange: {}", h.title()), "view.arrange", json!({"how": h.title()}))),
        );
        out
    });
    registry.provide("process.families", |_| {
        operations()
            .into_iter()
            .map(|c| {
                let items = c
                    .items
                    .iter()
                    .filter(|i| matches!(i.template, Template::Op(_)))
                    .map(|i| MenuItem::command(op_id(&i.label)))
                    .collect();
                MenuItem::submenu_with_icon(c.name, c.icon, items)
            })
            .collect()
    });
}

/// The app menu (named after the app): files, projects, shapes; Settings comes last (the frame's).
pub fn app_menu() -> Vec<MenuItem> {
    let mut items = vec![
        MenuItem::command("file.new"),
        MenuItem::command("file.open_image"),
        MenuItem::command("file.open_project"),
        MenuItem::command("file.save_in"),
        MenuItem::Separator,
        MenuItem::label("Shapes"),
        MenuItem::command("file.import_geojson"),
        MenuItem::command("file.export_geojson"),
    ];
    // What the domain plugins export (histology: the cell measurements)
    items.extend(crate::plugin::views().iter().flat_map(|p| p.menu_items("File")));
    items.extend([
        MenuItem::provided("file.recent"),
        MenuItem::Separator,
        MenuItem::command("file.tune"),
        MenuItem::Separator,
        MenuItem::command("file.close_image"),
    ]);
    items
}

/// Explore's menu row, by purpose: Edit, View, Image, Shapes, Process, Analyze, Classify,
/// Automate.
pub fn explore_menus() -> Vec<MenuSpec> {
    let c = |id: &str| MenuItem::command(id.to_string());
    let tools = |ts: &[Tool]| ts.iter().map(|t| c(&tool_id(*t))).collect::<Vec<_>>();
    let mut shapes = vec![MenuItem::label("Select")];
    shapes.extend(tools(&[Tool::Select, Tool::Marquee]));
    shapes.push(MenuItem::submenu_with_icon(
        "Combine the selected shapes",
        IconName::SquaresUnite,
        ShapeOp::ALL.iter().map(|o| c(&format!("shapes.{}", o.title().to_lowercase()))).collect(),
    ));
    shapes.push(c("shapes.tile_grid"));
    shapes.push(MenuItem::Separator);
    shapes.push(MenuItem::label("Draw"));
    shapes.extend(tools(&[
        Tool::Rect,
        Tool::Ellipse,
        Tool::Polygon,
        Tool::Lasso,
        Tool::Point,
        Tool::Brush,
        Tool::Eraser,
        Tool::Wand,
        Tool::Threshold,
        Tool::Segment,
    ]));
    shapes.push(MenuItem::Separator);
    shapes.push(MenuItem::submenu_with_icon(
        "Combine the selected masks",
        IconName::Combine,
        ["union", "intersect", "subtract", "invert", "grow", "shrink"]
            .iter()
            .map(|m| c(&format!("mask.{m}")))
            .collect(),
    ));
    shapes.extend([MenuItem::Separator, MenuItem::label("Measure")]);
    shapes.extend(tools(&[Tool::Ruler, Tool::Probe]));
    shapes.extend([MenuItem::Separator, c("edit.delete_selection")]);
    vec![
        MenuSpec::new("Edit", vec![c("edit.undo"), c("edit.redo"), MenuItem::Separator, c("edit.delete_selection")]),
        MenuSpec::new(
            "View",
            vec![
                MenuItem::label("Show over the image"),
                c("view.shapes"),
                c("view.fill"),
                c("view.names"),
                c("view.results"),
                c("view.crosshair"),
                c("view.rulers"),
                MenuItem::Separator,
                MenuItem::submenu_with_icon(
                    "This view shows",
                    IconName::LayoutGrid,
                    vec![MenuItem::provided("view.kinds")],
                ),
                MenuItem::submenu_with_icon("Views", IconName::SquarePlus, vec![MenuItem::provided("view.add_kinds")]),
                c("view.link"),
                c("view.pipeline_dock"),
                MenuItem::Separator,
                c("view.left"),
                c("view.right"),
                c("view.reset_layout"),
                MenuItem::Separator,
                c("shell.theme"),
            ],
        ),
        MenuSpec::new(
            "Image",
            vec![
                MenuItem::label("Channels shown"),
                MenuItem::provided("image.channels"),
                MenuItem::Separator,
                MenuItem::label("Images of the project"),
                MenuItem::provided("image.images"),
                MenuItem::Separator,
                c("file.open_image"),
                c("image.remove"),
            ],
        ),
        MenuSpec::new("Shapes", shapes),
        MenuSpec::new(
            "Process",
            vec![
                c("process.gallery"),
                c("process.find"),
                MenuItem::Separator,
                MenuItem::label("A step on the shown channel"),
                MenuItem::provided("process.families"),
            ],
        ),
        MenuSpec::new("Analyze", {
            let mut items: Vec<MenuItem> =
                crate::plugin::views().iter().flat_map(|p| p.menu_items("Analyze")).collect();
            items.extend([
                MenuItem::label("Recipes"),
                MenuItem::provided("recipes.pinned"),
                MenuItem::submenu_with_icon("Pin a recipe", IconName::Pin, vec![MenuItem::provided("recipes.all")]),
                MenuItem::Separator,
                MenuItem::label("Measure"),
                c("analyze.table"),
            ]);
            items.extend(crate::plugin::views().iter().flat_map(|p| p.menu_items("Measure")));
            items
        }),
    ]
    .into_iter()
    .chain(crate::plugin::views().iter().flat_map(|p| p.menus()))
    .chain([MenuSpec::new(
        "Automate",
        vec![
            MenuItem::label("Pipeline"),
            c("shell.workspace.pipeline"),
            c("view.pipeline_dock"),
            c("pipeline.save_as_recipe"),
            MenuItem::Separator,
            MenuItem::label("Scripts (Python, Rust)"),
            c("script.new_python"),
            c("script.new_rust"),
            c("analyze.code"),
        ],
    )])
    .collect()
}

/// The workspace ids the frame uses (`shell.workspace.<id>`).
pub fn workspace_id(w: Workspace) -> SharedString {
    w.title().to_lowercase().into()
}
