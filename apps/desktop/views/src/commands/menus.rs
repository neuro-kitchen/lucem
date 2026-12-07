//! The app menu and Explore's menus.

#[allow(unused_imports)]
use super::*;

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
