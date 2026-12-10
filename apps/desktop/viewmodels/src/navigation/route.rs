//! The workspaces of the title bar (Blender style): each is a stage of the work on the project.

use gpui_kit::assets::IconName;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum Workspace {
    /// The image: view, annotate, measure, apply operations.
    #[default]
    Explore,
    /// The processing graph on a canvas.
    Pipeline,
    /// Tables of measurements.
    Analyze,
    /// Simplified Zed-style script editor for Python & Rust ops.
    Code,
    /// Publication figure composer: multi-panel channels, stages, scale bars, titles, and PNG/SVG export.
    Figure,
}

impl Workspace {
    pub const ALL: [Workspace; 5] =
        [Workspace::Explore, Workspace::Pipeline, Workspace::Analyze, Workspace::Code, Workspace::Figure];

    pub fn title(self) -> &'static str {
        match self {
            Workspace::Explore => "Explore",
            Workspace::Pipeline => "Pipeline",
            Workspace::Analyze => "Analyze",
            Workspace::Code => "Code",
            Workspace::Figure => "Figure",
        }
    }

    pub fn hint(self) -> &'static str {
        match self {
            Workspace::Explore => "The image: view, annotate, measure, apply operations (Ctrl+1)",
            Workspace::Pipeline => "The processing graph: sources, operations and results on a canvas (Ctrl+Alt+P)",
            Workspace::Analyze => "Measurements of annotations and objects as tables (Ctrl+2)",
            Workspace::Code => "Write and edit Python & Rust script ops (Ctrl+Alt+C)",
            Workspace::Figure => "Compose publication figures from channels, pipeline stages, and ROIs (Ctrl+3)",
        }
    }

    pub fn icon(self) -> IconName {
        match self {
            Workspace::Explore => IconName::Microscope,
            Workspace::Pipeline => IconName::Workflow,
            Workspace::Analyze => IconName::Table2,
            Workspace::Code => IconName::Code,
            Workspace::Figure => IconName::LayoutGrid,
        }
    }
}
