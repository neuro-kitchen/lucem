//! The root view: kitchen-shell's frame (title bar with the Lucem menu, Help, the workspaces, the
//! project and where lucem runs; the workspace's menu row; the workspace as a card; the status
//! bar with the jobs and this computer's load; Settings; the search) around lucem's three
//! workspaces. Every action is a command of one registry (`crate::commands`), so the menus, the
//! keys, the search and an agent see the same list. Without an image Explore shows the home view.

use std::rc::Rc;

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::{Icon, Selectable as _, Sizable as _, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    App, AppContext as _, Context, Entity, ExternalPaths, FontWeight, InteractiveElement as _, IntoElement,
    ParentElement as _, Render, SharedString, StatefulInteractiveElement as _, Styled as _, Subscription, Window, div,
    px,
};
use kitchen_shell::{Registry, RemoteSpec, SettingsSection, Shell, ShellEvent, ShellSpec, WorkspaceSpec};

use crate::commands::{self, Ctx};
use crate::data::store::{AppEvent, Store, ViewRequest};
use crate::navigation::actions::{HELP, ToggleSidebar};
use crate::navigation::route::Workspace;
use crate::screens::analyze::AnalyzeView;
use crate::screens::explore::ExploreView;
use crate::screens::figure::FigureView;
use crate::screens::pipeline::kitchen_host::{LucemPipeline, follow_store};
use crate::screens::settings::{Section, SettingsView};
use crate::ui::theme::{self, color};
use kitchen_pipeline::PipelineWorkspace;

pub struct LucemApp {
    store: Entity<Store>,
    /// The frame: menus, search, status bar, Settings.
    pub shell: Entity<Shell>,
    /// Every command (menus, keys, search, agents).
    pub registry: Registry,
    pub explore: Entity<ExploreView>,
    pub pipeline: Entity<PipelineWorkspace>,
    pub analyze: Entity<AnalyzeView>,
    pub code: Entity<kitchen_editor::CodeWorkspace>,
    pub figure: Entity<FigureView>,
    op_hover_preview: Entity<crate::ui::op_gallery::OpHoverPreview>,
    last_toast_id: u64,
    toast_timer: Option<gpui_kit::Task<()>>,
    _subs: Vec<Subscription>,
}

impl LucemApp {
    /// Tells the frame what changed in the store: the workspace, the status line, the project.
    fn sync_shell(&self, e: &AppEvent, cx: &mut App) {
        let s = self.store.read(cx);
        let workspace = commands::workspace_id(s.workspace);
        // Notifications now appear as a toast connected to the bottom-bar Bell icon;
        // keep the bottom-left status strip quiet and uncluttered.
        let status: String = s.doc.active().map(|img| img.name.clone()).unwrap_or_default();
        let project: SharedString = if s.project_file.is_some() {
            s.doc.name.clone().into()
        } else {
            format!("{} · not saved", s.doc.name).into()
        };
        let workspace_changed = matches!(e, AppEvent::Workspace);
        self.shell.update(cx, |sh, cx| {
            if workspace_changed && sh.workspace_id() != workspace {
                sh.set_workspace(&workspace, cx);
            }
            if sh.status().as_ref() != status.as_str() {
                sh.set_status(status, cx);
            }
            sh.set_project(Some(project), cx);
        });
    }

    pub fn open_path(&mut self, path: std::path::PathBuf, cx: &mut Context<Self>) {
        self.store.update(cx, |s, cx| s.open(path, cx));
    }
}

/// Headless UI tests: the real app in a test window (layout, hit testing, no pixels).
#[cfg(test)]
mod tests;

mod sheets;
#[allow(unused_imports)]
pub use sheets::*;
mod setup;
#[allow(unused_imports)]
pub use setup::*;
mod render;
#[allow(unused_imports)]
pub use render::*;
