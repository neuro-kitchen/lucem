//! What a domain plugin draws in the app (histology: `lucem-app-hist`): its commands, its menus,
//! its tab in the Pipeline workspace and its panel on Explore's rail. Its state and steps are
//! the view-models' `AppPlugin` ([`lucem_app_viewmodels::plugin`]).
//!
//! | Extension | The app asks | e.g. histology |
//! |---|---|---|
//! | [`ViewPlugin::commands`], [`ViewPlugin::providers`] | its commands (menus, keys, search, agents) | `hist.find_cells` |
//! | [`ViewPlugin::menu_items`], [`ViewPlugin::menus`] | what it adds to a menu, and its own menus | Analyze's Find, the Classify menu |
//! | [`ViewPlugin::pipeline_tabs`] | its tab in the Pipeline workspace's menu bar | Histology |
//! | [`ViewPlugin::panel`], [`ViewPlugin::panel_body`] | its panel on Explore's rail | Histology |
//!
//! A plugin registers both sides before the app starts: its views ([`register`]) and its state
//! and steps ([`register_app`]).

use std::sync::{Arc, OnceLock};

use gpui_kit::assets::IconName;
use gpui_kit::{AnyElement, App, Entity};
use kitchen_shell::{CommandSpec, MenuItem, MenuSpec, Registry};

use crate::data::store::Store;

pub use lucem_app_viewmodels::plugin::{AppPlugin, PluginState, Step, plugins, register as register_app};

/// A domain plugin tab contributed to the Pipeline menu bar (placed right after `Process`).
#[derive(Debug, Clone, Copy)]
pub struct PluginTab {
    pub id: &'static str,
    pub title: &'static str,
    pub provider: &'static str,
}

/// A panel a plugin puts on Explore's rail.
#[derive(Debug, Clone, Copy)]
pub struct PanelSpec {
    /// Its key in the preferences (`histology`).
    pub key: &'static str,
    pub title: &'static str,
    pub icon: IconName,
}

/// A domain plugin's view side. Every method has a default: a plugin implements what it adds.
pub trait ViewPlugin: Send + Sync + 'static {
    /// Its commands.
    fn commands(&self, _store: &Entity<Store>) -> Vec<CommandSpec> {
        Vec::new()
    }

    /// The lists its menus take from the project (`MenuItem::provided`).
    fn providers(&self, _registry: &Registry, _store: &Entity<Store>) {}

    /// What it adds at the top of the app's menu `title` (`Analyze`, `Measure`, `File`).
    fn menu_items(&self, _title: &str) -> Vec<MenuItem> {
        Vec::new()
    }

    /// Its own menus, after Analyze.
    fn menus(&self) -> Vec<MenuSpec> {
        Vec::new()
    }

    /// Its tabs in the Pipeline workspace's menu bar.
    fn pipeline_tabs(&self) -> Vec<PluginTab> {
        Vec::new()
    }

    /// Its panel on Explore's rail.
    fn panel(&self) -> Option<PanelSpec> {
        None
    }

    /// The body of its panel.
    fn panel_body(&self, _store: &Entity<Store>, _cx: &App) -> Option<AnyElement> {
        None
    }
}

static VIEWS: OnceLock<Vec<Arc<dyn ViewPlugin>>> = OnceLock::new();

/// Registers the plugins' views the app is built with (once, before it starts).
pub fn register(views: Vec<Arc<dyn ViewPlugin>>) {
    if VIEWS.set(views).is_err() {
        tracing::warn!("plugin views are registered once");
    }
}

/// The registered plugins' views.
pub fn views() -> &'static [Arc<dyn ViewPlugin>] {
    VIEWS.get().map_or(&[], Vec::as_slice)
}

/// The first plugin with a panel on Explore's rail, and the panel.
pub fn panel() -> Option<(&'static Arc<dyn ViewPlugin>, PanelSpec)> {
    views().iter().find_map(|p| p.panel().map(|s| (p, s)))
}
