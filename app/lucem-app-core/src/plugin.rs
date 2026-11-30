//! What a domain plugin adds to the core app (histology: `lucem-app-hist`). The core shows any
//! image, its shapes, its pipelines and the objects found in it, by their type; a plugin brings
//! a domain's steps and screens, as dsp-kitchen's synapse plugin does:
//!
//! | Extension | The core asks | e.g. histology |
//! |---|---|---|
//! | [`AppPlugin::state`] | its state in the store, fresh for each project | stains, classifiers, the session |
//! | [`AppPlugin::opened`], [`AppPlugin::saved`] | read or write its part of a project folder | `histology/settings.json`, `session.json` |
//! | [`AppPlugin::commands`], [`AppPlugin::providers`] | its commands (menus, keys, search, agents) | `hist.find_cells` |
//! | [`AppPlugin::menu_items`], [`AppPlugin::menus`] | what it adds to a menu, and its own menus | Analyze's Find, the Classify menu |
//! | [`AppPlugin::pipeline_tabs`] | its tab in the Pipeline workspace's menu bar | Histology |
//! | [`AppPlugin::panel`], [`AppPlugin::panel_body`] | its panel on Explore's rail | Histology |
//! | [`AppPlugin::steps`] | the analysis steps it recorded (History) | the session's steps |
//!
//! Plugins are compiled in (Rust has no stable plugin ABI): the `lucem-app` binary registers the
//! ones it is built with ([`register`]) before the app starts. The core never depends on one.

use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use gpui_kit::assets::IconName;
use gpui_kit::{AnyElement, App, Context, Entity};
use kitchen_shell::{CommandSpec, MenuItem, MenuSpec, Registry};

use crate::data::store::Store;
use crate::screens::pipeline::catalog::PluginTab;

/// The plugins' state in the store, one value per type (each plugin downcasts its own).
#[derive(Default)]
pub struct PluginState(HashMap<TypeId, Box<dyn Any>>);

impl PluginState {
    /// A fresh state from every registered plugin.
    pub fn new() -> Self {
        let mut s = PluginState::default();
        for p in plugins() {
            p.state(&mut s);
        }
        s
    }

    /// Puts `value` in (replacing one of its type).
    pub fn insert<T: Any>(&mut self, value: T) {
        self.0.insert(TypeId::of::<T>(), Box::new(value));
    }

    /// The value of type `T`.
    pub fn get<T: Any>(&self) -> Option<&T> {
        self.0.get(&TypeId::of::<T>()).and_then(|b| b.downcast_ref())
    }

    /// The value of type `T`, to change.
    pub fn get_mut<T: Any>(&mut self) -> Option<&mut T> {
        self.0.get_mut(&TypeId::of::<T>()).and_then(|b| b.downcast_mut())
    }
}

/// An analysis step a plugin recorded (History's session list).
#[derive(Debug, Clone)]
pub struct Step {
    pub title: String,
    /// The image it ran on.
    pub image: String,
    /// Seconds since 1970.
    pub at: u64,
}

/// A panel a plugin puts on Explore's rail.
#[derive(Debug, Clone, Copy)]
pub struct PanelSpec {
    /// Its key in the preferences (`histology`).
    pub key: &'static str,
    pub title: &'static str,
    pub icon: IconName,
}

/// A domain plugin. Every method has a default: a plugin implements what it adds.
pub trait AppPlugin: Send + Sync + 'static {
    /// Its id (`hist`), in logs.
    fn id(&self) -> &'static str;
    fn name(&self) -> &'static str;

    /// Puts its state in `slots` (when the app starts and when a project closes).
    fn state(&self, _slots: &mut PluginState) {}

    /// The project opened: read its part of the project folder.
    fn opened(&self, _store: &mut Store, _cx: &mut Context<Store>) {}

    /// The project was saved somewhere new: write its part there.
    fn saved(&self, _store: &mut Store, _cx: &mut Context<Store>) {}

    /// Its commands.
    fn commands(&self, _store: &Entity<Store>) -> Vec<CommandSpec> {
        Vec::new()
    }

    /// The lists its menus take from the project (`MenuItem::provided`).
    fn providers(&self, _registry: &Registry, _store: &Entity<Store>) {}

    /// What it adds at the top of the app's menu `title` (`Analyze`).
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

    /// The analysis steps it recorded, oldest first (History's session).
    fn steps(&self, _store: &Store) -> Vec<Step> {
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

static PLUGINS: OnceLock<Vec<Arc<dyn AppPlugin>>> = OnceLock::new();

/// Registers the plugins the app is built with (once, before it starts).
pub fn register(plugins: Vec<Arc<dyn AppPlugin>>) {
    if PLUGINS.set(plugins).is_err() {
        tracing::warn!("plugins are registered once");
    }
}

/// The registered plugins (none when [`register`] was not called: tests, a core-only build).
pub fn plugins() -> &'static [Arc<dyn AppPlugin>] {
    PLUGINS.get().map_or(&[], Vec::as_slice)
}

/// The first plugin with a panel on Explore's rail, and the panel.
pub fn panel() -> Option<(&'static Arc<dyn AppPlugin>, PanelSpec)> {
    plugins().iter().find_map(|p| p.panel().map(|s| (p, s)))
}
