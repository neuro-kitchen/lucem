//! `lucem-app-hist`: histology in the lucem app, as a plugin. The app's core shows images,
//! shapes, pipelines and the objects found in them; this plugin brings the histology workflow on
//! top: the stains, finding tissue and cells, classifiers, intensity scores, pixel classes,
//! superpixels, density maps and export (the `lucem-hist` family, run as `lucem-histology`'s
//! steps), its Histology panel, its commands and menus.
//!
//! - [`state`]: the workflow's state in the store and the steps on it ([`state::HistStore`]).
//! - [`panel`]: the Histology panel (slide, recipes, readout).
//! - [`commands`]: `hist.*` commands, their menus and the Pipeline workspace's Histology tab.
//!
//! The `lucem-app` binary registers [`HistPlugin`] (its state as an `AppPlugin`, its screens as a
//! `ViewPlugin`) before the app starts.

pub mod commands;
pub mod panel;
pub mod state;

use gpui_kit::assets::IconName;
use gpui_kit::{AnyElement, App, Context, Entity};
use kitchen_shell::{CommandSpec, MenuItem, MenuSpec, Registry};
use lucem_app_api::data::store::Store;
use lucem_app_api::plugin::PluginTab;
use lucem_app_api::plugin::{AppPlugin, PanelSpec, PluginState, Step, ViewPlugin};

use crate::state::{HistSlot as _, HistState, HistStore as _};

/// Registers histology into the app: its state and steps with the view-models, its commands,
/// menus and panel with the views. Once, before the app starts.
pub fn register() {
    let plugin = std::sync::Arc::new(HistPlugin);
    lucem_app_api::plugin::register_app(vec![plugin.clone()]);
    lucem_app_api::plugin::register(vec![plugin]);
}

/// Histology, registered into the app.
#[derive(Default)]
pub struct HistPlugin;

impl AppPlugin for HistPlugin {
    fn id(&self) -> &'static str {
        "hist"
    }

    fn name(&self) -> &'static str {
        "Histology"
    }

    fn state(&self, slots: &mut PluginState) {
        slots.insert(HistState::default());
    }

    fn opened(&self, store: &mut Store, cx: &mut Context<Store>) {
        store.hist_load(cx);
    }

    fn saved(&self, store: &mut Store, cx: &mut Context<Store>) {
        store.hist_persist_all(cx);
    }

    fn steps(&self, store: &Store) -> Vec<Step> {
        store
            .plugins
            .hist()
            .session
            .steps
            .iter()
            .map(|s| Step { title: s.action.title().to_string(), image: s.image.clone(), at: s.at })
            .collect()
    }
}

impl ViewPlugin for HistPlugin {
    fn commands(&self, store: &Entity<Store>) -> Vec<CommandSpec> {
        commands::commands(store)
    }

    fn providers(&self, registry: &Registry, store: &Entity<Store>) {
        commands::providers(registry, store);
    }

    fn menu_items(&self, title: &str) -> Vec<MenuItem> {
        commands::menu_items(title)
    }

    fn menus(&self) -> Vec<MenuSpec> {
        commands::menus()
    }

    fn pipeline_tabs(&self) -> Vec<PluginTab> {
        vec![PluginTab { id: "histology", title: "Histology", provider: "pipeline.histology" }]
    }

    fn panel(&self) -> Option<PanelSpec> {
        Some(PanelSpec { key: "histology", title: "Histology", icon: IconName::Microscope })
    }

    fn panel_body(&self, store: &Entity<Store>, cx: &App) -> Option<AnyElement> {
        Some(panel::panel(store, cx))
    }
}
