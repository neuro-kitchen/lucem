//! What a domain plugin adds to the app's view-models (histology: `lucem-app-hist`). The app
//! shows any image, its shapes, its pipelines and the objects found in it, by their type; a
//! plugin brings a domain's state and steps, as dsp-kitchen's synapse plugin does. What it draws
//! (its commands, menus, panel) is the views' `ViewPlugin`.
//!
//! | Extension | The app asks | e.g. histology |
//! |---|---|---|
//! | [`AppPlugin::state`] | its state in the store, fresh for each project | stains, classifiers, the session |
//! | [`AppPlugin::opened`], [`AppPlugin::saved`] | read or write its part of a project folder | `histology/settings.json`, `session.json` |
//! | [`AppPlugin::steps`] | the analysis steps it recorded (History) | the session's steps |
//!
//! Plugins are compiled in (Rust has no stable plugin ABI): the binaries register the ones they
//! are built with ([`register`]) before the app starts. The app never depends on one.

use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use gpui_kit::Context;

use crate::data::store::Store;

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

/// A domain plugin's view-model side. Every method has a default: a plugin implements what it
/// adds.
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

    /// The analysis steps it recorded, oldest first (History's session).
    fn steps(&self, _store: &Store) -> Vec<Step> {
        Vec::new()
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
