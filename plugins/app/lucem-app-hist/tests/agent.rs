//! Histology in the real app (headless): an agent runs a histology step and gets what it found
//! when its job ends, not `null` at once; the plugin's commands and panel are in the app.

use gpui_kit::{AppContext as _, TestAppContext};
use lucem_app_core::test_support::{frame, open, open_sample, wait_until};
use serde_json::Value;

fn register() {
    lucem_app_core::plugin::register(vec![std::sync::Arc::new(lucem_app_hist::HistPlugin)]);
}

#[gpui_kit::test]
fn an_agent_runs_a_histology_step_and_gets_its_result(cx: &mut TestAppContext) {
    register();
    let (window, store, app) = open(cx);
    open_sample(cx, window, &store);
    let registry = cx.update(|cx| app.read(cx).registry.clone());
    let run = |cx: &mut TestAppContext, id: &str, args: Value| {
        cx.update_window(window, |_, window, cx| registry.run(id, args, window, cx)).unwrap()
    };

    // The GPU starts on first use: until then a step says so (an agent runs it again)
    let early = run(cx, "hist.find_tissue", Value::Null);
    if let Err(why) = &early {
        assert!(why.contains("device"), "it says why: {why}");
    }
    cx.update(|cx| store.update(cx, |s, cx| s.ensure_device(cx)));
    wait_until(cx, window, "the device", |cx| cx.update(|cx| store.read(cx).device.is_some()));
    let started = run(cx, "hist.find_tissue", Value::Null).expect("the step starts");
    let job = kitchen_shell::jobs::job_of(&started).expect("it returns its job");
    wait_until(cx, window, "the tissue job", |_| !kitchen_shell::jobs::is_running(job));
    frame(cx, window);
    let outcome = kitchen_shell::jobs::outcome(job).expect("an outcome");
    let found = outcome.expect("the step succeeds");
    assert!(found["summary"].is_string(), "a summary: {found}");
    assert!(found["steps"].is_array());
    // The step is in the session (History's list)
    let steps = cx.update(|cx| lucem_app_core::plugin::plugins().iter().flat_map(|p| p.steps(store.read(cx))).count());
    assert!(steps >= 1);
}
