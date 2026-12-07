//! The home view (no image yet): open an image, an OME-Zarr container or a project; recent
//! files; samples (generated, and what is in the workspace's data folder: neuro-kitchen's `datasets/` beside it, else `.data/`).

use std::path::PathBuf;

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::{Icon, Sizable as _, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    App, Entity, FontWeight, InteractiveElement as _, IntoElement, ParentElement as _, SharedString,
    StatefulInteractiveElement as _, Styled as _, Window, div, img, px,
};
use lucem::io::{PhantomKind, discover_workspace_data_paths};

use crate::data::store::{Store, display_name, sample_name};
use crate::ui::theme::{self, color};

/// The home view. `open_file` and `open_project` open the dialogs.
pub fn home(
    store: &Entity<Store>,
    open_file: impl Fn(&mut Window, &mut App) + 'static,
    open_project: impl Fn(&mut Window, &mut App) + 'static,
    cx: &App,
) -> impl IntoElement {
    let s = store.read(cx);
    let recent = s.prefs.recent.clone();
    let opening = s.opening.clone();
    let data: Vec<PathBuf> = std::env::current_dir().map(|d| discover_workspace_data_paths(&d)).unwrap_or_default();
    let entry = |id: SharedString, icon: IconName, label: String, sub: String, path: PathBuf| {
        let store = store.clone();
        h_flex()
            .id(id)
            .w_full()
            .h(px(36.))
            .px(px(theme::SM))
            .gap(px(theme::SM))
            .rounded(px(5.))
            .cursor_pointer()
            .hover(|d| d.bg(color::control()))
            .child(Icon::new(icon).small().text_color(color::text_muted()))
            .child(div().flex_none().max_w(px(260.)).truncate().text_sm().child(label))
            .child(div().flex_1().min_w_0().truncate().text_xs().text_color(color::text_muted()).child(sub))
            .on_click(move |_, _, cx| store.update(cx, |s, cx| s.open(path.clone(), cx)))
    };
    let column = |title: &'static str| {
        v_flex().w(px(440.)).gap(px(2.)).child(
            div()
                .pb(px(theme::XS))
                .text_xs()
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(color::text_muted())
                .child(title.to_uppercase()),
        )
    };

    let mut recent_col = column("Recent");
    if recent.is_empty() {
        recent_col =
            recent_col.child(div().px(px(theme::SM)).text_sm().text_color(color::text_muted()).child("Nothing yet."));
    }
    for (i, p) in recent.iter().take(8).enumerate() {
        let is_project = p.to_string_lossy().ends_with(".lucem.json") || p.to_string_lossy().ends_with(".lumen.json");
        let label = if is_project { p.parent().map_or_else(|| display_name(p), display_name) } else { display_name(p) };
        let sub = p.parent().map(crate::domain::paths::short_path).unwrap_or_default();
        recent_col = recent_col.child(entry(
            SharedString::from(format!("recent-{i}")),
            if is_project { IconName::FolderOpen } else { IconName::Image },
            label,
            sub,
            p.clone(),
        ));
    }
    let mut samples = column("Samples");
    for (i, p) in data.iter().enumerate() {
        samples = samples.child(entry(
            SharedString::from(format!("data-{i}")),
            IconName::Microscope,
            display_name(p),
            "workspace datasets".into(),
            p.clone(),
        ));
    }
    samples = samples.child(entry(
        SharedString::from("sample-volume"),
        IconName::Box,
        "Sample volume".to_string(),
        "generated 256 × 256 × 128, two channels".into(),
        PathBuf::from("sample:volume"),
    ));
    for k in PhantomKind::ALL {
        let path = PathBuf::from(format!("sample:{}", sample_name(*k)));
        samples = samples.child(entry(
            SharedString::from(format!("sample-{}", sample_name(*k))),
            IconName::Sparkles,
            k.title().to_string(),
            "generated 2048 × 2048".into(),
            path,
        ));
    }

    v_flex()
        .id("home")
        .size_full()
        .items_center()
        .justify_center()
        .gap(px(theme::XL))
        .bg(color::canvas())
        .child(
            v_flex()
                .items_center()
                .gap(px(theme::SM))
                .child(img(crate::ui::assets::logo_path()).size(px(64.)).rounded(px(14.)))
                .child(div().font_family(crate::ui::assets::BRAND_FONT).text_size(px(34.)).child("Lucem"))
                .child(
                    div().text_sm().text_color(color::text_muted()).child(
                        "GPU workstation for histology and radiology: open an image, annotate, build pipelines.",
                    ),
                ),
        )
        .child(
            h_flex()
                .gap(px(theme::SM))
                .child(
                    Button::new("home-open")
                        .primary()
                        .icon(IconName::File)
                        .label(if crate::platform::LOCAL_FILES { "Open image…" } else { "Open image file…" })
                        .tooltip("Open a single image file (TIFF, PNG, JPEG)")
                        .on_click(move |_, w, cx| open_file(w, cx)),
                )
                .child(
                    Button::new("home-project")
                        .outline()
                        .icon(IconName::FolderOpen)
                        .label("Open OME-Zarr / folder…")
                        .tooltip("Open an OME-Zarr folder or Lucem project directory")
                        .on_click(move |_, w, cx| open_project(w, cx)),
                ),
        )
        .child(
            h_flex()
                .gap(px(theme::SM))
                .px(px(theme::SM))
                .py(px(6.))
                .rounded(px(999.))
                .border_1()
                .border_color(color::border())
                .bg(color::panel())
                .items_center()
                .child(div().pl(px(6.)).text_xs().text_color(color::text_muted()).child("60s guided walkthrough:"))
                .child({
                    let st = store.clone();
                    let done = s.prefs.walkthrough_done;
                    let b = Button::new("home-walkthrough-2d")
                        .xsmall()
                        .icon(IconName::Sparkles)
                        .label("2D fluorescence")
                        .tooltip("Denoise, segment & inspect a 2D fluorescence sample")
                        .on_click(move |_, _, cx| {
                            st.update(cx, |s, cx| s.start_walkthrough(crate::data::store::WalkthroughKind::TwoD, cx))
                        });
                    if done { b.ghost() } else { b.outline() }
                })
                .child({
                    let st = store.clone();
                    let done = s.prefs.walkthrough_done;
                    let b = Button::new("home-walkthrough-3d")
                        .xsmall()
                        .icon(IconName::Box)
                        .label("3D volume")
                        .tooltip("Explore a 3D light-sheet sample with 3D Volume View & Clip")
                        .on_click(move |_, _, cx| {
                            st.update(cx, |s, cx| s.start_walkthrough(crate::data::store::WalkthroughKind::ThreeD, cx))
                        });
                    if done { b.ghost() } else { b.outline() }
                }),
        )
        .when(!opening.is_empty(), |d| {
            d.child(div().text_sm().text_color(color::warning()).child(format!("Opening {}…", opening.join(", "))))
        })
        .child(h_flex().items_start().gap(px(theme::XL)).child(recent_col).child(samples))
        .child(
            div()
                .text_xs()
                .text_color(color::text_muted())
                .child("Drop a file or folder anywhere · Ctrl+K searches every action · F1 lists the keys"),
        )
        .child(Icon::new(IconName::Microscope).xsmall().text_color(color::canvas()))
}
