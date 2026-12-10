//! Training the pixel classifier and classing regions with it.

#[allow(unused_imports)]
use super::*;

/// The body of `Store::hist_train_pixels` (the trait method calls it).
pub(super) fn train_pixels(store: &mut Store, cx: &mut Context<Store>) {
    let Some(image) = store.doc.active_image.clone() else { return };
    let training: Vec<Annotation> = store
        .doc
        .annotations_of(&image)
        .filter(|a| {
            matches!(a.shape, Shape::Stroke { erase: true, .. })
                || (!NOT_TRAINING.contains(&a.class.as_str())
                    && (a.shape.is_region() || matches!(a.shape, Shape::Stroke { erase: false, .. })))
        })
        .cloned()
        .collect();
    let classes: Vec<String> = training
        .iter()
        .filter(|a| !matches!(a.shape, Shape::Stroke { erase: true, .. }))
        .map(|a| a.class.clone())
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    if classes.len() < 2 {
        return store.hist_report(
            false,
            "Draw regions or brush strokes of at least two classes (Tumor, Stroma, …) to train a pixel classifier",
            cx,
        );
    }
    let selected: Vec<Annotation> = store
        .doc
        .annotations_of(&image)
        .filter(|a| store.sel.shapes.contains(&a.id) && a.shape.is_region() && !classes.contains(&a.class))
        .cloned()
        .collect();
    let target_um = store.plugins.hist_mut().pixel_um;
    let z = training.iter().find_map(|a| a.z).unwrap_or(0);
    let Some((_image, p, device, job)) = store.hist_job("Training the pixel classifier", cx) else { return };
    let task = cx.background_spawn(async move {
        let _job = job;
        let um = p.pixel_size_um.unwrap_or(1.0);
        let train_b = union_bounds(training.iter().map(|a| a.shape.outline())).ok_or("nothing to train on")?;
        let level =
            lucem_histology::engine::level_for(&p, um, target_um, train_b.2 - train_b.0, train_b.3 - train_b.1, 4096.0);
        let (channels, [x, y, w, h], ds) =
            lucem_histology::engine::read_channels(&p, level, z, train_b).map_err(|e| e.to_string())?;
        let refs: Vec<(String, &[f32])> = channels.iter().map(|(n, v)| (n.clone(), v.as_slice())).collect();
        let mut labels = vec![0u8; w * h];
        for (k, class) in classes.iter().enumerate() {
            let list: Vec<&Annotation> = training
                .iter()
                .filter(|a| &a.class == class || matches!(a.shape, Shape::Stroke { erase: true, .. }))
                .collect();
            let m = lucem_app_api::domain::annotation::rasterize(&list, Some(class), x, y, w, h, ds);
            for (l, v) in labels.iter_mut().zip(m) {
                if v != 0 {
                    *l = k as u8 + 1;
                }
            }
        }
        let c = lucem_hist::pixel::train(
            &device.client,
            &refs,
            w,
            h,
            &labels,
            &classes,
            &lucem_hist::pixel::PixelTraining::default(),
        )
        .map_err(|e| e.to_string())?;
        // Where it classes: the selected regions, else where it was trained
        let within = if selected.is_empty() {
            Within::Regions {
                outlines: vec![vec![
                    [train_b.0, train_b.1],
                    [train_b.2, train_b.1],
                    [train_b.2, train_b.3],
                    [train_b.0, train_b.3],
                ]],
            }
        } else {
            Within::Regions { outlines: selected.iter().map(|a| a.shape.outline()).collect() }
        };
        Ok::<_, String>((c, within))
    });
    cx.spawn(async move |this, cx| {
        let r = task.await;
        let _ = this.update(cx, |s, cx| match r {
            Ok((classifier, within)) => s.hist_run(
                vec![Action::PixelClasses { classifier, pixel_um: target_um, within }],
                "Classing pixels",
                cx,
            ),
            Err(e) => s.hist_report(false, format!("Pixel classifier: {e}"), cx),
        });
    })
    .detach();
}
