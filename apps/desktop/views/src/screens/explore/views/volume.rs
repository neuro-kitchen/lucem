//! The 3D view: a volume rendered on the device (or the CPU), moving and resting quality.

#[allow(unused_imports)]
use super::*;

// ----------------------------------------------------------------------------
// 3D: the volume
// ----------------------------------------------------------------------------

/// What lives on the device for the 3D view: the image's channels at one level, and the
/// annotation classes rasterized at that level (only the last of each is kept).
/// `(image, level)` → every channel, stacked.
pub(super) type ImageVolume = ((String, usize), Arc<DeviceArray<f32>>);
/// `(image, level, annotations revision)` → every class with annotations, and their colours.
pub(super) type LabelVolume = ((String, usize, u64), Option<Arc<DeviceArray<f32>>>, Vec<[u8; 3]>);

/// `(image, level)` → host-side channels stacked for CPU fallback rendering (WASM / no GPU).
pub(super) type HostImageVolume = ((String, usize), Arc<Vec<f32>>);
/// `(image, level, annotations revision)` → host-side rasterized labels and their colours.
pub(super) type HostLabelVolume = ((String, usize, u64), Option<Arc<Vec<f32>>>, Vec<[u8; 3]>);

#[derive(Default)]
pub(super) struct DeviceVolumes {
    pub(super) image: Option<ImageVolume>,
    pub(super) labels: Option<LabelVolume>,
    pub(super) host_image: Option<HostImageVolume>,
    pub(super) host_labels: Option<HostLabelVolume>,
    /// The device they live on (the store's device generation).
    pub(super) generation: u64,
}

/// A rendered frame and how it was made (to draw the outline and the cursor over it).
pub(super) struct Frame {
    pub(super) image: Arc<RenderImage>,
    pub(super) camera: OrbitCamera,
    pub(super) size: (usize, usize),
    pub(super) dims: [usize; 3],
    pub(super) spacing: [f32; 3],
}

/// Timing of the last frame: voxels a side, device (render and read back), whole frame (ms).
#[derive(Clone, Copy)]
pub(super) struct Timing {
    pub(super) side: usize,
    pub(super) device_ms: f64,
    pub(super) total_ms: f64,
}

/// The volume rendered, turned by dragging and zoomed by the wheel.
pub struct VolumeView {
    pub(super) store: Entity<Store>,
    pub(super) camera: OrbitCamera,
    pub(super) mode: VolumeMode,
    /// Six-sided clipping planes (normalized `0..=1` per axis).
    pub(super) clip: VolumeClip,
    /// Whether the X/Y/Z clipping strip is expanded.
    pub(super) show_clip: bool,
    /// High-resolution resting cap (`512` vs `256` voxels a side) for cleared-tissue volumes.
    pub(super) high_res: bool,
    /// Annotation classes rendered as channels.
    pub(super) show_labels: bool,
    pub(super) volumes: Arc<Mutex<DeviceVolumes>>,
    pub(super) frame: Option<Frame>,
    pub(super) drops: Vec<Arc<RenderImage>>,
    pub(super) bounds: Rc<Cell<Bounds<Pixels>>>,
    pub(super) drag: Option<(f32, f32, OrbitCamera, bool)>,
    pub(super) busy: bool,
    /// A frame to make when the current one is done (`true`: a fast one).
    pub(super) queued: Option<bool>,
    pub(super) rendered_key: String,
    pub(super) settle: Option<Task<()>>,
    pub(super) last: Option<Timing>,
    pub(super) error: Option<String>,
    pub(super) _subs: Vec<Subscription>,
}

impl VolumeView {
    pub fn new(store: Entity<Store>, cx: &mut Context<Self>) -> Self {
        let subs = vec![cx.subscribe(&store, |_, _, _: &AppEvent, cx| cx.notify())];
        Self {
            store,
            camera: OrbitCamera::default(),
            mode: VolumeMode::MaximumIntensity,
            clip: VolumeClip::FULL,
            show_clip: false,
            high_res: false,
            show_labels: true,
            volumes: Arc::new(Mutex::new(DeviceVolumes::default())),
            frame: None,
            drops: Vec::new(),
            bounds: Rc::new(Cell::new(Bounds::default())),
            drag: None,
            busy: false,
            queued: None,
            rendered_key: String::new(),
            settle: None,
            last: None,
            error: None,
            _subs: subs,
        }
    }

    /// A fast frame now, a sharp one once the view has rested.
    pub(super) fn moved(&mut self, cx: &mut Context<Self>) {
        self.request(true, cx);
        self.settle = Some(cx.spawn(async move |this, cx| {
            cx.background_executor().timer(Duration::from_millis(220)).await;
            let _ = this.update(cx, |v, cx| v.request(false, cx));
        }));
    }

    pub(super) fn request(&mut self, fast: bool, cx: &mut Context<Self>) {
        if self.busy {
            // A sharp frame asked for while busy is never downgraded by a fast one
            self.queued = Some(fast && self.queued != Some(false));
            return;
        }
        let s = self.store.read(cx);
        let device = s.device.clone();
        let Some(py) = s.active_pyramid().cloned() else { return };
        let Some(id) = s.doc.active_image.clone() else { return };
        if !py.is_volume() {
            return;
        }
        let displays = displays_of(s);
        let (anns, classes) = if self.show_labels { annotations_of(s) } else { (Vec::new(), Vec::new()) };
        let rev = if self.show_labels { s.annotations_rev } else { u64::MAX };
        let size = self.bounds.get().size;
        let (bw, bh) = (size.width.as_f32() as usize, size.height.as_f32() as usize);
        if bw < 16 || bh < 16 {
            return;
        }
        let generation = s.device_generation;
        if device.is_none() {
            #[cfg(not(target_family = "wasm"))]
            self.store.update(cx, |s, cx| s.ensure_device(cx));
        }
        let (vol_cap, img_cap) = if device.is_some() {
            let rest_cap = if self.high_res { VOLUME_RESTING_HI } else { VOLUME_RESTING };
            (if fast { VOLUME_MOVING } else { rest_cap }, if fast { IMAGE_MOVING } else { IMAGE_RESTING })
        } else {
            (
                if fast { VOLUME_CPU_MOVING } else { VOLUME_CPU_RESTING },
                if fast { IMAGE_CPU_MOVING } else { IMAGE_CPU_RESTING },
            )
        };
        let level = level_under(&py, vol_cap);
        let l = py.levels[level].clone();
        let side = l.width.max(l.height).max(l.depth);
        // No more than 2 image px per voxel: finer only costs time
        let longest = if fast { img_cap } else { (2 * side).clamp(160, img_cap) };
        let scale = (longest as f32 / bw.max(bh) as f32).min(1.0);
        let (iw, ih) = (((bw as f32 * scale) as usize).max(2), ((bh as f32 * scale) as usize).max(2));
        let (camera, clip, mode, volumes) = (self.camera, self.clip, self.mode, self.volumes.clone());
        let quality = if fast { VolumeQuality::Fast } else { VolumeQuality::Fine };
        self.busy = true;
        let work = cx.background_spawn(async move {
            let t0 = Instant::now();
            let (px_um, dz_um) = (
                py.pixel_size_um.unwrap_or(1.0) * l.downsample,
                py.z_spacing_um.or(py.pixel_size_um).unwrap_or(1.0) * l.z_downsample,
            );
            let spacing = [dz_um as f32, px_um as f32, px_um as f32];
            let dims = [l.depth, l.height, l.width];
            let err = |e: &dyn std::fmt::Display| e.to_string();
            let image_key = (id.clone(), level);
            let labels_key = (id.clone(), level, rev);
            let (pixels, device_ms) = if let Some(device) = device {
                let client = &device.client;
                // Volumes uploaded to a device used before a switch are not on this one
                {
                    let mut v = crate::platform::lock(&volumes);
                    if v.generation != generation {
                        v.image = None;
                        v.labels = None;
                        v.generation = generation;
                    }
                }
                let cached = crate::platform::lock(&volumes)
                    .image
                    .as_ref()
                    .filter(|(k, _)| *k == image_key)
                    .map(|(_, v)| v.clone());
                let volume = match cached {
                    Some(v) => v,
                    None => {
                        let mut values = Vec::new();
                        for c in 0..displays.len() {
                            values.extend(py.read_block(level, c, [0, 0, 0], dims).map_err(|e| err(&e))?);
                        }
                        let v = Arc::new(
                            DeviceArray::from_host(
                                client,
                                Shape::new([displays.len() * dims[0], dims[1], dims[2]]),
                                values,
                            )
                            .map_err(|e| err(&e))?,
                        );
                        crate::platform::lock(&volumes).image = Some((image_key, v.clone()));
                        v
                    }
                };
                // The annotation classes, rasterized again when the annotations change
                let cached = crate::platform::lock(&volumes)
                    .labels
                    .as_ref()
                    .filter(|(k, _, _)| *k == labels_key)
                    .map(|(_, v, c)| (v.clone(), c.clone()));
                let (labels, label_colors) = match cached {
                    Some(l) => l,
                    None => {
                        let (values, colors) = volume_labels(&anns, &classes, &l);
                        let v = if colors.is_empty() {
                            None
                        } else {
                            Some(Arc::new(
                                DeviceArray::from_host(
                                    client,
                                    Shape::new([colors.len() * dims[0], dims[1], dims[2]]),
                                    values,
                                )
                                .map_err(|e| err(&e))?,
                            ))
                        };
                        crate::platform::lock(&volumes).labels = Some((labels_key, v.clone(), colors.clone()));
                        (v, colors)
                    }
                };
                let mut channels: Vec<VolumeChannel> = displays
                    .iter()
                    .map(|d| VolumeChannel {
                        visible: d.visible,
                        window: (d.min, d.max),
                        color: d.color,
                        gamma: d.gamma,
                    })
                    .collect();
                if labels.is_some() {
                    channels.extend(label_colors.iter().map(|c| VolumeChannel {
                        visible: true,
                        window: (0.0, 1.0),
                        color: [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0],
                        gamma: 1.0,
                    }));
                }
                if !channels.iter().any(|c| c.visible) {
                    return Err("No channel is visible".to_string());
                }
                let t_device = Instant::now();
                let out = render_volume_rgba_clipped(
                    client,
                    &volume,
                    labels.as_deref(),
                    dims,
                    spacing,
                    camera,
                    clip,
                    (iw, ih),
                    &channels,
                    mode,
                    quality,
                )?;
                let pixels = out.to_host(client);
                (pixels, t_device.elapsed().as_secs_f64() * 1000.0)
            } else {
                // Pure-CPU software ray-marcher fallback (browser / no local GPU).
                let cached = crate::platform::lock(&volumes)
                    .host_image
                    .as_ref()
                    .filter(|(k, _)| *k == image_key)
                    .map(|(_, v)| v.clone());
                let volume = match cached {
                    Some(v) => v,
                    None => {
                        let mut values = Vec::new();
                        for c in 0..displays.len() {
                            values.extend(py.read_block(level, c, [0, 0, 0], dims).map_err(|e| err(&e))?);
                        }
                        let v = Arc::new(values);
                        crate::platform::lock(&volumes).host_image = Some((image_key, v.clone()));
                        v
                    }
                };
                let cached = crate::platform::lock(&volumes)
                    .host_labels
                    .as_ref()
                    .filter(|(k, _, _)| *k == labels_key)
                    .map(|(_, v, c)| (v.clone(), c.clone()));
                let (labels, label_colors) = match cached {
                    Some(l) => l,
                    None => {
                        let (values, colors) = volume_labels(&anns, &classes, &l);
                        let v = if colors.is_empty() { None } else { Some(Arc::new(values)) };
                        crate::platform::lock(&volumes).host_labels = Some((labels_key, v.clone(), colors.clone()));
                        (v, colors)
                    }
                };
                let mut channels: Vec<VolumeChannel> = displays
                    .iter()
                    .map(|d| VolumeChannel {
                        visible: d.visible,
                        window: (d.min, d.max),
                        color: d.color,
                        gamma: d.gamma,
                    })
                    .collect();
                if labels.is_some() {
                    channels.extend(label_colors.iter().map(|c| VolumeChannel {
                        visible: true,
                        window: (0.0, 1.0),
                        color: [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0],
                        gamma: 1.0,
                    }));
                }
                if !channels.iter().any(|c| c.visible) {
                    return Err("No channel is visible".to_string());
                }
                let t_cpu = Instant::now();
                let pixels = render_volume_rgba_cpu(
                    &volume,
                    labels.as_deref().map(|v| v.as_slice()),
                    dims,
                    spacing,
                    camera,
                    clip,
                    (iw, ih),
                    &channels,
                    mode,
                    quality,
                )?;
                (pixels, t_cpu.elapsed().as_secs_f64() * 1000.0)
            };
            let image = bgra_image(iw, ih, unpack_bgra(&pixels));
            let frame = Frame { image, camera, size: (iw, ih), dims, spacing };
            Ok::<_, String>((frame, Timing { side, device_ms, total_ms: t0.elapsed().as_secs_f64() * 1000.0 }))
        });
        cx.spawn(async move |this, cx| {
            let done = work.await;
            let _ = this.update(cx, |v, cx| {
                v.busy = false;
                match done {
                    Ok((frame, timing)) => {
                        if let Some(old) = v.frame.replace(frame) {
                            v.drops.push(old.image);
                        }
                        v.last = Some(timing);
                        v.error = None;
                    }
                    Err(e) => v.error = Some(e),
                }
                if let Some(fast) = v.queued.take() {
                    v.request(fast, cx);
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub(super) fn on_down(&mut self, e: &MouseDownEvent, _: &mut Window, _: &mut Context<Self>) {
        self.drag = Some((e.position.x.as_f32(), e.position.y.as_f32(), self.camera, false));
    }

    pub(super) fn on_move(&mut self, e: &MouseMoveEvent, _: &mut Window, cx: &mut Context<Self>) {
        if e.pressed_button.is_none() {
            self.drag = None;
            return;
        }
        let Some((x0, y0, start, moved)) = &mut self.drag else { return };
        let (dx, dy) = (e.position.x.as_f32() - *x0, e.position.y.as_f32() - *y0);
        if !*moved && dx.hypot(dy) < 3.0 {
            return;
        }
        *moved = true;
        self.camera.yaw = start.yaw + dx * 0.01;
        self.camera.pitch = (start.pitch + dy * 0.01).clamp(-1.56, 1.56);
        self.moved(cx);
    }

    pub(super) fn on_up(&mut self, e: &MouseUpEvent, _: &mut Window, cx: &mut Context<Self>) {
        let Some((_, _, _, moved)) = self.drag.take() else { return };
        if !moved && let Some(f) = &self.frame {
            let b = self.bounds.get();
            let px_x = (e.position.x - b.origin.x).as_f32() / b.size.width.as_f32().max(1.0) * f.size.0 as f32;
            let px_y = (e.position.y - b.origin.y).as_f32() / b.size.height.as_f32().max(1.0) * f.size.1 as f32;
            if let Some([fz, fy, fx]) = ray_midpoint_frac(f.dims, f.spacing, f.camera, self.clip, f.size, [px_x, px_y])
            {
                let s = self.store.read(cx);
                if let (Some(id), Some(py)) = (s.doc.active_image.clone(), s.active_pyramid()) {
                    let at = [
                        ((fz * py.depth() as f32) as usize).min(py.depth().saturating_sub(1)),
                        ((fy * py.height() as f32) as usize).min(py.height().saturating_sub(1)),
                        ((fx * py.width() as f32) as usize).min(py.width().saturating_sub(1)),
                    ];
                    self.store.update(cx, |s, cx| s.set_cursor_of(&id, at, cx));
                }
            }
        }
    }

    pub(super) fn on_wheel(&mut self, e: &ScrollEvent, _: &mut Window, cx: &mut Context<Self>) {
        let dy = match e.delta {
            ScrollDelta::Lines(d) => d.y * 40.0,
            ScrollDelta::Pixels(d) => d.y.as_f32(),
        };
        self.camera.zoom = (self.camera.zoom * (dy * 0.003).exp()).clamp(0.2, 32.0);
        self.moved(cx);
    }
}

impl Render for VolumeView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        for img in std::mem::take(&mut self.drops) {
            let _ = window.drop_image(img);
        }
        let s = self.store.read(cx);
        let Some(py) = s.active_pyramid().cloned() else { return v_flex().size_full().into_any_element() };
        if !py.is_volume() {
            return v_flex()
                .size_full()
                .items_center()
                .justify_center()
                .text_sm()
                .text_color(color::text_muted())
                .child("This image has no depth: the 3D view needs a z axis")
                .into_any_element();
        }
        let dims0 = [py.depth(), py.height(), py.width()];
        let cursor = s.cursor();
        // A frame when what is shown changed (image, channels, annotations, size of the pane, a
        // device arriving)
        let b = self.bounds.get().size;
        let rev = if self.show_labels { s.annotations_rev } else { u64::MAX };
        let key = format!(
            "{:?}/{:?}/{rev}/{}/{}/{:?}",
            s.doc.active_image,
            displays_of(s),
            b.width.as_f32() as i32,
            b.height.as_f32() as i32,
            s.device.as_ref().map(|_| s.device_generation)
        );
        if key != self.rendered_key && b.width.as_f32() > 16.0 {
            self.rendered_key = key;
            self.request(false, cx);
        }
        // The box outline and the cursor, projected with the frame's own camera
        let overlay = self.frame.as_ref().map(|f| {
            let corner = |z: f32, y: f32, x: f32| project_point(f.dims, f.spacing, f.camera, f.size, [z, y, x]);
            let corners: Vec<[f32; 2]> =
                (0..8).map(|i| corner((i >> 2 & 1) as f32, (i >> 1 & 1) as f32, (i & 1) as f32)).collect();
            let frac = cursor.map(|c| {
                [
                    (c[0] as f32 + 0.5) / dims0[0] as f32,
                    (c[1] as f32 + 0.5) / dims0[1] as f32,
                    (c[2] as f32 + 0.5) / dims0[2] as f32,
                ]
            });
            let cur = frac.map(|q| corner(q[0], q[1], q[2]));
            // The three planes through the cursor, each in the colour of the axis it is across
            let planes: Vec<(Vec<[f32; 2]>, [u8; 3])> = frac
                .map(|q| {
                    let sq = [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0)];
                    vec![
                        (sq.iter().map(|&(a, b)| corner(q[0], a, b)).collect(), AXIS_Z),
                        (sq.iter().map(|&(a, b)| corner(a, q[1], b)).collect(), AXIS_Y),
                        (sq.iter().map(|&(a, b)| corner(a, b, q[2])).collect(), AXIS_X),
                    ]
                })
                .unwrap_or_default();
            (corners, cur, f.size, planes)
        });
        let image = self.frame.as_ref().map(|f| f.image.clone());
        let bounds_cell = self.bounds.clone();
        let picture = canvas(
            move |bounds, window, _| {
                // The pane changed size: render again so the frame is made for it
                if bounds_cell.get() != bounds {
                    bounds_cell.set(bounds);
                    window.refresh();
                }
            },
            move |bounds, _, window, _| {
                window.paint_quad(fill(bounds, gpui_kit::black()));
                if let Some(img) = image {
                    let _ = window.paint_image(bounds, bounds, Corners::default(), img, 0, false);
                }
                let Some((corners, cur, (iw, ih), planes)) = overlay else { return };
                let to = |p: [f32; 2]| {
                    point(
                        bounds.origin.x + px(p[0] / iw as f32 * bounds.size.width.as_f32()),
                        bounds.origin.y + px(p[1] / ih as f32 * bounds.size.height.as_f32()),
                    )
                };
                // The 12 edges; the three from voxel (0, 0, 0) in the axis colours
                for i in 0..8usize {
                    for bit in [1usize, 2, 4] {
                        let j = i | bit;
                        if j == i {
                            continue;
                        }
                        let (c, w) = if i == 0 {
                            (
                                match bit {
                                    1 => theme::rgb8(AXIS_X),
                                    2 => theme::rgb8(AXIS_Y),
                                    _ => theme::rgb8(AXIS_Z),
                                },
                                1.5,
                            )
                        } else {
                            (gpui_kit::white().opacity(0.25), 1.0)
                        };
                        let mut path = PathBuilder::stroke(px(w));
                        path.add_polygon(&[to(corners[i]), to(corners[j])], false);
                        if let Ok(p) = path.build() {
                            window.paint_path(p, c);
                        }
                    }
                }
                for (quad, col) in &planes {
                    let pts: Vec<_> = quad.iter().map(|p| to(*p)).collect();
                    let mut path = PathBuilder::stroke(px(1.));
                    path.add_polygon(&pts, true);
                    if let Ok(p) = path.build() {
                        window.paint_path(p, theme::rgb8(*col).opacity(0.7));
                    }
                }
                if let Some(c) = cur {
                    let c = to(c);
                    let r = px(6.);
                    paint_line(window, point(c.x - r, c.y), point(c.x + r, c.y), 1.5, gpui_kit::white());
                    paint_line(window, point(c.x, c.y - r), point(c.x, c.y + r), 1.5, gpui_kit::white());
                }
            },
        )
        .size_full();
        let me = cx.entity().downgrade();
        let mode_button =
            |id: &'static str, label: &'static str, mode: VolumeMode, on: bool, me: gpui_kit::WeakEntity<Self>| {
                Button::new(id).ghost().xsmall().label(label).selected(on).on_click(move |_, _, cx| {
                    let _ = me.update(cx, |v, cx| {
                        v.mode = mode;
                        v.request(false, cx);
                    });
                })
            };
        let status = match (&self.error, self.last) {
            (Some(e), _) => e.clone(),
            (None, Some(t)) => {
                format!("{} voxels a side · device {:.0} ms · frame {:.0} ms", t.side, t.device_ms, t.total_ms)
            }
            _ => "Rendering…".to_string(),
        };
        let (reset, labels, mode, show_labels, show_clip, high_res, clip) =
            (me.clone(), me.clone(), self.mode, self.show_labels, self.show_clip, self.high_res, self.clip);
        let preset_btn = |id: &'static str, label: &'static str, cam: OrbitCamera, me: gpui_kit::WeakEntity<Self>| {
            Button::new(id).ghost().xsmall().label(label).on_click(move |_, _, cx| {
                let _ = me.update(cx, |v, cx| {
                    v.camera = OrbitCamera { zoom: v.camera.zoom, ..cam };
                    v.request(false, cx);
                });
            })
        };
        let clip_bar = show_clip.then(|| {
            let axis_ctrl =
                |axis: usize, name: &'static str, col: [u8; 3], range: [f32; 2], me: gpui_kit::WeakEntity<Self>| {
                    let (m0, m1) = (me.clone(), me);
                    h_flex()
                        .gap(px(theme::XS))
                        .items_center()
                        .child(
                            div()
                                .text_xs()
                                .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                .text_color(theme::rgb8(col))
                                .child(name),
                        )
                        .child(crate::ui::widgets::scrub_label(
                            format!("clip-{name}-min"),
                            format!("{:.0}%", range[0] * 100.0),
                            move |d, _, cx| {
                                let _ = m0.update(cx, |v, cx| {
                                    let r = match axis {
                                        0 => &mut v.clip.x,
                                        1 => &mut v.clip.y,
                                        _ => &mut v.clip.z,
                                    };
                                    r[0] = (r[0] + d * 0.02).clamp(0.0, r[1] - 0.02);
                                    v.moved(cx);
                                });
                            },
                        ))
                        .child(div().text_xs().text_color(color::text_muted()).child("–"))
                        .child(crate::ui::widgets::scrub_label(
                            format!("clip-{name}-max"),
                            format!("{:.0}%", range[1] * 100.0),
                            move |d, _, cx| {
                                let _ = m1.update(cx, |v, cx| {
                                    let r = match axis {
                                        0 => &mut v.clip.x,
                                        1 => &mut v.clip.y,
                                        _ => &mut v.clip.z,
                                    };
                                    r[1] = (r[1] + d * 0.02).clamp(r[0] + 0.02, 1.0);
                                    v.moved(cx);
                                });
                            },
                        ))
                };
            let me_rst = me.clone();
            h_flex()
                .flex_none()
                .min_h(px(28.))
                .px(px(theme::SM))
                .py(px(2.))
                .flex_wrap()
                .gap_x(px(theme::MD))
                .gap_y(px(2.))
                .items_center()
                .bg(color::panel())
                .border_b_1()
                .border_color(color::border())
                .child(axis_ctrl(0, "X", AXIS_X, clip.x, me.clone()))
                .child(axis_ctrl(1, "Y", AXIS_Y, clip.y, me.clone()))
                .child(axis_ctrl(2, "Z", AXIS_Z, clip.z, me.clone()))
                .child(div().flex_1())
                .child(
                    Button::new("volume-clip-reset")
                        .ghost()
                        .xsmall()
                        .label("Reset clip")
                        .disabled(clip.is_full())
                        .on_click(move |_, _, cx| {
                            let _ = me_rst.update(cx, |v, cx| {
                                v.clip = VolumeClip::FULL;
                                v.request(false, cx);
                            });
                        }),
                )
        });
        let (me_clip, me_hi) = (me.clone(), me.clone());
        v_flex()
            .size_full()
            .child(
                h_flex()
                    .flex_none()
                    .min_h(px(28.))
                    .px(px(theme::SM))
                    .py(px(2.))
                    .flex_wrap()
                    .gap(px(theme::XS))
                    .items_center()
                    .bg(color::chrome())
                    .border_b_1()
                    .border_color(color::border())
                    .child(mode_button(
                        "volume-mip",
                        "Maximum",
                        VolumeMode::MaximumIntensity,
                        mode == VolumeMode::MaximumIntensity,
                        me.clone(),
                    ))
                    .child(mode_button(
                        "volume-depth",
                        "Depth",
                        VolumeMode::DepthCue,
                        mode == VolumeMode::DepthCue,
                        me.clone(),
                    ))
                    .child(mode_button(
                        "volume-composite",
                        "Composite",
                        VolumeMode::Composite,
                        mode == VolumeMode::Composite,
                        me.clone(),
                    ))
                    .child(crate::ui::widgets::divider_v())
                    .child(preset_btn("volume-xy", "XY", OrbitCamera::xy(), me.clone()))
                    .child(preset_btn("volume-xz", "XZ", OrbitCamera::xz(), me.clone()))
                    .child(preset_btn("volume-yz", "YZ", OrbitCamera::yz(), me.clone()))
                    .child(preset_btn("volume-iso", "Iso", OrbitCamera::isometric(), me.clone()))
                    .child(crate::ui::widgets::divider_v())
                    .child(
                        Button::new("volume-clip")
                            .ghost()
                            .xsmall()
                            .label("Clip")
                            .tooltip("Six-sided X/Y/Z clipping planes for cleared tissue")
                            .selected(show_clip || !clip.is_full())
                            .on_click(move |_, _, cx| {
                                let _ = me_clip.update(cx, |v, cx| {
                                    v.show_clip = !v.show_clip;
                                    cx.notify();
                                });
                            }),
                    )
                    .child(
                        Button::new("volume-hires")
                            .ghost()
                            .xsmall()
                            .label(if high_res { "512³" } else { "256³" })
                            .tooltip("Resting volume resolution (512³ for fine cleared-tissue detail)")
                            .selected(high_res)
                            .on_click(move |_, _, cx| {
                                let _ = me_hi.update(cx, |v, cx| {
                                    v.high_res = !v.high_res;
                                    v.request(false, cx);
                                });
                            }),
                    )
                    .child(
                        Button::new("volume-labels")
                            .ghost()
                            .xsmall()
                            .label("Annotations")
                            .tooltip("Show the annotation classes in the volume")
                            .selected(show_labels)
                            .on_click(move |_, _, cx| {
                                let _ = labels.update(cx, |v, cx| {
                                    v.show_labels = !v.show_labels;
                                    v.request(false, cx);
                                });
                            }),
                    )
                    .child(
                        Button::new("volume-reset")
                            .ghost()
                            .xsmall()
                            .icon(Icon::new(IconName::RotateCcw))
                            .tooltip("Reset the view")
                            .on_click(move |_, _, cx| {
                                let _ = reset.update(cx, |v, cx| {
                                    v.camera = OrbitCamera::default();
                                    v.clip = VolumeClip::FULL;
                                    v.request(false, cx);
                                });
                            }),
                    )
                    .child(div().flex_1())
                    .child(div().text_xs().font_family("monospace").text_color(color::text_muted()).child(status)),
            )
            .children(clip_bar)
            .child(
                div()
                    .id("volume-picture")
                    .flex_1()
                    .min_h_0()
                    .relative()
                    .on_mouse_down(MouseButton::Left, cx.listener(Self::on_down))
                    .on_mouse_move(cx.listener(Self::on_move))
                    .on_mouse_up(MouseButton::Left, cx.listener(Self::on_up))
                    .on_scroll(cx.listener(Self::on_wheel))
                    .child(picture)
                    .when(self.frame.is_none(), |d| {
                        d.child(
                            div()
                                .absolute()
                                .size_full()
                                .flex()
                                .items_center()
                                .justify_center()
                                .text_sm()
                                .text_color(color::text_muted())
                                .child("Rendering…"),
                        )
                    }),
            )
            .into_any_element()
    }
}
