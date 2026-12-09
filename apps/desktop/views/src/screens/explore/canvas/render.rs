//! The canvas' element: tiles, overlays, annotations and the scale bar, with its event handlers.

#[allow(unused_imports)]
use super::*;

impl Render for ImageCanvas {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.scale = window.scale_factor();
        self.sync_viewer(cx);
        if self.fit_pending && self.viewer.is_some() && self.view_size().0 > 10.0 {
            self.fit(cx);
        }
        // Tiles finished since the last frame, within the upload budget; the rest next frame
        if self.take_pending(cx) {
            window.request_animation_frame();
        }
        let tiles = self.plan_tiles();
        // A display change settling: frames go on until the sharp level is asked for
        if self.viewer.as_ref().and_then(|v| v.display_changed).is_some_and(|t| t.elapsed() < SETTLE) {
            window.request_animation_frame();
        }
        self.sync_threshold(cx);
        self.sync_paint(cx);
        self.sync_cells(cx);
        if self.tool(cx) == Tool::Probe {
            self.prefetch_raw(cx);
        }
        let s = self.store.read(cx);
        let mut tool = s.tool.clone();
        if let Some(o) = self.overlays {
            tool.set_overlays(o);
        }
        let image = self.viewer.as_ref().map(|v| v.image.clone());
        let um = self.viewer.as_ref().and_then(|v| v.pyramid.pixel_size_um);
        // Result layers of the shown image (in a single-channel cell of the Channels multiview,
        // only draw the processed result belonging to that channel so DAPI never bleeds onto FITC/CY3/etc.)
        let mut overlays: Vec<([f64; 4], Arc<RenderImage>)> = Vec::new();
        if tool.show_results {
            let processed_map = image.as_ref().map(|id| s.processed_channels(id)).unwrap_or_default();
            // The views, and chains whose output was removed (their last step)
            for n in s.doc.graph.drawn() {
                if let Some(only_ch) = self.channel {
                    let belongs_to_ch = processed_map.get(&only_ch).is_some_and(|vid| vid == &n.id);
                    if !belongs_to_ch {
                        continue;
                    }
                }
                let visible = n.style.visible;
                if let Some(r) = s.results.get(&n.id).filter(|r| visible && Some(&r.image) == image.as_ref())
                    && let Some(l) = &r.layer
                {
                    overlays.push((r.rect, l.clone()));
                }
            }
        }
        // Histology: class map, density map, then cells and tiles
        if let Some(img) = image.as_ref().filter(|_| s.objects.show_maps && tool.show_results) {
            if let Some(m) = s.objects.class_maps.get(img) {
                overlays.push((m.rect, m.image.clone()));
            }
            if let Some(d) = s.objects.density_maps.get(img) {
                overlays.push((d.rect, d.image.clone()));
            }
        }
        if let Some(p) = &self.cells
            && let Some(img) = &p.image
        {
            overlays.push((p.rect, img.clone()));
        }
        if let Some(p) = &self.paint
            && let Some(img) = &p.image
        {
            overlays.push((p.rect, img.clone()));
        }
        if let Some(l) = &self.live {
            overlays.push((l.0, l.1.clone()));
        }
        if let Some(t) = &self.threshold {
            overlays.push((t.0, t.1.clone()));
        }
        let wand_overlay = match &self.gesture {
            Some(Gesture::Wand(w)) => w.overlay.clone(),
            _ => None,
        };
        let strokes = self.annotation_paths(cx);
        let labels = self.labels(cx);
        let (zoom, center) = (self.zoom, self.center);
        let (vw, vh) = self.view_size();
        // The brush outline at true size (hidden in Wand flood-fill mode)
        let show_brush_ring = tool.tool.uses_brush() && !(tool.tool == Tool::Wand && tool.wand_flood);
        let brush = match (show_brush_ring, self.mouse, &self.gesture) {
            (true, Some(m), None | Some(Gesture::Path { .. })) => Some((m, (self.brush_radius(cx) * zoom) as f32)),
            _ => None,
        };
        let cursor = self.cursor(cx);
        // Where the image lies (plane-local px), for its frame and shadow
        let frame = self.viewer.as_ref().map(|v| {
            let (a, b) =
                (self.to_screen([0.0, 0.0]), self.to_screen([v.pyramid.width() as f64, v.pyramid.height() as f64]));
            (a.0, a.1, b.0 - a.0, b.1 - a.1)
        });
        // The 3D cursor as a crosshair (x red, y green)
        let crosshair = if tool.crosshair {
            self.viewer
                .as_ref()
                .and_then(|v| s.cursor_of(&v.image))
                .map(|c| self.to_screen([c[2] as f64 + 0.5, c[1] as f64 + 0.5]))
        } else {
            None
        };
        let has_overlays = !overlays.is_empty();
        let curtain = self.curtain.filter(|_| has_overlays);
        let drops = std::mem::take(&mut self.drops);
        let bounds_cell = self.bounds.clone();
        let plane = canvas(
            move |bounds, window, _| {
                // The plane moved or changed size (a side panel opened or closed, a pane was
                // added): everything was laid out for the old bounds, so render again
                if bounds_cell.get() != bounds {
                    bounds_cell.set(bounds);
                    window.refresh();
                }
            },
            move |bounds, _, window, _| {
                for img in drops {
                    let _ = window.drop_image(img);
                }
                let o = bounds.origin;
                window.paint_quad(fill(bounds, color::canvas()));
                window.with_content_mask(Some(gpui_kit::ContentMask { bounds }), |window| {
                    // The image as a document on the pasteboard: a soft shadow and a black page,
                    // so dark edges of a fluorescence image still read as its edge
                    if let Some((fx, fy, fw, fh)) = frame {
                        for (grow, alpha) in [(10.0, 0.10), (6.0, 0.14), (3.0, 0.22)] {
                            window.paint_quad(fill(
                                Bounds {
                                    origin: point(o.x + px(fx - grow + 2.0), o.y + px(fy - grow + 4.0)),
                                    size: size(px(fw + 2.0 * grow), px(fh + 2.0 * grow)),
                                },
                                gpui_kit::black().opacity(alpha),
                            ));
                        }
                        window.paint_quad(fill(
                            Bounds { origin: point(o.x + px(fx), o.y + px(fy)), size: size(px(fw), px(fh)) },
                            gpui_kit::black(),
                        ));
                    }
                    for (b, img) in tiles {
                        let b = Bounds { origin: point(o.x + b.origin.x, o.y + b.origin.y), size: b.size };
                        let _ = window.paint_image(bounds, b, Corners::default(), img, 0, false);
                    }
                    let overlay_clip = match curtain {
                        Some(frac) => {
                            let split_x = bounds.size.width * frac;
                            Bounds {
                                origin: point(o.x + split_x, o.y),
                                size: size(bounds.size.width - split_x, bounds.size.height),
                            }
                        }
                        None => bounds,
                    };
                    window.with_content_mask(Some(gpui_kit::ContentMask { bounds: overlay_clip }), |window| {
                        for (r, img) in overlays {
                            let sx = ((r[0] - center.0) * zoom + vw as f64 / 2.0) as f32;
                            let sy = ((r[1] - center.1) * zoom + vh as f64 / 2.0) as f32;
                            let b = Bounds {
                                origin: point(o.x + px(sx), o.y + px(sy)),
                                size: size(px((r[2] * zoom) as f32), px((r[3] * zoom) as f32)),
                            };
                            let _ = window.paint_image(overlay_clip, b, Corners::default(), img, 0, false);
                        }
                    });
                    if let Some(frac) = curtain {
                        let cx_px = bounds.size.width * frac;
                        let bh = bounds.size.height;
                        // Crisp vertical split curtain divider with dark halo & centered grab handle
                        window.paint_quad(fill(
                            Bounds { origin: point(o.x + cx_px - px(2.0), o.y), size: size(px(4.0), bh) },
                            gpui_kit::black().opacity(0.55),
                        ));
                        window.paint_quad(fill(
                            Bounds { origin: point(o.x + cx_px - px(1.0), o.y), size: size(px(2.0), bh) },
                            gpui_kit::white().opacity(0.95),
                        ));
                        let cy = o.y + bh * 0.5;
                        window.paint_quad(fill(
                            Bounds {
                                origin: point(o.x + cx_px - px(5.0), cy - px(16.0)),
                                size: size(px(10.0), px(32.0)),
                            },
                            gpui_kit::black().opacity(0.75),
                        ));
                        window.paint_quad(fill(
                            Bounds {
                                origin: point(o.x + cx_px - px(3.0), cy - px(12.0)),
                                size: size(px(6.0), px(24.0)),
                            },
                            gpui_kit::white(),
                        ));
                    }
                    for st in &strokes {
                        paint_stroke(window, o, st);
                    }
                    // Outermost layer: active Magic Wand stroke paints above all channels, results, and annotations
                    if let Some((r, img)) = wand_overlay {
                        let sx = ((r[0] - center.0) * zoom + vw as f64 / 2.0) as f32;
                        let sy = ((r[1] - center.1) * zoom + vh as f64 / 2.0) as f32;
                        let b = Bounds {
                            origin: point(o.x + px(sx), o.y + px(sy)),
                            size: size(px((r[2] * zoom) as f32), px((r[3] * zoom) as f32)),
                        };
                        let _ = window.paint_image(bounds, b, Corners::default(), img, 0, false);
                    }
                    if let Some((cx_, cy_)) = crosshair {
                        let (bw, bh) = (bounds.size.width, bounds.size.height);
                        window.paint_quad(fill(
                            Bounds { origin: point(o.x + px(cx_), o.y), size: size(px(1.), bh) },
                            theme::rgb8([235, 92, 92]).opacity(0.85),
                        ));
                        window.paint_quad(fill(
                            Bounds { origin: point(o.x, o.y + px(cy_)), size: size(bw, px(1.)) },
                            theme::rgb8([92, 200, 120]).opacity(0.85),
                        ));
                    }
                    if let Some((m, r)) = brush
                        && m.0 >= 0.0
                        && m.1 >= 0.0
                        && m.0 <= bounds.size.width.as_f32()
                        && m.1 <= bounds.size.height.as_f32()
                    {
                        let c = point(o.x + px(m.0), o.y + px(m.1));
                        for (w, col) in [(3.0, gpui_kit::black().opacity(0.6)), (1.0, gpui_kit::white())] {
                            let mut b = PathBuilder::stroke(px(w));
                            b.add_polygon(&circle(c, r.max(1.5)), true);
                            if let Ok(p) = b.build() {
                                window.paint_path(p, col);
                            }
                        }
                    }
                });
            },
        )
        .size_full();

        let label_elems = labels.into_iter().map(|(x, y, text)| {
            div()
                .absolute()
                .left(px(x + 6.0))
                .top(px(y - 9.0))
                .px(px(4.))
                .rounded(px(3.))
                .bg(gpui_kit::black().opacity(0.65))
                .text_xs()
                .text_color(gpui_kit::white())
                .child(text)
        });
        let empty = image.is_none().then(|| {
            div()
                .absolute()
                .size_full()
                .flex()
                .items_center()
                .justify_center()
                .text_sm()
                .text_color(color::text_muted())
                .child(if s.opening.is_empty() {
                    "No image".to_string()
                } else {
                    format!("Opening {}…", s.opening.join(", "))
                })
        });
        let (bar_px, bar_label) = self.scale_bar(um);
        let scale_bar = (image.is_some() && !self.compact).then(|| {
            v_flex()
                .absolute()
                .left(px(theme::LG))
                .bottom(px(theme::LG))
                .gap(px(2.))
                .p(px(theme::XS))
                .rounded(px(4.))
                .bg(gpui_kit::black().opacity(0.45))
                .child(div().text_xs().text_color(gpui_kit::white()).child(bar_label))
                .child(div().w(px(bar_px)).h(px(3.)).bg(gpui_kit::white()))
        });
        let probe_hud = (tool.tool == Tool::Probe)
            .then(|| {
                let (pt, _, vals) = self.readout()?;
                let img_doc = s.doc.active()?;
                let coord_str = match um {
                    Some(u) => format!("x {:.1}  y {:.1} µm  ({:.0}, {:.0} px)", pt[0] * u, pt[1] * u, pt[0], pt[1]),
                    None => format!("x {:.0}  y {:.0} px", pt[0], pt[1]),
                };
                let rows: Vec<gpui_kit::AnyElement> = img_doc
                    .channels
                    .iter()
                    .enumerate()
                    .map(|(i, ch)| {
                        let val = vals.get(i).copied().flatten();
                        let frac =
                            val.map(|v| ((v - ch.min) / (ch.max - ch.min).max(1e-6)).clamp(0.0, 1.0)).unwrap_or(0.0);
                        let val_str = val.map_or_else(|| "…".to_string(), |v| format!("{v:.1}"));
                        h_flex()
                            .gap(px(8.))
                            .items_center()
                            .child(div().flex_none().size(px(8.)).rounded_full().bg(theme::rgb8(ch.color)))
                            .child(
                                div().w(px(72.)).truncate().text_xs().text_color(color::text()).child(ch.label.clone()),
                            )
                            .child(
                                div()
                                    .flex_1()
                                    .h(px(4.))
                                    .rounded(px(2.))
                                    .bg(color::control())
                                    .overflow_hidden()
                                    .child(div().h_full().w(gpui_kit::relative(frac)).bg(theme::rgb8(ch.color))),
                            )
                            .child(
                                div()
                                    .w(px(46.))
                                    .text_right()
                                    .text_xs()
                                    .font_family("monospace")
                                    .text_color(color::text_muted())
                                    .child(val_str),
                            )
                            .into_any_element()
                    })
                    .collect();
                Some(
                    v_flex()
                        .absolute()
                        .top(px(12.))
                        .left(px(12.))
                        .w(px(236.))
                        .p(px(10.))
                        .gap(px(5.))
                        .rounded(px(10.))
                        .bg(color::panel().opacity(0.94))
                        .border_1()
                        .border_color(color::border())
                        .shadow_md()
                        .child(
                            h_flex()
                                .items_center()
                                .justify_between()
                                .child(
                                    div()
                                        .text_xs()
                                        .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                                        .text_color(color::text())
                                        .child("Pixel Probe"),
                                )
                                .child(div().text_size(px(10.)).text_color(color::text_muted()).child("Click to copy")),
                        )
                        .child(
                            div()
                                .text_size(px(10.))
                                .font_family("monospace")
                                .text_color(color::text_muted())
                                .child(coord_str),
                        )
                        .children(rows),
                )
            })
            .flatten();

        // Hover Cell Tooltip: lightweight floating card when hovering a detected cell
        let cell_hud = (self.gesture.is_none() && s.objects.show && tool.tool != Tool::Probe)
            .then(|| {
                let m = self.mouse?;
                let img_id = self.viewer.as_ref()?.image.as_str();
                let cells = s.objects.cells.get(img_id)?;
                if cells.is_empty() {
                    return None;
                }
                let pt = self.to_image(m);
                let cell = cells.iter().find(|c| {
                    let (x0, y0, x1, y1) = lucem::objects::polygon::bounds(&c.roi);
                    pt[0] >= x0
                        && pt[0] <= x1
                        && pt[1] >= y0
                        && pt[1] <= y1
                        && lucem::objects::polygon::contains(&c.roi, pt)
                })?;
                let mut parts = vec![format!("Cell #{}", cell.id)];
                if let Some(cls) = &cell.class {
                    parts.push(cls.clone());
                } else if let Some(ic) = cell.intensity {
                    parts.push(format!("{ic:?}"));
                }
                let area_px = lucem::objects::polygon::area(&cell.roi);
                if area_px > 0.0 {
                    parts.push(crate::ui::widgets::format_area(area_px, um));
                }
                let x = (m.0 + 14.0).clamp(8.0, (vw - 220.0).max(8.0));
                let y = (m.1 - 30.0).clamp(8.0, (vh - 34.0).max(8.0));
                Some(
                    div()
                        .absolute()
                        .left(px(x))
                        .top(px(y))
                        .px(px(8.))
                        .py(px(4.))
                        .rounded(px(6.))
                        .bg(gpui_kit::black().opacity(0.78))
                        .border_1()
                        .border_color(gpui_kit::white().opacity(0.18))
                        .text_xs()
                        .text_color(gpui_kit::white())
                        .whitespace_nowrap()
                        .child(parts.join(" · ")),
                )
            })
            .flatten();
        // Swipe Curtain Compare toggle pill (shown when overlays exist)
        let curtain_btn = (!self.compact && has_overlays).then(|| {
            let active = curtain.is_some();
            let me = cx.entity().downgrade();
            div()
                .id("canvas-curtain-toggle")
                .absolute()
                .right(px(theme::LG))
                .top(px(theme::LG))
                .px(px(10.))
                .py(px(5.))
                .rounded(px(999.))
                .cursor_pointer()
                .bg(if active { color::accent_mark() } else { gpui_kit::black().opacity(0.55) })
                .text_xs()
                .text_color(gpui_kit::white())
                .child(if active { "Split curtain: On" } else { "Split curtain" })
                .on_click(move |_, _, cx| {
                    let _ = me.update(cx, |c, cx| {
                        c.curtain = if c.curtain.is_some() { None } else { Some(0.5) };
                        cx.notify();
                    });
                })
        });
        let plane_el = div()
            .id("image-plane")
            .relative()
            .flex_1()
            .min_w_0()
            .h_full()
            .overflow_hidden()
            .cursor(cursor)
            .on_mouse_down(MouseButton::Left, cx.listener(Self::on_down))
            .on_mouse_down(MouseButton::Middle, cx.listener(Self::on_down))
            .on_mouse_move(cx.listener(Self::on_move))
            .on_hover(cx.listener(|this, hovered: &bool, _, cx| {
                if !hovered && this.gesture.is_none() && this.mouse.take().is_some() {
                    cx.notify();
                }
            }))
            .on_mouse_up(MouseButton::Left, cx.listener(Self::on_up))
            .on_mouse_up(MouseButton::Middle, cx.listener(Self::on_up))
            .on_scroll(cx.listener(Self::on_wheel))
            .child(plane)
            .children(label_elems)
            .children(empty)
            .children(scale_bar)
            .children(probe_hud)
            .children(cell_hud)
            .children(curtain_btn);

        // Rulers
        let rulers = tool.rulers && image.is_some();
        let top = self.to_image((0.0, 0.0));
        let ruler = |horizontal: bool, ticks: Vec<(f32, String)>, mouse: Option<f32>| {
            let ticks2 = ticks.clone();
            let ruler_canvas = canvas(
                |_, _, _| {},
                move |bounds, _, window, _| {
                    window.paint_quad(fill(bounds, color::chrome()));
                    let o = bounds.origin;
                    for (t, _) in &ticks2 {
                        let b = if horizontal {
                            Bounds {
                                origin: point(o.x + px(*t), o.y + px(theme::RULER - 8.0)),
                                size: size(px(1.), px(8.)),
                            }
                        } else {
                            Bounds {
                                origin: point(o.x + px(theme::RULER - 8.0), o.y + px(*t)),
                                size: size(px(8.), px(1.)),
                            }
                        };
                        window.paint_quad(fill(b, color::text_muted()));
                    }
                    if let Some(m) = mouse {
                        let b = if horizontal {
                            Bounds { origin: point(o.x + px(m), o.y), size: size(px(1.), px(theme::RULER)) }
                        } else {
                            Bounds { origin: point(o.x, o.y + px(m)), size: size(px(theme::RULER), px(1.)) }
                        };
                        window.paint_quad(fill(b, color::accent_hover()));
                    }
                },
            )
            .absolute()
            .size_full();
            let labels = ticks.into_iter().map(move |(t, l)| {
                if horizontal {
                    div()
                        .absolute()
                        .left(px(t + 3.0))
                        .top(px(1.))
                        .whitespace_nowrap()
                        .text_size(px(10.))
                        .text_color(color::text_muted())
                        .child(l)
                } else {
                    div()
                        .absolute()
                        .top(px(t + 2.0))
                        .left(px(1.))
                        .whitespace_nowrap()
                        .text_size(px(9.))
                        .text_color(color::text_muted())
                        .child(l)
                }
            });
            div()
                .relative()
                .overflow_hidden()
                .flex_none()
                .when(horizontal, |d| d.h(px(theme::RULER)).flex_1())
                .when(!horizontal, |d| d.w(px(theme::RULER)).h_full())
                .border_color(color::border())
                .when(horizontal, |d| d.border_b_1())
                .when(!horizontal, |d| d.border_r_1())
                .child(ruler_canvas)
                .children(labels)
        };
        let unit = if um.is_some() { "µm" } else { "px" };
        let body = if rulers {
            v_flex()
                .size_full()
                .child(
                    h_flex()
                        .flex_none()
                        .w_full()
                        .child(
                            div()
                                .flex_none()
                                .size(px(theme::RULER))
                                .bg(color::chrome())
                                .border_r_1()
                                .border_b_1()
                                .border_color(color::border())
                                .flex()
                                .items_center()
                                .justify_center()
                                .text_size(px(9.))
                                .text_color(color::text_muted())
                                .child(unit),
                        )
                        .child(ruler(true, self.ticks(top[0], vw, um), self.mouse.map(|m| m.0))),
                )
                .child(
                    h_flex()
                        .flex_1()
                        .min_h_0()
                        .w_full()
                        .child(ruler(false, self.ticks(top[1], vh, um), self.mouse.map(|m| m.1)))
                        .child(plane_el),
                )
                .into_any_element()
        } else {
            div().size_full().flex().child(plane_el).into_any_element()
        };

        // Readout
        let readout = self.readout();
        let level_text = self.viewer.as_ref().map(|v| {
            let l = v.pyramid.level_for_zoom(zoom * self.scale as f64);
            format!("{l}/{} · {}×", v.pyramid.levels.len() - 1, trim(v.pyramid.levels[l].downsample))
        });
        let names: Vec<String> =
            s.doc.active().map(|i| i.channels.iter().map(|c| c.label.clone()).collect()).unwrap_or_default();
        let mut info = Vec::new();
        if let Some((p, _, values)) = &readout {
            let pos = match um {
                Some(u) => format!("x {:.1}  y {:.1} µm", p[0] * u, p[1] * u),
                None => format!("x {:.0}  y {:.0} px", p[0], p[1]),
            };
            info.push(pos);
            let vals: Vec<String> = values
                .iter()
                .enumerate()
                .map(|(i, v)| {
                    format!(
                        "{} {}",
                        names.get(i).map_or("", String::as_str),
                        v.map_or("–".to_string(), |v| trim(v as f64))
                    )
                })
                .collect();
            if !vals.is_empty() {
                info.push(vals.join("  "));
            }
        }
        let cached = self.viewer.as_ref().map_or(0, |v| v.service.cached_bytes()) / (1024 * 1024);
        let depth = self.viewer.as_ref().map_or(1, |v| v.pyramid.depth());
        let z_now = self.z;
        let me = cx.entity().downgrade();
        let z_strip = (depth > 1 && !self.compact).then(|| {
            h_flex()
                .flex_none()
                .h(px(26.))
                .px(px(theme::SM))
                .gap(px(theme::SM))
                .border_t_1()
                .border_color(color::border())
                .bg(color::chrome())
                .child(div().flex_none().text_xs().text_color(color::text_muted()).child("z"))
                .child(div().flex_1().child(crate::ui::widgets::axis_slider(
                    "plane-z".to_string(),
                    z_now,
                    depth,
                    move |at, _, cx| {
                        let _ = me.update(cx, |c, cx| c.set_z(at, cx));
                    },
                )))
                .child(
                    div()
                        .flex_none()
                        .min_w(px(64.))
                        .text_xs()
                        .font_family("monospace")
                        .text_color(color::text_muted())
                        .child(format!("{z_now} / {}", depth - 1)),
                )
        });
        let footer = h_flex()
            .flex_none()
            .h(px(22.))
            .px(px(theme::SM))
            .gap(px(theme::LG))
            .border_t_1()
            .border_color(color::border())
            .bg(color::chrome())
            .text_xs()
            .text_color(color::text_muted())
            .font_family("monospace")
            .children(info.into_iter().map(|t| div().child(t)))
            .child(div().flex_1())
            .when(s.computing, |d| d.child(div().text_color(color::warning()).child("computing results…")))
            .children(level_text.map(|t| div().child(format!("level {t}"))))
            .child({
                let me = cx.entity().downgrade();
                crate::ui::widgets::scrub_label("plane-zoom", format!("{:.1} %", zoom * 100.0), move |d, _, cx| {
                    let _ = me.update(cx, |c, cx| c.zoom_at(if d > 0.0 { 1.05 } else { 1.0 / 1.05 }, None, cx));
                })
            })
            .when(cached > 0, |d| d.child(div().child(format!("{cached} MB cached"))));

        v_flex()
            .id("image-canvas")
            .key_context("ImageCanvas")
            .track_focus(&self.focus)
            .size_full()
            .bg(color::canvas())
            .on_key_down(cx.listener(Self::on_key))
            .on_key_up(cx.listener(Self::on_key_up))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _: &MouseDownEvent, window, cx| window.focus(&this.focus, cx)),
            )
            .child(div().flex_1().min_h_0().w_full().child(body))
            .children(z_strip)
            .when(!self.compact && self.footer, |d| d.child(footer))
    }
}
