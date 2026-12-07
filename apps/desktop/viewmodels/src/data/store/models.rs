//! The compute device's check, the server, model programs: scanning, installing, segmenting.

#[allow(unused_imports)]
use super::*;

impl Store {
    /// A blur of a 512² image on the device, read back checked: the output must be finite, not
    /// all zero, and keep the image's mean (CubeCL #1461: zeros are not success). Says how long.
    pub fn test_device(&mut self, cx: &mut Context<Self>) {
        let Some(device) = self.device.clone() else {
            self.ensure_device(cx);
            return self.set_status("Starting the device; test again when it is up", cx);
        };
        self.set_status(format!("Testing {}…", device.label), cx);
        let task = cx.background_spawn(async move {
            use lucem_core::memory::DeviceArray;
            let n = 512usize;
            let host: Vec<f32> = (0..n * n).map(|i| ((i % n) as f32 / n as f32) * 0.8 + 0.1).collect();
            let mean_in = host.iter().sum::<f32>() / host.len() as f32;
            let t0 = web_time::Instant::now();
            let a = DeviceArray::from_host(&device.client, lucem_core::Shape::new([n, n]), host)
                .map_err(|e| e.to_string())?;
            let out = Op::GaussianBlur { sigma: 2.0 }.run(&device.client, &[lucem_operations::Value::Image(a)])?;
            let back = out.to_host(&device.client).ok_or("no raster came back")?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let mean_out = back.iter().sum::<f32>() / back.len().max(1) as f32;
            if back.iter().any(|v| !v.is_finite()) {
                return Err("the device returned values that are not numbers".to_string());
            }
            if back.iter().all(|&v| v == 0.0) || (mean_out - mean_in).abs() > 0.05 {
                return Err(format!("the device returned a wrong result (mean {mean_out:.3}, expected {mean_in:.3})"));
            }
            Ok::<_, String>((device.label.clone(), ms))
        });
        cx.spawn(async move |this, cx| {
            let r = task.await;
            let _ = this.update(cx, |s, cx| match r {
                Ok((label, ms)) => s.set_status(
                    format!("{label}: a blur of 512 × 512 px, checked, in {ms:.1} ms (first runs include compiling)"),
                    cx,
                ),
                Err(e) => s.set_status(format!("Device test failed: {e}"), cx),
            });
        })
        .detach();
    }

    // ------------------------------------------------------------------------
    // Machine-learning plugins
    // ------------------------------------------------------------------------

    /// The page signed in to its runtime: what the server has (its model plugins, its script
    /// ops for Pipeline › Script), asked now.
    #[cfg(target_family = "wasm")]
    pub fn server_connected(&mut self, cx: &mut Context<Self>) {
        self.ml.scanned = false;
        self.scan_plugins(cx);
        if crate::data::remote::runs_alone() {
            return;
        }
        cx.spawn(async move |this, cx| {
            if let Ok(info) = crate::data::server_api::fetch_env().await {
                let _ = this.update(cx, |s, cx| {
                    s.server_plugin_ops = info.plugin_ops;
                    cx.notify();
                });
            }
        })
        .detach();
    }

    /// Looks for the plugin programs again (in the background) and reads their manifests.
    pub fn scan_plugins(&mut self, cx: &mut Context<Self>) {
        if self.ml.scanning {
            return;
        }
        self.ml.scanning = true;
        // A page: the plugins are the server's
        #[cfg(target_family = "wasm")]
        {
            if crate::data::remote::runs_alone() {
                self.ml.scanning = false;
                self.ml.scanned = true;
                cx.notify();
                return;
            }
            // Not signed in yet: asked again once it is (lucem-app-web)
            if crate::data::remote::page_link().is_none() {
                self.ml.scanning = false;
                return;
            }
            cx.spawn(async move |this, cx| {
                let r = crate::data::server_api::fetch_ml_plugins().await;
                let _ = this.update(cx, |s, cx| {
                    s.ml.scanning = false;
                    s.ml.scanned = true;
                    match r {
                        Ok((plugins, problems)) => {
                            s.ml.set_plugins(plugins);
                            s.ml.problems = problems;
                        }
                        Err(e) => s.ml.problems = vec![format!("server: {e}")],
                    }
                    cx.emit(AppEvent::Status);
                    cx.notify();
                });
            })
            .detach();
            return;
        }
        #[allow(unreachable_code)]
        let task = cx.background_spawn(async move { lucem_ml::discover() });
        cx.spawn(async move |this, cx| {
            let found = task.await;
            let _ = this.update(cx, |s, cx| {
                s.ml.scanning = false;
                s.ml.scanned = true;
                s.ml.stop_servers();
                s.ml.set_plugins(found.iter().filter_map(|r| r.as_ref().ok().cloned()).collect());
                s.ml.problems = found.into_iter().filter_map(Result::err).collect();
                cx.emit(AppEvent::Status);
                cx.notify();
            });
        })
        .detach();
    }

    /// Runs a request on a plugin in the background, its progress in `ml.busy`; `done` gets the
    /// answer on the UI thread.
    pub(super) fn ml_job(
        &mut self,
        program: String,
        label: String,
        req: lucem_ml::Request,
        done: impl FnOnce(&mut Self, Result<serde_json::Value, String>, &mut Context<Self>) + 'static,
        cx: &mut Context<Self>,
    ) {
        if self.ml.busy.is_some() {
            return self.set_status("A model is busy; wait for it to finish", cx);
        }
        self.ml.busy = Some((label, None));
        cx.notify();
        let server = self.ml.server(&program);
        let (tx, rx) = async_channel::unbounded::<(String, Option<f32>)>();
        let task = cx.background_spawn(async move {
            super::super::ml::request(&server, &program, &req, &mut |stage, f| {
                let _ = tx.try_send((stage.to_string(), f));
            })
        });
        cx.spawn(async move |this, cx| {
            while let Ok((stage, f)) = rx.recv().await {
                let _ = this.update(cx, |s, cx| {
                    s.ml.busy = Some((stage, f));
                    cx.notify();
                });
            }
            let r = task.await;
            let _ = this.update(cx, |s, cx| {
                s.ml.busy = None;
                done(s, r, cx);
                cx.notify();
            });
        })
        .detach();
    }

    /// Downloads and verifies a model's weights through its plugin.
    pub fn install_model(&mut self, program: String, model: String, cx: &mut Context<Self>) {
        #[cfg(target_family = "wasm")]
        if !crate::data::remote::runs_alone() {
            self.ml.busy = Some((format!("Installing {model} on the server"), None));
            cx.notify();
            cx.spawn(async move |this, cx| {
                let r = crate::data::server_api::install_server_model(&program, &model).await;
                let _ = this.update(cx, |s, cx| {
                    s.ml.busy = None;
                    match r {
                        Ok(()) => s.set_status(format!("{model} installed on the server"), cx),
                        Err(e) => s.set_status(format!("{model}: {e}"), cx),
                    }
                    s.scan_plugins(cx);
                    cx.notify();
                });
            })
            .detach();
            return;
        }
        let label = format!("Installing {model}");
        self.ml_job(
            program,
            label,
            lucem_ml::Request::Install { model: model.clone() },
            move |s, r, cx| {
                match r {
                    Ok(_) => s.set_status(
                        match model.as_str() {
                            lucem_ml::RUNTIME_ID => "ONNX Runtime installed and verified".to_string(),
                            lucem_ml::RUNTIME_CUDA_ID => {
                                "ONNX Runtime (GPU) installed and verified; it is used once cuDNN 9 is there"
                                    .to_string()
                            }
                            _ => format!("{model} installed and verified"),
                        },
                        cx,
                    ),
                    Err(e) => s.set_status(format!("{model}: {e}"), cx),
                }
                s.scan_plugins(cx);
            },
            cx,
        );
    }

    /// The model the Segment tool uses.
    pub fn set_ml_model(&mut self, id: String, cx: &mut Context<Self>) {
        self.update_prefs(|p| p.ml_model = Some(id), cx);
    }

    /// Segments the region of `job` with the chosen model; the regions become annotations.
    /// With `through`, the object is then followed through the planes above and below.
    pub fn segment(
        &mut self,
        job: super::super::ml::SegmentJob,
        through: Option<super::super::ml::ZRun>,
        cx: &mut Context<Self>,
    ) {
        let Some((program, model, installed)) = self.ml.segmenter(self.prefs.ml_model.as_deref()) else {
            if !self.ml.scanned {
                self.scan_plugins(cx);
            }
            return self.set_status("No segmentation model: install the SAM plugin (Settings → Models)", cx);
        };
        if !installed {
            return self.set_status(format!("{model} is not installed yet (Settings → Models → Install)"), cx);
        }
        if self.ml.busy.is_some() {
            return self.set_status("The model is still working on the last click", cx);
        }
        self.ml.busy = Some((format!("Segmenting with {model}"), None));
        cx.notify();
        let server = self.ml.server(&program);
        let task = cx.background_spawn(async move {
            let r = super::super::ml::segment(&server, &program, &model, &job, &mut |_, _| {});
            (r, job)
        });
        cx.spawn(async move |this, cx| {
            let (r, job) = task.await;
            let _ = this.update(cx, |s, cx| {
                s.ml.busy = None;
                match r {
                    Ok((shapes, score, res)) => {
                        let n = shapes.len();
                        let annotations = shapes
                            .iter()
                            .cloned()
                            .map(|shape| Annotation {
                                id: String::new(),
                                image: job.image.clone(),
                                shape,
                                class: job.class.clone(),
                                note: String::new(),
                                z: job.z,
                            })
                            .collect();
                        if s.execute(Command::AddAnnotations { annotations }, cx).is_ok() {
                            let enc = if res.encode_ms > 0.0 {
                                format!("view encoded in {:.0} ms, ", res.encode_ms)
                            } else {
                                String::new()
                            };
                            s.set_status(
                                format!(
                                    "{n} region(s) of {} (score {score:.2}; {enc}mask in {:.0} ms)",
                                    job.class, res.decode_ms
                                ),
                                cx,
                            );
                            if let Some(run) = through {
                                s.carry_through_z(job, shapes, run, cx);
                            }
                        }
                    }
                    Err(e) => s.set_status(format!("Segment: {e}"), cx),
                }
                cx.notify();
            });
        })
        .detach();
    }

    /// Follows a segmented object through the other planes (in the background); every plane it is
    /// found on adds its regions, all in one undo step.
    pub(super) fn carry_through_z(
        &mut self,
        job: super::super::ml::SegmentJob,
        first: Vec<crate::domain::annotation::Shape>,
        run: super::super::ml::ZRun,
        cx: &mut Context<Self>,
    ) {
        let Some((program, model, true)) = self.ml.segmenter(self.prefs.ml_model.as_deref()) else { return };
        self.ml.busy = Some(("Following it through z".into(), None));
        cx.notify();
        let server = self.ml.server(&program);
        let (tx, rx) = async_channel::unbounded::<usize>();
        let task = cx.background_spawn(async move {
            let r = super::super::ml::carry_through_z(&server, &program, &model, &job, &first, &run, &mut |n| {
                let _ = tx.try_send(n);
            });
            (r, job)
        });
        cx.spawn(async move |this, cx| {
            while let Ok(n) = rx.recv().await {
                let alive = this.update(cx, |s, cx| {
                    s.ml.busy = Some((format!("Following it through z: {n} plane(s)"), None));
                    cx.notify();
                });
                if alive.is_err() {
                    return;
                }
            }
        })
        .detach();
        cx.spawn(async move |this, cx| {
            let (r, job) = task.await;
            let _ = this.update(cx, |s, cx| {
                s.ml.busy = None;
                match r {
                    Ok(planes) if planes.is_empty() => {
                        s.set_status("Through z: the object is not on the next planes (or the model is unsure)", cx)
                    }
                    Ok(planes) => {
                        let (lo, hi) = planes.iter().fold((usize::MAX, 0), |(lo, hi), (z, _)| (lo.min(*z), hi.max(*z)));
                        let n = planes.len();
                        let annotations: Vec<Annotation> = planes
                            .into_iter()
                            .flat_map(|(z, shapes)| shapes.into_iter().map(move |shape| (z, shape)))
                            .map(|(z, shape)| Annotation {
                                id: String::new(),
                                image: job.image.clone(),
                                shape,
                                class: job.class.clone(),
                                note: String::new(),
                                z: Some(z),
                            })
                            .collect();
                        if s.execute(Command::AddAnnotations { annotations }, cx).is_ok() {
                            s.set_status(format!("Followed through {n} more plane(s), z {lo}–{hi}"), cx);
                        }
                    }
                    Err(e) => s.set_status(format!("Through z: {e}"), cx),
                }
                cx.notify();
            });
        })
        .detach();
    }
}
