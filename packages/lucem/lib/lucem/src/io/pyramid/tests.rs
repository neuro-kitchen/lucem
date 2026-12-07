/// A source that serves a plain gradient and counts its calls.
struct Gradient(std::sync::atomic::AtomicUsize);

impl super::TileSource for Gradient {
    fn tile(
        &self,
        level: usize,
        channel: usize,
        z: usize,
        tx: usize,
        ty: usize,
    ) -> Result<(usize, usize, Vec<f32>), String> {
        self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let (w, h) = (if tx == 2 { 4 } else { 8 }, if ty == 1 { 4 } else { 8 });
        Ok((
            w,
            h,
            (0..w * h).map(|i| (level * 1000 + channel * 100 + z * 10 + tx + ty) as f32 + i as f32 * 0.0).collect(),
        ))
    }
}

/// A source that cuts planes itself (a server).
struct Planes;

impl super::TileSource for Planes {
    fn tile(&self, _: usize, _: usize, _: usize, _: usize, _: usize) -> Result<(usize, usize, Vec<f32>), String> {
        Err("planes only".into())
    }
    fn plane(
        &self,
        _level: usize,
        _channel: usize,
        axis: super::PlaneAxis,
        index: usize,
    ) -> Option<Result<(usize, usize, Vec<f32>), String>> {
        Some(Ok((3, 2, vec![index as f32 + if axis == super::PlaneAxis::X { 100.0 } else { 0.0 }; 6])))
    }
}

#[test]
fn a_source_that_cuts_planes_is_asked_once_per_plane() {
    let level = super::LevelInfo {
        path: "remote".into(),
        width: 3,
        height: 3,
        tile_w: 1,
        tile_h: 1,
        downsample: 1.0,
        depth: 2,
        tile_d: 1,
        z_downsample: 1.0,
    };
    let channel =
        super::ChannelInfo { label: "c".into(), color: [255; 3], window: (0.0, 1.0), range: (0.0, 1.0), active: true };
    let py = super::Pyramid::from_source(
        "p",
        None,
        vec![level],
        vec![channel],
        None,
        None,
        "float32",
        std::sync::Arc::new(Planes),
    )
    .unwrap();
    let yz = py.read_plane(0, 0, super::PlaneAxis::X, 2).unwrap();
    assert_eq!((yz.width, yz.height, yz.data[0]), (3, 2, 102.0), "the source's own plane, no tile read");
}

#[test]
fn a_source_backs_a_pyramid_and_its_tiles_are_kept() {
    let level = |w, h, ds| super::LevelInfo {
        path: "remote".into(),
        width: w,
        height: h,
        tile_w: 8,
        tile_h: 8,
        downsample: ds,
        depth: 2,
        tile_d: 1,
        z_downsample: 1.0,
    };
    let channel = super::ChannelInfo {
        label: "dapi".into(),
        color: [0, 0, 255],
        window: (0.0, 10.0),
        range: (0.0, 65535.0),
        active: true,
    };
    let source = std::sync::Arc::new(Gradient(Default::default()));
    let py = super::Pyramid::from_source(
        "served",
        None,
        vec![level(20, 12, 1.0), level(10, 6, 2.0)],
        vec![channel],
        None,
        None,
        "uint16",
        source.clone(),
    )
    .unwrap();
    assert!(py.is_remote());
    let t = py.read_tile_at(0, 0, 1, 2, 1).unwrap();
    assert_eq!((t.width, t.height, t.data[0]), (4, 4, 13.0));
    py.read_tile_at(0, 0, 1, 2, 1).unwrap();
    assert_eq!(source.0.load(std::sync::atomic::Ordering::Relaxed), 1, "read once");
    // Regions assemble from the source's tiles as from a file's
    let r = py.read_region_at(0, 0, 0, 6, 6, 4, 4).unwrap();
    assert_eq!((r[0], r[15]), (0.0, 2.0));
    // A tile of the wrong size is refused
    let bad = super::Pyramid::from_source(
        "bad",
        None,
        vec![level(16, 16, 1.0)],
        py.channels.clone(),
        None,
        None,
        "uint16",
        source,
    )
    .unwrap();
    assert!(bad.read_tile_at(0, 0, 0, 0, 0).is_ok());
    assert!(bad.read_tile_at(0, 0, 0, 0, 1).is_err(), "8 × 4 where 8 × 8 was expected");
    assert!(
        super::Pyramid::from_source(
            "none",
            None,
            vec![],
            py.channels.clone(),
            None,
            None,
            "uint16",
            std::sync::Arc::new(Gradient(Default::default()))
        )
        .is_err()
    );
}

use super::*;

fn sample() -> Option<PathBuf> {
    let ws = Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(4)?.to_path_buf();
    let p = ws.join(".data/TDTNI1_P4_M_SAL_S1_stack.ome.zarr");
    p.exists().then_some(p)
}

#[test]
fn opens_the_sample_container_tile_by_tile() {
    let Some(p) = sample() else { return };
    let py = Pyramid::open(&p).unwrap();
    assert_eq!(py.levels.len(), 4);
    assert_eq!((py.width(), py.height()), (4063, 3050));
    assert_eq!(py.channels.len(), 2);
    assert_eq!(py.channels[0].label, "DAPI_deblur");
    assert_eq!(py.channels[1].color, [255, 0, 0]);
    let t = py.read_tile(0, 1, 3, 2).unwrap();
    assert_eq!((t.width, t.height), (4063 - 3 * 1024, 3050 - 2 * 1024));
    assert!(py.pixel_size_um.is_some());
    assert_eq!(py.level_for_zoom(1.0), 0);
    assert_eq!(py.level_for_zoom(0.25), 2);
}

#[test]
fn a_volume_reads_planes_along_every_axis() {
    let (d, h, w) = (6usize, 5usize, 4usize);
    let values: Vec<f32> = (0..d * h * w).map(|i| i as f32).collect();
    let info = vec![ChannelInfo {
        label: "a".into(),
        color: [255, 255, 255],
        window: (0.0, 1.0),
        range: (0.0, 1.0),
        active: true,
    }];
    let py = Pyramid::from_volume("v", info, vec![values], [d, h, w], None, None, "float32").unwrap();
    assert!(py.is_volume());
    let at = |z: usize, y: usize, x: usize| ((z * h + y) * w + x) as f32;
    assert_eq!(py.read_plane(0, 0, PlaneAxis::Z, 2).unwrap().data[7], at(2, 1, 3));
    let xz = py.read_plane(0, 0, PlaneAxis::Y, 3).unwrap();
    assert_eq!((xz.width, xz.height), (w, d));
    assert_eq!(xz.data[(4 * w) + 1], at(4, 3, 1));
    let yz = py.read_plane(0, 0, PlaneAxis::X, 1).unwrap();
    assert_eq!((yz.width, yz.height), (h, d));
    assert_eq!(yz.data[(5 * h) + 2], at(5, 2, 1));
    assert!(py.read_block(0, 0, [5, 0, 0], [2, 1, 1]).is_err(), "outside the level");
}

#[test]
fn metadata_that_leaves_the_container_or_lies_about_size_is_refused() {
    let root = std::env::temp_dir().join(format!("lucem-bad-zarr-{}", std::process::id()));
    fs::create_dir_all(root.join("0")).unwrap();
    fs::write(root.join(".zgroup"), r#"{"zarr_format":2}"#).unwrap();
    fs::write(root.join(".zattrs"), r#"{"multiscales":[{"axes":["y","x"],"datasets":[{"path":"../../etc"}]}]}"#)
        .unwrap();
    assert!(Pyramid::open_zarr(&root).unwrap_err().to_string().contains("leaves the container"));
    fs::write(root.join(".zattrs"), r#"{"multiscales":[{"axes":["y","x"],"datasets":[{"path":"0"}]}]}"#).unwrap();
    fs::write(
        root.join("0/.zarray"),
        r#"{"shape":[18446744073709551615,18446744073709551615],"chunks":[1,1],"dtype":"<f4"}"#,
    )
    .unwrap();
    assert!(Pyramid::open_zarr(&root).unwrap_err().to_string().contains("too large"));
    fs::write(root.join("0/.zarray"), r#"{"shape":[10,10],"chunks":[0,1],"dtype":"<f4"}"#).unwrap();
    assert!(Pyramid::open_zarr(&root).is_err(), "an empty chunk axis");
    fs::remove_dir_all(&root).unwrap();
}

/// `omero` `active: false` opens a channel hidden; a channel the file says nothing about is shown.
#[test]
fn channels_open_as_the_file_marks_them() {
    let root = std::env::temp_dir().join(format!("lucem-active-zarr-{}", std::process::id()));
    fs::create_dir_all(root.join("0")).unwrap();
    fs::write(root.join(".zgroup"), r#"{"zarr_format":2}"#).unwrap();
    fs::write(
        root.join(".zattrs"),
        r#"{"multiscales":[{"axes":["c","y","x"],"datasets":[{"path":"0"}]}],
        "omero":{"channels":[{"label":"DAPI","active":true},{"label":"CD3","active":false},{"label":"CD20"}]}}"#,
    )
    .unwrap();
    fs::write(root.join("0/.zarray"), r#"{"shape":[3,4,4],"chunks":[1,4,4],"dtype":"|u1","compressor":null,"fill_value":0,"order":"C","zarr_format":2}"#).unwrap();
    let py = Pyramid::open_zarr(&root).unwrap();
    let shown: Vec<(&str, bool)> = py.channels.iter().map(|c| (c.label.as_str(), c.active)).collect();
    assert_eq!(shown, [("DAPI", true), ("CD3", false), ("CD20", true)]);
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn memory_pyramid_halves_until_one_tile() {
    let img = crate::io::phantoms::generate_phantom(crate::io::phantoms::PhantomKind::FluorescenceNuclei, 1500, 1100);
    let py = Pyramid::from_loaded(img);
    assert!(py.levels.last().unwrap().width.max(py.levels.last().unwrap().height) <= MEMORY_TILE);
    let r = py.read_region(0, 0, 500, 500, 600, 30).unwrap();
    assert_eq!(r.len(), 600 * 30);
}
