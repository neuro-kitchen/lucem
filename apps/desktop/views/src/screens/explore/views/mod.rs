//! The views of an image beyond a single plane, chosen and combined as dsp-kitchen's time views:
//! - [`OrthoView`] ("2D"): the XY, XZ and YZ planes together, crossing at the store's 3D cursor;
//!   dragging in a plane moves the cursor, the wheel moves through the plane under the pointer,
//!   and the annotations show on all three planes;
//! - [`VolumeView`] ("3D"): the volume rendered on the device (`crate::view::render_volume_rgba`,
//!   every channel and every annotation class in one launch), at a coarse level while it turns
//!   and a finer one when it rests, with the box outline and the cursor drawn over it.
//!
//! Axis colours everywhere: x red, y green, z blue.

use std::cell::Cell;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use web_time::Instant;

use crate::view::{
    ChannelDisplay, OrbitCamera, VolumeChannel, VolumeClip, VolumeMode, VolumeQuality, bgra_image, composite_bgra,
    project_point, ray_midpoint_frac, render_volume_rgba_clipped, render_volume_rgba_cpu, unpack_bgra,
};
use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::{Disableable as _, Icon, Selectable as _, Sizable as _, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AppContext as _, Bounds, Context, Corners, Entity, Hsla, InteractiveElement as _, IntoElement, MouseButton,
    MouseDownEvent, MouseMoveEvent, MouseUpEvent, ParentElement as _, PathBuilder, Pixels, Render, RenderImage,
    ScrollDelta, ScrollEvent, Styled as _, Subscription, Task, Window, canvas, div, fill, point, px, size,
};
use lucem::io::{PlaneAxis, Pyramid};
use lucem_core::Shape;
use lucem_core::memory::DeviceArray;

use crate::data::labels::{ClassColor, plane_overlay, volume_labels};
use crate::data::store::{AppEvent, Store};
use crate::domain::annotation::Annotation;
use crate::ui::theme::{self, color};
use crate::ui::widgets::stepper;

/// Longest side of a plane drawn in the three-plane view.
const PLANE_SIDE: usize = 1024;
/// Longest side of the volume while it turns and when it rests.
const VOLUME_MOVING: usize = 96;
const VOLUME_RESTING: usize = 256;
const VOLUME_RESTING_HI: usize = 512;
/// Longest side of the volume when rendering on the CPU (e.g. in the browser).
const VOLUME_CPU_MOVING: usize = 64;
const VOLUME_CPU_RESTING: usize = 128;
/// Longest side of the image rendered while turning; at rest, 2 px per voxel up to the cap.
const IMAGE_MOVING: usize = 320;
const IMAGE_RESTING: usize = 1024;
const IMAGE_CPU_MOVING: usize = 200;
const IMAGE_CPU_RESTING: usize = 384;
/// Opacity of annotations over the planes.
const OVERLAY_ALPHA: f32 = 0.45;
/// Wheel pixels per plane.
const WHEEL_STEP: f32 = 24.0;

/// Axis colours: x, y, z.
const AXIS_X: [u8; 3] = [235, 92, 92];
const AXIS_Y: [u8; 3] = [92, 200, 120];
const AXIS_Z: [u8; 3] = [92, 156, 255];

mod ortho;
#[allow(unused_imports)]
pub use ortho::*;
mod volume;
#[allow(unused_imports)]
pub use volume::*;
