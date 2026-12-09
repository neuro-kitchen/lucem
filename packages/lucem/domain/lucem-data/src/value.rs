//! What flows on an edge of a lucem pipeline: an image, a mask, labels (on the device), or a
//! table of measurements (on the host). Their names are the contract's shared types (`image`,
//! `mask`, `labels`, `table`, standard §1.3).

use lucem_core::cubecl::prelude::Client;
use lucem_core::memory::DeviceArray;
use lucem_ops::measure::regions::RegionFeatures;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// What flows along an edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PortType {
    /// Intensities (`f32`, one channel).
    Image,
    /// 0 / 1 per pixel.
    Mask,
    /// An object id per pixel (0: background).
    Labels,
    /// One row per object (measurements).
    Table,
    /// Channels of one plane (`C × Y × X`, f32): an RGB image, or a channel stack.
    Channels,
    /// Planes along z of one channel (`Z × Y × X`, f32).
    Volume,
}

impl PortType {
    pub fn name(self) -> &'static str {
        match self {
            PortType::Image => "image",
            PortType::Mask => "mask",
            PortType::Labels => "labels",
            PortType::Table => "table",
            PortType::Channels => "channels",
            PortType::Volume => "volume",
        }
    }
}

/// A value on the device (or, for tables, on the host).
#[derive(Clone)]
pub enum Value {
    Image(DeviceArray<f32>),
    Mask(DeviceArray<u32>),
    Labels(DeviceArray<u32>),
    Table(Vec<RegionFeatures>),
    /// `C × Y × X`.
    Channels(DeviceArray<f32>),
    /// `Z × Y × X`.
    Volume(DeviceArray<f32>),
}

impl Value {
    pub fn port(&self) -> PortType {
        match self {
            Value::Image(_) => PortType::Image,
            Value::Mask(_) => PortType::Mask,
            Value::Labels(_) => PortType::Labels,
            Value::Table(_) => PortType::Table,
            Value::Channels(_) => PortType::Channels,
            Value::Volume(_) => PortType::Volume,
        }
    }

    /// Whether it is a stack of planes (channels or z), each `Y × X`.
    pub fn is_stack(&self) -> bool {
        matches!(self, Value::Channels(_) | Value::Volume(_))
    }

    /// `(height, width)` of a raster value (of each plane, for a stack).
    pub fn dims(&self) -> Option<(usize, usize)> {
        let d = match self {
            Value::Image(a) | Value::Channels(a) | Value::Volume(a) => a.dims().to_vec(),
            Value::Mask(a) | Value::Labels(a) => a.dims().to_vec(),
            Value::Table(_) => return None,
        };
        match d.len() {
            2 => Some((d[0], d[1])),
            3 if self.is_stack() => Some((d[1], d[2])),
            _ => None,
        }
    }

    /// A stack's first plane as an image (`None` for anything else): what is shown of it.
    pub fn first_plane(&self, client: &Client) -> Result<Option<Value>, String> {
        let (Value::Channels(a) | Value::Volume(a)) = self else { return Ok(None) };
        let (h, w) = self.dims().ok_or("a stack of planes")?;
        let data = a.to_host_range(client, 0, h * w);
        DeviceArray::from_host(client, lucem_core::Shape::new([h, w]), data)
            .map(|p| Some(Value::Image(p)))
            .map_err(|e| e.to_string())
    }

    /// Planes in a stack (1 for a single plane).
    pub fn planes(&self) -> usize {
        match self {
            Value::Channels(a) | Value::Volume(a) => a.dims().first().copied().unwrap_or(1),
            _ => 1,
        }
    }

    /// A raster value's pixels as `f32` on the host (labels as their ids, masks 0 / 1; a stack's
    /// first plane, as it is shown).
    pub fn to_host(&self, client: &Client) -> Option<Vec<f32>> {
        match self {
            Value::Image(a) => Some(a.to_host(client)),
            Value::Channels(a) | Value::Volume(a) => {
                let (h, w) = self.dims()?;
                Some(a.to_host_range(client, 0, h * w))
            }
            Value::Mask(a) | Value::Labels(a) => Some(a.to_host(client).into_iter().map(|v| v as f32).collect()),
            Value::Table(_) => None,
        }
    }
}

impl PortType {
    /// Every port type, in the order the contract lists them.
    pub const ALL: [PortType; 6] =
        [PortType::Image, PortType::Mask, PortType::Labels, PortType::Table, PortType::Channels, PortType::Volume];

    /// Whether a port that takes `self` accepts `got`: the same kind, or a stack into an image
    /// port (the op runs plane by plane, as ImageJ's "process all slices").
    pub fn accepts(self, got: PortType) -> bool {
        self == got || (self == PortType::Image && matches!(got, PortType::Channels | PortType::Volume))
    }

    /// The contract's type of this port (a shared type: `image`, `mask`, `labels`, `table`).
    pub fn contract(self) -> kitchen_engine::PortType {
        kitchen_engine::PortType::new(self.name())
    }

    /// The port type a contract type names, if it is one of lucem's.
    pub fn of_contract(ty: &kitchen_engine::PortType) -> Option<PortType> {
        PortType::ALL.into_iter().find(|p| p.name() == ty.as_str())
    }
}
