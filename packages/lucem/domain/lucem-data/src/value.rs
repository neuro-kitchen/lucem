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
}

impl PortType {
    pub fn name(self) -> &'static str {
        match self {
            PortType::Image => "image",
            PortType::Mask => "mask",
            PortType::Labels => "labels",
            PortType::Table => "table",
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
}

impl Value {
    pub fn port(&self) -> PortType {
        match self {
            Value::Image(_) => PortType::Image,
            Value::Mask(_) => PortType::Mask,
            Value::Labels(_) => PortType::Labels,
            Value::Table(_) => PortType::Table,
        }
    }

    /// `(height, width)` of a raster value.
    pub fn dims(&self) -> Option<(usize, usize)> {
        let d = match self {
            Value::Image(a) => a.dims().to_vec(),
            Value::Mask(a) | Value::Labels(a) => a.dims().to_vec(),
            Value::Table(_) => return None,
        };
        (d.len() == 2).then(|| (d[0], d[1]))
    }

    /// A raster value's pixels as `f32` on the host (labels as their ids, masks 0 / 1).
    pub fn to_host(&self, client: &Client) -> Option<Vec<f32>> {
        match self {
            Value::Image(a) => Some(a.to_host(client)),
            Value::Mask(a) | Value::Labels(a) => Some(a.to_host(client).into_iter().map(|v| v as f32).collect()),
            Value::Table(_) => None,
        }
    }
}

impl PortType {
    /// Every port type, in the order the contract lists them.
    pub const ALL: [PortType; 4] = [PortType::Image, PortType::Mask, PortType::Labels, PortType::Table];

    /// The contract's type of this port (a shared type: `image`, `mask`, `labels`, `table`).
    pub fn contract(self) -> kitchen_engine::PortType {
        kitchen_engine::PortType::new(self.name())
    }

    /// The port type a contract type names, if it is one of lucem's.
    pub fn of_contract(ty: &kitchen_engine::PortType) -> Option<PortType> {
        PortType::ALL.into_iter().find(|p| p.name() == ty.as_str())
    }
}
