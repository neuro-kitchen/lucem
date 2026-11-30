//! The wire protocol: each request is one QUIC bidirectional stream carrying a JSON request; the
//! answer is a length-prefixed JSON response, followed for a tile by its values (little-endian
//! `f32`) to the end of the stream.

use serde::{Deserialize, Serialize};

#[cfg(feature = "native")]
use crate::error::{StreamError, StreamResult};

/// TLS application protocol (ALPN): names the protocol and its version, so QUIC refuses peers
/// speaking another.
pub const ALPN: &[u8] = b"lucem-stream/1";
/// Largest JSON message either side accepts.
pub const MAX_MESSAGE_BYTES: usize = 1 << 20;
/// Largest tile a client accepts.
pub const MAX_TILE_BYTES: usize = 1 << 30;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "request", rename_all = "snake_case", deny_unknown_fields)]
pub enum Request {
    /// The images under the server's data folder.
    List,
    /// One image's description (`path` relative to the data folder).
    Info { path: String },
    Tile { path: String, level: usize, channel: usize, z: usize, tx: usize, ty: usize },
    /// Pairing a computer ([`crate::pairing`]): the rest of the exchange follows on the stream.
    Pair { hello: crate::pair::PairHello },
    /// A call to one of the server's plugins ([`crate::plugin`]): its id, the method, a JSON body.
    Plugin { plugin: String, method: String, body: serde_json::Value },
}

pub use lucem_io::description::{ChannelDisplay, ImageInfo};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "response", rename_all = "snake_case", deny_unknown_fields)]
pub enum Response {
    Images { paths: Vec<String> },
    Info { info: ImageInfo },
    /// The tile's values follow.
    Tile { width: usize, height: usize },
    Error { reason: String },
    /// A plugin's answer.
    Plugin { body: serde_json::Value },
}

/// A tile as received.
#[derive(Debug, Clone, PartialEq)]
pub struct TileData {
    pub width: usize,
    pub height: usize,
    pub data: Vec<f32>,
}

#[cfg(feature = "native")]
pub(crate) async fn write_message<T: Serialize>(send: &mut quinn::SendStream, message: &T) -> StreamResult<()> {
    let body = serde_json::to_vec(message)?;
    send.write_all(&(body.len() as u32).to_le_bytes()).await?;
    send.write_all(&body).await?;
    Ok(())
}

#[cfg(feature = "native")]
pub(crate) async fn read_message<T: for<'a> Deserialize<'a>>(recv: &mut quinn::RecvStream) -> StreamResult<T> {
    let mut len = [0u8; 4];
    recv.read_exact(&mut len).await?;
    let len = u32::from_le_bytes(len) as usize;
    if len > MAX_MESSAGE_BYTES {
        return Err(StreamError::TooLarge { len, max: MAX_MESSAGE_BYTES });
    }
    let mut body = vec![0u8; len];
    recv.read_exact(&mut body).await?;
    Ok(serde_json::from_slice(&body)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_with_unknown_fields_are_refused() {
        assert!(serde_json::from_str::<Request>(r#"{"request":"info","path":"a","x":1}"#).is_err());
        let t = serde_json::from_str::<Request>(r#"{"request":"tile","path":"a","level":0,"channel":0,"z":0,"tx":1,"ty":2}"#).unwrap();
        assert!(matches!(t, Request::Tile { tx: 1, ty: 2, .. }));
    }
}

pub use lucem_io::description::pyramid_parts;

/// How a served image's name starts: `lucem://<host:port>/<path inside the data folder>` (in a
/// page, the host is the page's server).
pub const REMOTE_SCHEME: &str = "lucem://";

/// Splits `lucem://<addr>/<path>` into the address and the path.
pub fn split_remote(name: &str) -> Option<(&str, &str)> {
    let rest = name.strip_prefix(REMOTE_SCHEME)?;
    let (addr, path) = rest.split_once('/')?;
    (!addr.is_empty() && !path.is_empty()).then_some((addr, path))
}

/// A served image's name.
pub fn remote_name(addr: &str, path: &str) -> String {
    format!("{REMOTE_SCHEME}{addr}/{path}")
}

pub use lucem_io::description::describe;
