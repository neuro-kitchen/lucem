//! lucem's helper: one runs in each of kitchen-web's helper workers (`helper-worker.js`) of a
//! page that runs alone. The engine hands it a chunk near the view (`helper_next` in
//! lucem-engine-web): where its bytes are (a picked `File`, or the site's URL) and how to decode
//! them; it answers the chunk's values, which the engine keeps with its decoded chunks. The same
//! decoding as a read's ([`lucem::io::decode_chunk_bytes`]).
#![cfg(target_family = "wasm")]

use js_sys::{Float32Array, Reflect};
use lucem::io::{ChunkCodec, decode_chunk_bytes};
use wasm_bindgen::prelude::*;

/// Runs the module's static constructors once, right after loading (`helper-worker.js` calls it;
/// as lucem-engine-web's).
#[unsafe(no_mangle)]
pub extern "C" fn _initialize() {
    unsafe extern "C" {
        fn __wasm_call_ctors();
    }
    // SAFETY: called once, before anything else in the module runs
    unsafe { __wasm_call_ctors() }
}

fn field(unit: &JsValue, name: &str) -> Result<JsValue, JsValue> {
    Reflect::get(unit, &JsValue::from_str(name))
}

fn text(unit: &JsValue, name: &str) -> Result<String, JsValue> {
    field(unit, name)?.as_string().ok_or_else(|| JsValue::from_str(&format!("{name} is missing")))
}

/// The chunk's stored bytes: its picked file, read with the worker's synchronous reader, or the
/// site's file (a synchronous request; a worker may make one). `None`: no such chunk.
fn bytes(unit: &JsValue) -> Result<Option<Vec<u8>>, JsValue> {
    let file = field(unit, "file")?;
    if let Ok(file) = file.dyn_into::<web_sys::File>() {
        let buffer = web_sys::FileReaderSync::new()?.read_as_array_buffer(&file)?;
        return Ok(Some(js_sys::Uint8Array::new(&buffer).to_vec()));
    }
    let url = text(unit, "url")?;
    let xhr = web_sys::XmlHttpRequest::new()?;
    xhr.open_with_async("GET", &url, false)?;
    xhr.set_response_type(web_sys::XmlHttpRequestResponseType::Arraybuffer);
    xhr.send()?;
    match xhr.status()? {
        200 => Ok(Some(js_sys::Uint8Array::new(&xhr.response()?).to_vec())),
        404 => Ok(None),
        s => Err(JsValue::from_str(&format!("{url}: HTTP {s}"))),
    }
}

/// One unit: `{id, file | url, compressor, dtype, bytes}` in, the chunk's values out (empty: no
/// such chunk, the engine reads it as the fill value).
#[wasm_bindgen]
pub fn help(unit: JsValue) -> Result<Float32Array, JsValue> {
    let codec = ChunkCodec {
        compressor: text(&unit, "compressor")?,
        dtype: text(&unit, "dtype")?,
        bytes: field(&unit, "bytes")?.as_f64().ok_or_else(|| JsValue::from_str("bytes is missing"))? as usize,
    };
    let Some(raw) = bytes(&unit)? else { return Ok(Float32Array::new_with_length(0)) };
    let values = decode_chunk_bytes(&raw, &codec).map_err(|e| JsValue::from_str(&e.to_string()))?;
    Ok(Float32Array::from(values.as_slice()))
}
