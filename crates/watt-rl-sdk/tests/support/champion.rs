//! The safetensors bytes of a synthetic `watt-train` champion, shared by the head tests
//! (`mind_heads.rs`) and the golden parity fixtures (`golden.rs`).

use std::fmt::Write as _;

/// `(name, shape, f32 data)`, row-major `[in, out]` like every exported weight.
pub type Tensor = (String, Vec<usize>, Vec<f32>);

/// Safetensors: `u64 LE` header length, the JSON header (`__metadata__` first, then the
/// tensors in the given order, back to back) and the little-endian `F32` data.
pub fn safetensors(meta: &[(String, String)], tensors: &[Tensor]) -> Vec<u8> {
    let mut hdr = String::from("{\"__metadata__\":{");
    for (i, (k, v)) in meta.iter().enumerate() {
        let sep = if i == 0 { "" } else { "," };
        let _ = write!(hdr, "{sep}\"{k}\":\"{v}\"");
    }
    hdr.push('}');
    let mut offset = 0usize;
    for (name, shape, data) in tensors {
        let dims: Vec<String> = shape.iter().map(ToString::to_string).collect();
        let end = offset + data.len() * 4;
        let _ = write!(
            hdr,
            ",\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{offset},{end}]}}",
            dims.join(",")
        );
        offset = end;
    }
    hdr.push('}');
    let mut out = (hdr.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(hdr.as_bytes());
    for (_, _, data) in tensors {
        for v in data {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}
