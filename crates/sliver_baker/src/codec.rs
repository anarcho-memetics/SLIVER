use std::fmt;

use crate::graph::LightGraph;

pub const MAGIC: [u8; 4] = *b"SLVG";
pub const VERSION: u16 = 1;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CodecError {
    BadMagic,
    UnsupportedVersion(u16),
    UnexpectedEof,
    TrailingBytes(usize),
    InvalidGraph(&'static str),
    NonFiniteFloat,
}

impl fmt::Display for CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadMagic => write!(f, "invalid magic header (expected SLVG)"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported format version: {v}"),
            Self::UnexpectedEof => write!(f, "unexpected end of input"),
            Self::TrailingBytes(n) => write!(f, "{n} trailing bytes at end of stream"),
            Self::InvalidGraph(msg) => write!(f, "invalid graph: {msg}"),
            Self::NonFiniteFloat => write!(f, "non-finite float (NaN or Inf) in stream"),
        }
    }
}

impl std::error::Error for CodecError {}

pub fn encode(graph: &LightGraph) -> Result<Vec<u8>, CodecError> {
    graph.validate().map_err(CodecError::InvalidGraph)?;

    let n = graph.num_nodes();
    let e = graph.num_edges();
    // Exact byte size for a single output allocation
    let byte_len = 16 + n * 44 + (n + 1) * 4 + e * 10;
    let mut out = Vec::with_capacity(byte_len);

    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // reserved flags
    out.extend_from_slice(&(n as u32).to_le_bytes());
    out.extend_from_slice(&(e as u32).to_le_bytes());

    write_f32_slice(&mut out, &graph.pos_x);
    write_f32_slice(&mut out, &graph.pos_y);
    write_f32_slice(&mut out, &graph.pos_z);
    write_f32_slice(&mut out, &graph.radius);
    write_f32_slice(&mut out, &graph.l_fixed_r);
    write_f32_slice(&mut out, &graph.l_fixed_g);
    write_f32_slice(&mut out, &graph.l_fixed_b);
    write_f32_slice(&mut out, &graph.dir_x);
    write_f32_slice(&mut out, &graph.dir_y);
    write_f32_slice(&mut out, &graph.dir_z);
    write_f32_slice(&mut out, &graph.l_dir);

    for &off in &graph.row_offsets {
        out.extend_from_slice(&off.to_le_bytes());
    }
    for &dst in &graph.edge_dst {
        out.extend_from_slice(&dst.to_le_bytes());
    }
    write_f32_slice(&mut out, &graph.edge_len);
    write_f32_slice(&mut out, &graph.edge_weight);

    Ok(out)
}

pub fn decode(bytes: &[u8]) -> Result<LightGraph, CodecError> {
    let mut r = Reader::new(bytes);

    let magic = r.read_bytes::<4>()?;
    if magic != MAGIC {
        return Err(CodecError::BadMagic);
    }
    let version = r.read_u16()?;
    if version != VERSION {
        return Err(CodecError::UnsupportedVersion(version));
    }
    let _flags = r.read_u16()?;
    let n = r.read_u32()? as usize;
    let e = r.read_u32()? as usize;

    if n > usize::from(u16::MAX) {
        return Err(CodecError::InvalidGraph("node count exceeds u16::MAX"));
    }

    let pos_x = r.read_f32_vec(n)?;
    let pos_y = r.read_f32_vec(n)?;
    let pos_z = r.read_f32_vec(n)?;
    let radius = r.read_f32_vec(n)?;
    let l_fixed_r = r.read_f32_vec(n)?;
    let l_fixed_g = r.read_f32_vec(n)?;
    let l_fixed_b = r.read_f32_vec(n)?;
    let dir_x = r.read_f32_vec(n)?;
    let dir_y = r.read_f32_vec(n)?;
    let dir_z = r.read_f32_vec(n)?;
    let l_dir = r.read_f32_vec(n)?;

    let row_offsets = r.read_u32_vec(n + 1)?;
    let edge_dst = r.read_u16_vec(e)?;
    let edge_len = r.read_f32_vec(e)?;
    let edge_weight = r.read_f32_vec(e)?;

    let leftover = r.remaining();
    if leftover != 0 {
        return Err(CodecError::TrailingBytes(leftover));
    }

    let graph = LightGraph {
        pos_x,
        pos_y,
        pos_z,
        radius,
        l_fixed_r,
        l_fixed_g,
        l_fixed_b,
        dir_x,
        dir_y,
        dir_z,
        l_dir,
        row_offsets,
        edge_dst,
        edge_len,
        edge_weight,
    };
    graph.validate().map_err(CodecError::InvalidGraph)?;
    Ok(graph)
}

fn write_f32_slice(out: &mut Vec<u8>, slice: &[f32]) {
    for &v in slice {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    fn read_bytes<const N: usize>(&mut self) -> Result<[u8; N], CodecError> {
        let end = self.pos.checked_add(N).ok_or(CodecError::UnexpectedEof)?;
        if end > self.data.len() {
            return Err(CodecError::UnexpectedEof);
        }
        let mut buf = [0u8; N];
        buf.copy_from_slice(&self.data[self.pos..end]);
        self.pos = end;
        Ok(buf)
    }

    fn read_u16(&mut self) -> Result<u16, CodecError> {
        Ok(u16::from_le_bytes(self.read_bytes::<2>()?))
    }

    fn read_u32(&mut self) -> Result<u32, CodecError> {
        Ok(u32::from_le_bytes(self.read_bytes::<4>()?))
    }

    fn read_f32(&mut self) -> Result<f32, CodecError> {
        let v = f32::from_le_bytes(self.read_bytes::<4>()?);
        if !v.is_finite() {
            return Err(CodecError::NonFiniteFloat);
        }
        Ok(v)
    }

    fn read_u16_vec(&mut self, count: usize) -> Result<Vec<u16>, CodecError> {
        if count.saturating_mul(2) > self.remaining() {
            return Err(CodecError::UnexpectedEof);
        }
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(self.read_u16()?);
        }
        Ok(out)
    }

    fn read_u32_vec(&mut self, count: usize) -> Result<Vec<u32>, CodecError> {
        if count.saturating_mul(4) > self.remaining() {
            return Err(CodecError::UnexpectedEof);
        }
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(self.read_u32()?);
        }
        Ok(out)
    }

    fn read_f32_vec(&mut self, count: usize) -> Result<Vec<f32>, CodecError> {
        if count.saturating_mul(4) > self.remaining() {
            return Err(CodecError::UnexpectedEof);
        }
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(self.read_f32()?);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::GraphBuilder;

    #[test]
    fn binary_roundtrip_is_bit_exact() {
        let mut b = GraphBuilder::new();
        let n0 = b.add_node([0.0, 1.0, 0.0]);
        let n1 = b.add_node([2.5, 1.0, 0.0]);
        let n2 = b.add_node([2.5, 1.0, 4.0]);
        b.add_undirected_edge(n0, n1, 1.0);
        b.add_undirected_edge(n1, n2, 0.35);

        let mut graph = b.build();
        graph.l_fixed_r = vec![0.7, 0.4, 0.12];
        graph.l_fixed_g = vec![0.6, 0.35, 0.10];
        graph.l_fixed_b = vec![0.4, 0.25, 0.15];
        graph.l_dir = vec![0.65, 0.30, 0.05];

        let encoded = encode(&graph).expect("encode ok");
        let decoded = decode(&encoded).expect("decode ok");
        assert_eq!(graph, decoded);
    }

    #[test]
    fn rejects_corrupt_header_and_truncation() {
        let b = GraphBuilder::new();
        let bytes = encode(&b.build()).expect("empty encode ok");

        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert_eq!(decode(&bad_magic), Err(CodecError::BadMagic));

        let mut bad_ver = bytes.clone();
        bad_ver[4] = 99;
        assert_eq!(decode(&bad_ver), Err(CodecError::UnsupportedVersion(99)));

        assert_eq!(
            decode(&bytes[..bytes.len() - 1]),
            Err(CodecError::UnexpectedEof)
        );

        let mut extra = bytes;
        extra.push(0);
        assert_eq!(decode(&extra), Err(CodecError::TrailingBytes(1)));
    }
}
