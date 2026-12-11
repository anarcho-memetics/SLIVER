//! Binary `.slvg` v1 container primitives, IEEE CRC-32, `LightGraph`, and `BakedVertex` codecs.
//! 100% safe Rust, zero external dependencies, little-endian wire format.

use crate::cluster::{ClusterData, ClusterDesc};
use crate::direct::BakedVertex;
use crate::graph::LightGraph;
use crate::lightmap::LightmapAtlas;
use crate::pvs::PvsData;
use crate::weights::{MAX_VERTEX_NODES, VertexBinding};
use std::fmt;

pub const SLVG_MAGIC: [u8; 4] = *b"SLVG";
pub const SLVG_VERSION: u16 = 1;
pub const SLVG_HEADER_LEN: usize = 32;

/// Header flag: archive includes optional prebuilt `BVHS` chunk.
pub const FLAG_HAS_BVH: u16 = 1 << 0;

pub const CHUNK_META: [u8; 4] = *b"META";
pub const CHUNK_TEXS: [u8; 4] = *b"TEXS";
pub const CHUNK_GEOM: [u8; 4] = *b"GEOM";
pub const CHUNK_COLL: [u8; 4] = *b"COLL";
pub const CHUNK_LGPH: [u8; 4] = *b"LGPH";
pub const CHUNK_BAKE: [u8; 4] = *b"BAKE";
pub const CHUNK_BVHS: [u8; 4] = *b"BVHS";
pub const CHUNK_LMAP: [u8; 4] = *b"LMAP";
pub const CHUNK_PVS: [u8; 4] = *b"PVS ";
pub const CHUNK_CLST: [u8; 4] = *b"CLST";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlvgError {
    UnexpectedEof,
    BadMagic([u8; 4]),
    UnsupportedVersion(u16),
    PayloadLengthMismatch { expected: u64, actual: usize },
    CrcMismatch { expected: u32, actual: u32 },
    MissingChunk([u8; 4]),
    TrailingData(usize),
    InvalidData(&'static str),
}

impl fmt::Display for SlvgError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedEof => write!(f, "unexpected end of .slvg data"),
            Self::BadMagic(m) => write!(f, "invalid .slvg magic: {m:?}"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported .slvg version: {v}"),
            Self::PayloadLengthMismatch { expected, actual } => {
                write!(
                    f,
                    "payload length mismatch: header={expected}, actual={actual}"
                )
            }
            Self::CrcMismatch { expected, actual } => {
                write!(
                    f,
                    "CRC-32 mismatch: expected=0x{expected:08x}, actual=0x{actual:08x}"
                )
            }
            Self::MissingChunk(tag) => {
                let name = std::str::from_utf8(tag).unwrap_or("????");
                write!(f, "missing required .slvg chunk: {name}")
            }
            Self::TrailingData(n) => write!(f, "{n} unexpected trailing bytes in chunk"),
            Self::InvalidData(msg) => write!(f, "invalid .slvg data: {msg}"),
        }
    }
}

impl std::error::Error for SlvgError {}

/// Standard IEEE 802.3 CRC-32 (reflected polynomial `0xEDB88320`).
pub fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Little-endian binary writer for chunk payloads.
#[derive(Debug, Default)]
pub struct SlvgWriter {
    buf: Vec<u8>,
}

impl SlvgWriter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }

    pub fn into_bytes(self) -> Vec<u8> {
        self.buf
    }

    #[inline]
    pub fn write_u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    #[inline]
    pub fn write_u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_f32(&mut self, v: f32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn write_bytes(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    pub fn write_str(&mut self, s: &str) -> Result<(), SlvgError> {
        let len = u32::try_from(s.len()).map_err(|_| SlvgError::InvalidData("string too long"))?;
        self.write_u32(len);
        self.write_bytes(s.as_bytes());
        Ok(())
    }

    pub fn write_u16_slice(&mut self, vals: &[u16]) {
        self.buf.reserve(vals.len() * 2);
        for &v in vals {
            self.write_u16(v);
        }
    }

    pub fn write_u32_slice(&mut self, vals: &[u32]) {
        self.buf.reserve(vals.len() * 4);
        for &v in vals {
            self.write_u32(v);
        }
    }

    pub fn write_f32_slice(&mut self, vals: &[f32]) {
        self.buf.reserve(vals.len() * 4);
        for &v in vals {
            self.write_f32(v);
        }
    }
}

/// Bounds-checked little-endian binary reader (validates byte budget before allocating).
pub struct SlvgReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> SlvgReader<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    #[inline]
    pub fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    pub fn read_exact(&mut self, len: usize) -> Result<&'a [u8], SlvgError> {
        let end = self.pos.checked_add(len).ok_or(SlvgError::UnexpectedEof)?;
        if end > self.bytes.len() {
            return Err(SlvgError::UnexpectedEof);
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    #[inline]
    pub fn read_u8(&mut self) -> Result<u8, SlvgError> {
        Ok(self.read_exact(1)?[0])
    }

    #[inline]
    pub fn read_u16(&mut self) -> Result<u16, SlvgError> {
        let s = self.read_exact(2)?;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    }

    #[inline]
    pub fn read_u32(&mut self) -> Result<u32, SlvgError> {
        let s = self.read_exact(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    #[inline]
    pub fn read_u64(&mut self) -> Result<u64, SlvgError> {
        let s = self.read_exact(8)?;
        Ok(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }

    #[inline]
    pub fn read_f32(&mut self) -> Result<f32, SlvgError> {
        let s = self.read_exact(4)?;
        Ok(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    pub fn read_str(&mut self) -> Result<String, SlvgError> {
        let len = self.read_u32()? as usize;
        let raw = self.read_exact(len)?;
        std::str::from_utf8(raw)
            .map(ToOwned::to_owned)
            .map_err(|_| SlvgError::InvalidData("invalid UTF-8 string"))
    }

    pub fn read_u16_vec(&mut self, count: usize) -> Result<Vec<u16>, SlvgError> {
        let byte_len = count.checked_mul(2).ok_or(SlvgError::UnexpectedEof)?;
        let raw = self.read_exact(byte_len)?;
        let mut out = Vec::with_capacity(count);
        for &chunk in raw.as_chunks::<2>().0 {
            out.push(u16::from_le_bytes(chunk));
        }
        Ok(out)
    }

    pub fn read_u32_vec(&mut self, count: usize) -> Result<Vec<u32>, SlvgError> {
        let byte_len = count.checked_mul(4).ok_or(SlvgError::UnexpectedEof)?;
        let raw = self.read_exact(byte_len)?;
        let mut out = Vec::with_capacity(count);
        for &chunk in raw.as_chunks::<4>().0 {
            out.push(u32::from_le_bytes(chunk));
        }
        Ok(out)
    }

    pub fn read_f32_vec(&mut self, count: usize) -> Result<Vec<f32>, SlvgError> {
        let byte_len = count.checked_mul(4).ok_or(SlvgError::UnexpectedEof)?;
        let raw = self.read_exact(byte_len)?;
        let mut out = Vec::with_capacity(count);
        for &chunk in raw.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(chunk));
        }
        Ok(out)
    }

    pub fn finish(&self) -> Result<(), SlvgError> {
        let rem = self.remaining();
        if rem != 0 {
            return Err(SlvgError::TrailingData(rem));
        }
        Ok(())
    }
}

/// Assembles a complete `.slvg` v1 file with 32-byte header, chunk framing, and CRC-32.
pub struct SlvgArchiveWriter {
    flags: u16,
    chunk_count: u32,
    payload: Vec<u8>,
}

impl SlvgArchiveWriter {
    pub fn new(flags: u16) -> Self {
        Self {
            flags,
            chunk_count: 0,
            payload: Vec::new(),
        }
    }

    pub fn push_chunk(&mut self, tag: [u8; 4], body: &[u8]) -> Result<(), SlvgError> {
        let len =
            u32::try_from(body.len()).map_err(|_| SlvgError::InvalidData("chunk too large"))?;
        self.payload.extend_from_slice(&tag);
        self.payload.extend_from_slice(&len.to_le_bytes());
        self.payload.extend_from_slice(body);
        self.chunk_count = self
            .chunk_count
            .checked_add(1)
            .ok_or(SlvgError::InvalidData("too many chunks"))?;
        Ok(())
    }

    pub fn finish(self) -> Vec<u8> {
        let checksum = crc32(&self.payload);
        let mut out = SlvgWriter::with_capacity(SLVG_HEADER_LEN + self.payload.len());
        out.write_bytes(&SLVG_MAGIC);
        out.write_u16(SLVG_VERSION);
        out.write_u16(self.flags);
        out.write_u32(self.chunk_count);
        out.write_u64(self.payload.len() as u64);
        out.write_u32(checksum);
        out.write_bytes(&[0u8; 8]);
        out.write_bytes(&self.payload);
        out.into_bytes()
    }
}

/// Verified view over the chunks of a `.slvg` v1 file.
pub struct SlvgArchive<'a> {
    pub version: u16,
    pub flags: u16,
    chunks: Vec<([u8; 4], &'a [u8])>,
}

impl<'a> SlvgArchive<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self, SlvgError> {
        if bytes.len() < SLVG_HEADER_LEN {
            return Err(SlvgError::UnexpectedEof);
        }
        let mut hdr = SlvgReader::new(&bytes[..SLVG_HEADER_LEN]);
        let magic_s = hdr.read_exact(4)?;
        let magic = [magic_s[0], magic_s[1], magic_s[2], magic_s[3]];
        if magic != SLVG_MAGIC {
            return Err(SlvgError::BadMagic(magic));
        }
        let version = hdr.read_u16()?;
        if version != SLVG_VERSION {
            return Err(SlvgError::UnsupportedVersion(version));
        }
        let flags = hdr.read_u16()?;
        let chunk_count = hdr.read_u32()? as usize;
        let payload_len = hdr.read_u64()?;
        let expected_crc = hdr.read_u32()?;
        let _reserved = hdr.read_exact(8)?;

        let payload = &bytes[SLVG_HEADER_LEN..];
        if payload.len() as u64 != payload_len {
            return Err(SlvgError::PayloadLengthMismatch {
                expected: payload_len,
                actual: payload.len(),
            });
        }
        let actual_crc = crc32(payload);
        if actual_crc != expected_crc {
            return Err(SlvgError::CrcMismatch {
                expected: expected_crc,
                actual: actual_crc,
            });
        }

        let max_possible_chunks = payload.len() / 8;
        if chunk_count > max_possible_chunks {
            return Err(SlvgError::UnexpectedEof);
        }
        let mut chunks = Vec::with_capacity(chunk_count);
        let mut r = SlvgReader::new(payload);
        for _ in 0..chunk_count {
            let t = r.read_exact(4)?;
            let tag = [t[0], t[1], t[2], t[3]];
            let len = r.read_u32()? as usize;
            let body = r.read_exact(len)?;
            chunks.push((tag, body));
        }
        r.finish()?;

        Ok(Self {
            version,
            flags,
            chunks,
        })
    }

    pub fn chunks(&self) -> &[([u8; 4], &'a [u8])] {
        &self.chunks
    }

    pub fn chunk(&self, tag: [u8; 4]) -> Option<&'a [u8]> {
        self.chunks.iter().find(|(t, _)| *t == tag).map(|(_, b)| *b)
    }

    pub fn require_chunk(&self, tag: [u8; 4]) -> Result<&'a [u8], SlvgError> {
        self.chunk(tag).ok_or(SlvgError::MissingChunk(tag))
    }
}

/// Encodes a validated `LightGraph` into the `LGPH` chunk body.
pub fn encode_light_graph(graph: &LightGraph) -> Result<Vec<u8>, SlvgError> {
    graph.validate().map_err(SlvgError::InvalidData)?;
    let n = graph.num_nodes();
    let e = graph.num_edges();
    let cap = 8 + n * 11 * 4 + (n + 1) * 4 + e * (2 + 8);
    let mut w = SlvgWriter::with_capacity(cap);
    w.write_u32(n as u32);
    w.write_u32(e as u32);
    w.write_f32_slice(&graph.pos_x);
    w.write_f32_slice(&graph.pos_y);
    w.write_f32_slice(&graph.pos_z);
    w.write_f32_slice(&graph.radius);
    w.write_f32_slice(&graph.l_fixed_r);
    w.write_f32_slice(&graph.l_fixed_g);
    w.write_f32_slice(&graph.l_fixed_b);
    w.write_f32_slice(&graph.dir_x);
    w.write_f32_slice(&graph.dir_y);
    w.write_f32_slice(&graph.dir_z);
    w.write_f32_slice(&graph.l_dir);
    w.write_u32_slice(&graph.row_offsets);
    w.write_u16_slice(&graph.edge_dst);
    w.write_f32_slice(&graph.edge_len);
    w.write_f32_slice(&graph.edge_weight);
    Ok(w.into_bytes())
}

/// Decodes and validates a `LightGraph` from the `LGPH` chunk body.
pub fn decode_light_graph(bytes: &[u8]) -> Result<LightGraph, SlvgError> {
    let mut r = SlvgReader::new(bytes);
    let n = r.read_u32()? as usize;
    let e = r.read_u32()? as usize;
    if n > usize::from(u16::MAX) {
        return Err(SlvgError::InvalidData("node count exceeds u16::MAX"));
    }

    let graph = LightGraph {
        pos_x: r.read_f32_vec(n)?,
        pos_y: r.read_f32_vec(n)?,
        pos_z: r.read_f32_vec(n)?,
        radius: r.read_f32_vec(n)?,
        l_fixed_r: r.read_f32_vec(n)?,
        l_fixed_g: r.read_f32_vec(n)?,
        l_fixed_b: r.read_f32_vec(n)?,
        dir_x: r.read_f32_vec(n)?,
        dir_y: r.read_f32_vec(n)?,
        dir_z: r.read_f32_vec(n)?,
        l_dir: r.read_f32_vec(n)?,
        row_offsets: r.read_u32_vec(n + 1)?,
        edge_dst: r.read_u16_vec(e)?,
        edge_len: r.read_f32_vec(e)?,
        edge_weight: r.read_f32_vec(e)?,
    };
    r.finish()?;
    graph.validate().map_err(SlvgError::InvalidData)?;
    Ok(graph)
}

/// Encodes `baked_tris` (`&[[BakedVertex; 3]]`) into the `BAKE` chunk body.
/// Only active binding slots (`0..binding.count`) are written.
pub fn encode_baked_tris(
    baked_tris: &[[BakedVertex; 3]],
    num_nodes: usize,
) -> Result<Vec<u8>, SlvgError> {
    let tri_count = u32::try_from(baked_tris.len())
        .map_err(|_| SlvgError::InvalidData("too many baked triangles"))?;
    let mut w = SlvgWriter::with_capacity(4 + baked_tris.len() * 3 * 32);
    w.write_u32(tri_count);

    for tri in baked_tris {
        for v in tri {
            let count = v.binding.count;
            if usize::from(count) > MAX_VERTEX_NODES {
                return Err(SlvgError::InvalidData(
                    "vertex binding count exceeds MAX_VERTEX_NODES",
                ));
            }
            w.write_f32(v.static_rgb[0]);
            w.write_f32(v.static_rgb[1]);
            w.write_f32(v.static_rgb[2]);
            w.write_u8(u8::from(v.upward_facing));
            w.write_u8(count);
            for k in 0..usize::from(count) {
                let node = v.binding.nodes[k];
                if usize::from(node) >= num_nodes {
                    return Err(SlvgError::InvalidData(
                        "vertex binding node index out of bounds",
                    ));
                }
                w.write_u16(node);
                w.write_f32(v.binding.weights[k]);
            }
        }
    }
    Ok(w.into_bytes())
}

/// Decodes and validates `baked_tris` from the `BAKE` chunk body.
pub fn decode_baked_tris(
    bytes: &[u8],
    num_nodes: usize,
) -> Result<Vec<[BakedVertex; 3]>, SlvgError> {
    let mut r = SlvgReader::new(bytes);
    let tri_count = r.read_u32()? as usize;
    // Minimum size per vertex is 14 bytes (3*f32 + upward u8 + count u8) => 42 B/tri.
    let min_bytes = tri_count.checked_mul(42).ok_or(SlvgError::UnexpectedEof)?;
    if r.remaining() < min_bytes {
        return Err(SlvgError::UnexpectedEof);
    }

    let mut out = Vec::with_capacity(tri_count);
    for _ in 0..tri_count {
        let mut tri = [BakedVertex {
            static_rgb: [0.0; 3],
            binding: VertexBinding::EMPTY,
            upward_facing: false,
        }; 3];
        for slot in &mut tri {
            let static_rgb = [r.read_f32()?, r.read_f32()?, r.read_f32()?];
            let upward_facing = match r.read_u8()? {
                0 => false,
                1 => true,
                _ => return Err(SlvgError::InvalidData("invalid upward_facing flag")),
            };
            let count = r.read_u8()?;
            if usize::from(count) > MAX_VERTEX_NODES {
                return Err(SlvgError::InvalidData(
                    "vertex binding count exceeds MAX_VERTEX_NODES",
                ));
            }
            let mut nodes = [0u16; MAX_VERTEX_NODES];
            let mut weights = [0.0f32; MAX_VERTEX_NODES];
            for k in 0..usize::from(count) {
                let node = r.read_u16()?;
                if usize::from(node) >= num_nodes {
                    return Err(SlvgError::InvalidData(
                        "vertex binding node index out of bounds",
                    ));
                }
                nodes[k] = node;
                weights[k] = r.read_f32()?;
            }
            *slot = BakedVertex {
                static_rgb,
                binding: VertexBinding {
                    nodes,
                    weights,
                    count,
                },
                upward_facing,
            };
        }
        out.push(tri);
    }
    r.finish()?;
    Ok(out)
}

/// Encodes a `LightmapAtlas` into the `LMAP` chunk body (RGB24 luxels + per-tri UVs).
pub fn encode_lightmap(atlas: &LightmapAtlas) -> Result<Vec<u8>, SlvgError> {
    let expected_px = atlas
        .width
        .checked_mul(atlas.height)
        .ok_or(SlvgError::InvalidData("lightmap dimensions overflow"))?;
    if atlas.luxels.len() != expected_px {
        return Err(SlvgError::InvalidData(
            "lightmap luxel buffer length mismatch",
        ));
    }
    let w_u32 = u32::try_from(atlas.width)
        .map_err(|_| SlvgError::InvalidData("lightmap width exceeds u32::MAX"))?;
    let h_u32 = u32::try_from(atlas.height)
        .map_err(|_| SlvgError::InvalidData("lightmap height exceeds u32::MAX"))?;
    let t_u32 = u32::try_from(atlas.tri_uvs.len())
        .map_err(|_| SlvgError::InvalidData("too many lightmap triangles"))?;

    let cap = 12 + expected_px * 3 + atlas.tri_uvs.len() * 24;
    let mut w = SlvgWriter::with_capacity(cap);
    w.write_u32(w_u32);
    w.write_u32(h_u32);
    w.write_u32(t_u32);
    for &px in &atlas.luxels {
        w.write_u8(((px >> 16) & 0xFF) as u8);
        w.write_u8(((px >> 8) & 0xFF) as u8);
        w.write_u8((px & 0xFF) as u8);
    }
    for uv3 in &atlas.tri_uvs {
        for uv in uv3 {
            w.write_f32(uv[0]);
            w.write_f32(uv[1]);
        }
    }
    Ok(w.into_bytes())
}

/// Decodes and validates a `LightmapAtlas` from the `LMAP` chunk body.
pub fn decode_lightmap(bytes: &[u8]) -> Result<LightmapAtlas, SlvgError> {
    let mut r = SlvgReader::new(bytes);
    let width = r.read_u32()? as usize;
    let height = r.read_u32()? as usize;
    let tri_count = r.read_u32()? as usize;
    if width == 0 || height == 0 || !width.is_power_of_two() {
        return Err(SlvgError::InvalidData("invalid lightmap atlas dimensions"));
    }
    let px_count = width.checked_mul(height).ok_or(SlvgError::UnexpectedEof)?;
    let rgb_len = px_count.checked_mul(3).ok_or(SlvgError::UnexpectedEof)?;
    let raw_rgb = r.read_exact(rgb_len)?;
    let mut luxels = Vec::with_capacity(px_count);
    for &rgb in raw_rgb.as_chunks::<3>().0 {
        luxels.push((u32::from(rgb[0]) << 16) | (u32::from(rgb[1]) << 8) | u32::from(rgb[2]));
    }
    let mut tri_uvs = Vec::with_capacity(tri_count);
    for _ in 0..tri_count {
        tri_uvs.push([
            [r.read_f32()?, r.read_f32()?],
            [r.read_f32()?, r.read_f32()?],
            [r.read_f32()?, r.read_f32()?],
        ]);
    }
    r.finish()?;
    Ok(LightmapAtlas {
        width,
        height,
        luxels,
        tri_uvs,
    })
}

/// Encodes a validated `PvsData` into the `PVS ` chunk body.
pub fn encode_pvs(pvs: &PvsData) -> Result<Vec<u8>, SlvgError> {
    pvs.validate().map_err(SlvgError::InvalidData)?;
    let cap = 40 + pvs.cell_to_row.len() * 4 + pvs.bitsets.len() * 8;
    let mut w = SlvgWriter::with_capacity(cap);
    w.write_f32(pvs.origin[0]);
    w.write_f32(pvs.origin[1]);
    w.write_f32(pvs.origin[2]);
    w.write_f32(pvs.cell_size_xz);
    w.write_f32(pvs.cell_size_y);
    w.write_u32(pvs.dims[0]);
    w.write_u32(pvs.dims[1]);
    w.write_u32(pvs.dims[2]);
    w.write_u32(pvs.tri_count);
    w.write_u32(pvs.active_cells);
    w.write_u32_slice(&pvs.cell_to_row);
    for &word in &pvs.bitsets {
        w.write_u64(word);
    }
    Ok(w.into_bytes())
}

/// Decodes and validates a `PvsData` from the `PVS ` chunk body.
pub fn decode_pvs(bytes: &[u8]) -> Result<PvsData, SlvgError> {
    let mut r = SlvgReader::new(bytes);
    let origin = [r.read_f32()?, r.read_f32()?, r.read_f32()?];
    let cell_size_xz = r.read_f32()?;
    let cell_size_y = r.read_f32()?;
    let dims = [r.read_u32()?, r.read_u32()?, r.read_u32()?];
    let tri_count = r.read_u32()?;
    let active_cells = r.read_u32()?;

    let grid_len = (dims[0] as usize)
        .checked_mul(dims[1] as usize)
        .and_then(|v| v.checked_mul(dims[2] as usize))
        .ok_or(SlvgError::InvalidData("PVS grid dimensions overflow"))?;
    let row_words = (tri_count as usize).div_ceil(64);
    let bit_words = (active_cells as usize)
        .checked_mul(row_words)
        .ok_or(SlvgError::InvalidData("PVS bitset size overflow"))?;

    let cell_to_row = r.read_u32_vec(grid_len)?;
    let bit_bytes = bit_words.checked_mul(8).ok_or(SlvgError::UnexpectedEof)?;
    let raw_bits = r.read_exact(bit_bytes)?;
    let mut bitsets = Vec::with_capacity(bit_words);
    for &chunk in raw_bits.as_chunks::<8>().0 {
        bitsets.push(u64::from_le_bytes(chunk));
    }
    r.finish()?;

    let pvs = PvsData {
        origin,
        cell_size_xz,
        cell_size_y,
        dims,
        tri_count,
        row_words,
        active_cells,
        cell_to_row,
        bitsets,
    };
    pvs.validate().map_err(SlvgError::InvalidData)?;
    Ok(pvs)
}

const CLST_VERSION: u16 = 1;
const CLST_DESC_BYTES: usize = 60;

/// Encodes a validated `ClusterData` into the optional `CLST` chunk body.
pub fn encode_clusters(data: &ClusterData) -> Result<Vec<u8>, SlvgError> {
    data.validate(data.tri_order.len())
        .map_err(SlvgError::InvalidData)?;
    let cluster_count = u32::try_from(data.clusters.len())
        .map_err(|_| SlvgError::InvalidData("too many clusters"))?;
    let tri_count = u32::try_from(data.tri_order.len())
        .map_err(|_| SlvgError::InvalidData("too many clustered triangles"))?;
    let cap = 12 + data.clusters.len() * CLST_DESC_BYTES + data.tri_order.len() * 4;
    let mut w = SlvgWriter::with_capacity(cap);
    w.write_u16(CLST_VERSION);
    w.write_u16(0);
    w.write_u32(cluster_count);
    w.write_u32(tri_count);
    for c in &data.clusters {
        w.write_f32_slice(&c.aabb_min);
        w.write_f32_slice(&c.aabb_max);
        w.write_f32_slice(&c.cone_apex);
        w.write_f32_slice(&c.cone_axis);
        w.write_f32(c.cone_cutoff_sq);
        w.write_u32(c.tri_start);
        w.write_u16(c.tri_count);
        w.write_u16(c.flags);
    }
    w.write_u32_slice(&data.tri_order);
    Ok(w.into_bytes())
}

/// Decodes and validates `ClusterData` from the optional `CLST` chunk body.
pub fn decode_clusters(bytes: &[u8], expected_tris: usize) -> Result<ClusterData, SlvgError> {
    let mut r = SlvgReader::new(bytes);
    let version = r.read_u16()?;
    if version != CLST_VERSION {
        return Err(SlvgError::InvalidData("unsupported CLST version"));
    }
    let _reserved = r.read_u16()?;
    let cluster_count = r.read_u32()? as usize;
    let tri_count = r.read_u32()? as usize;
    if tri_count != expected_tris {
        return Err(SlvgError::InvalidData("CLST tri_count does not match GEOM"));
    }
    let min_desc = cluster_count
        .checked_mul(CLST_DESC_BYTES)
        .ok_or(SlvgError::UnexpectedEof)?;
    let min_order = tri_count.checked_mul(4).ok_or(SlvgError::UnexpectedEof)?;
    if r.remaining() < min_desc.saturating_add(min_order) {
        return Err(SlvgError::UnexpectedEof);
    }

    let mut clusters = Vec::with_capacity(cluster_count);
    for _ in 0..cluster_count {
        let aabb_min = [r.read_f32()?, r.read_f32()?, r.read_f32()?];
        let aabb_max = [r.read_f32()?, r.read_f32()?, r.read_f32()?];
        let cone_apex = [r.read_f32()?, r.read_f32()?, r.read_f32()?];
        let cone_axis = [r.read_f32()?, r.read_f32()?, r.read_f32()?];
        let cone_cutoff_sq = r.read_f32()?;
        let tri_start = r.read_u32()?;
        let tri_count = r.read_u16()?;
        let flags = r.read_u16()?;
        clusters.push(ClusterDesc {
            aabb_min,
            aabb_max,
            cone_apex,
            cone_axis,
            cone_cutoff_sq,
            tri_start,
            tri_count,
            flags,
        });
    }
    let tri_order = r.read_u32_vec(tri_count)?;
    r.finish()?;

    let data = ClusterData {
        clusters,
        tri_order,
    };
    data.validate(expected_tris)
        .map_err(SlvgError::InvalidData)?;
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::GraphBuilder;

    #[test]
    fn crc32_matches_ieee_check_value() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn archive_roundtrip_and_corruption_detection() {
        let mut aw = SlvgArchiveWriter::new(FLAG_HAS_BVH);
        aw.push_chunk(CHUNK_META, b"E1M6").unwrap();
        aw.push_chunk(*b"FUTR", b"ignored-by-v1").unwrap();
        let mut bytes = aw.finish();

        let archive = SlvgArchive::parse(&bytes).unwrap();
        assert_eq!(archive.version, SLVG_VERSION);
        assert_eq!(archive.flags, FLAG_HAS_BVH);
        assert_eq!(archive.require_chunk(CHUNK_META).unwrap(), b"E1M6");
        assert_eq!(archive.chunk(CHUNK_GEOM), None);

        // Flip 1 bit in payload -> CRC mismatch.
        let last = bytes.len() - 1;
        bytes[last] ^= 0x01;
        assert!(matches!(
            SlvgArchive::parse(&bytes),
            Err(SlvgError::CrcMismatch { .. })
        ));
    }

    #[test]
    fn light_graph_roundtrip_is_bit_exact() {
        let mut gb = GraphBuilder::new();
        let a = gb.add_node([1.0, 2.0, -3.5]);
        let b = gb.add_node([4.0, 2.0, -3.5]);
        let c = gb.add_node([4.0, 2.0, 0.5]);
        gb.add_undirected_edge(a, b, 0.9);
        gb.add_undirected_edge(b, c, 0.75);
        let mut g = gb.build();
        g.l_fixed_r = vec![0.25, 0.5, 0.75];
        g.l_fixed_g = vec![0.1, 0.2, 0.3];
        g.l_fixed_b = vec![0.8, 0.4, 0.2];
        g.l_dir = vec![0.5, 0.6, 0.7];

        let encoded = encode_light_graph(&g).unwrap();
        let decoded = decode_light_graph(&encoded).unwrap();
        assert_eq!(decoded, g);
    }

    #[test]
    fn baked_tris_roundtrip_and_bounds_check() {
        let v0 = BakedVertex {
            static_rgb: [0.25, 0.5, 0.75],
            binding: VertexBinding {
                nodes: [0, 2, 0, 0],
                weights: [0.6, 0.4, 0.0, 0.0],
                count: 2,
            },
            upward_facing: true,
        };
        let v1 = BakedVertex {
            static_rgb: [0.1, 0.2, 0.3],
            binding: VertexBinding::EMPTY,
            upward_facing: false,
        };
        let tris = vec![[v0, v1, v0]];

        let bytes = encode_baked_tris(&tris, 3).unwrap();
        let decoded = decode_baked_tris(&bytes, 3).unwrap();
        assert_eq!(decoded, tris);

        // Node index 2 is out of bounds when num_nodes == 2.
        assert!(matches!(
            decode_baked_tris(&bytes, 2),
            Err(SlvgError::InvalidData(_))
        ));
    }

    #[test]
    fn pvs_roundtrip_is_bit_exact() {
        let pvs = PvsData {
            origin: [-3.0, 0.0, -3.0],
            cell_size_xz: 3.0,
            cell_size_y: 3.0,
            dims: [2, 1, 2],
            tri_count: 70,
            row_words: 2,
            active_cells: 2,
            cell_to_row: vec![0, crate::pvs::PVS_EMPTY_CELL, 1, crate::pvs::PVS_EMPTY_CELL],
            bitsets: vec![0xDEAD_BEEF_CAFE_BABE, 0x3F, 0x0123_4567_89AB_CDEF, 0x15],
        };
        let encoded = encode_pvs(&pvs).unwrap();
        let decoded = decode_pvs(&encoded).unwrap();
        assert_eq!(decoded, pvs);
    }
}
