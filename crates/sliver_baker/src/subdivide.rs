//! Rule 7A mesh subdivision with crack-free canonical midpoints and `ChordSliver` quality guard.
//!
//! Long architectural surfaces (e.g. 8 m Doom walls) are split down to `max_edge_len` (~2.0 m)
//! so per-vertex Gouraud shading (Variant 7A) has enough spatial resolution for flashlights
//! and static gradients. Because edge length and midpoint averaging are symmetric in IEEE-754,
//! adjacent triangles sharing an edge always agree bit-for-bit on splits (zero T-junctions).

/// Vertex attributes carried through subdivision.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SubdivVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

/// Single triangle before or after subdivision.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SubdivTriangle {
    pub v: [SubdivVertex; 3],
}

/// Subdivision parameters (Rule 7A).
#[derive(Debug, Clone, Copy)]
pub struct SubdivConfig {
    /// Maximum allowed edge length in meters (default `2.0`).
    pub max_edge_len: f32,
    /// Hard cap on refinement passes to guarantee bounded compile time (default `8`).
    pub max_passes: usize,
}

impl Default for SubdivConfig {
    fn default() -> Self {
        Self {
            max_edge_len: 2.0,
            max_passes: 8,
        }
    }
}

/// Quality audit report for sliver detection (`ChordSliver`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SliverReport {
    pub triangle_count: usize,
    pub sliver_count: usize,
    pub min_ratio: f32,
    pub max_edge_len: f32,
}

#[inline]
fn dist_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn midpoint(a: SubdivVertex, b: SubdivVertex) -> SubdivVertex {
    let nx = a.normal[0] + b.normal[0];
    let ny = a.normal[1] + b.normal[1];
    let nz = a.normal[2] + b.normal[2];
    let n_len_sq = nx * nx + ny * ny + nz * nz;
    let normal = if n_len_sq > 1e-12 {
        let inv = 1.0 / n_len_sq.sqrt();
        [nx * inv, ny * inv, nz * inv]
    } else {
        a.normal
    };

    SubdivVertex {
        pos: [
            (a.pos[0] + b.pos[0]) * 0.5,
            (a.pos[1] + b.pos[1]) * 0.5,
            (a.pos[2] + b.pos[2]) * 0.5,
        ],
        normal,
        uv: [(a.uv[0] + b.uv[0]) * 0.5, (a.uv[1] + b.uv[1]) * 0.5],
    }
}

/// Computes the `ChordSliver` aspect ratio: `altitude_to_longest / longest_edge`.
///
/// Returns `~0.866` for an equilateral triangle, `0.5` for a right isosceles triangle,
/// and approaches `0.0` for degenerate needle slivers.
#[inline]
pub fn chord_sliver_ratio(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f32 {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let bc = [c[0] - b[0], c[1] - b[1], c[2] - b[2]];

    let l0 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    let l1 = ac[0] * ac[0] + ac[1] * ac[1] + ac[2] * ac[2];
    let l2 = bc[0] * bc[0] + bc[1] * bc[1] + bc[2] * bc[2];
    let max_sq = l0.max(l1).max(l2);
    if max_sq <= 1e-12 {
        return 0.0;
    }

    let cr = cross3(ab, ac);
    let twice_area = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
    twice_area / max_sq
}

fn emit_one_edge_split(
    a: SubdivVertex,
    b: SubdivVertex,
    c: SubdivVertex,
    out: &mut Vec<SubdivTriangle>,
) {
    let m = midpoint(a, b);
    out.push(SubdivTriangle { v: [a, m, c] });
    out.push(SubdivTriangle { v: [m, b, c] });
}

/// Splits a triangle whose two edges `(a, b)` and `(c, a)` exceed `max_edge_len`.
///
/// Chooses the quad diagonal that maximizes the minimum `ChordSliver` ratio.
fn emit_two_edge_split(
    a: SubdivVertex,
    b: SubdivVertex,
    c: SubdivVertex,
    out: &mut Vec<SubdivTriangle>,
) {
    let m_ab = midpoint(a, b);
    let m_ca = midpoint(c, a);

    // Corner triangle at `a`
    out.push(SubdivTriangle { v: [a, m_ab, m_ca] });

    // Remaining CCW quad (m_ab, b, c, m_ca): compare both diagonals by ChordSliver quality
    let opt1_q = chord_sliver_ratio(m_ab.pos, b.pos, c.pos)
        .min(chord_sliver_ratio(m_ab.pos, c.pos, m_ca.pos));
    let opt2_q = chord_sliver_ratio(m_ab.pos, b.pos, m_ca.pos)
        .min(chord_sliver_ratio(b.pos, c.pos, m_ca.pos));

    if opt1_q >= opt2_q {
        out.push(SubdivTriangle { v: [m_ab, b, c] });
        out.push(SubdivTriangle { v: [m_ab, c, m_ca] });
    } else {
        out.push(SubdivTriangle { v: [m_ab, b, m_ca] });
        out.push(SubdivTriangle { v: [b, c, m_ca] });
    }
}

/// Subdivides all mesh triangles until every edge is `<= config.max_edge_len`
/// (or `config.max_passes` is reached), preserving winding order and avoiding T-junctions.
pub fn subdivide_mesh(triangles: &[SubdivTriangle], config: SubdivConfig) -> Vec<SubdivTriangle> {
    if triangles.is_empty() || config.max_edge_len <= 0.0 || config.max_passes == 0 {
        return triangles.to_vec();
    }

    let max_sq = config.max_edge_len * config.max_edge_len;
    let mut current = triangles.to_vec();
    let mut next = Vec::with_capacity(current.len() * 2);

    for _ in 0..config.max_passes {
        next.clear();
        let mut any_split = false;

        for tri in &current {
            let [v0, v1, v2] = tri.v;
            let s01 = dist_sq(v0.pos, v1.pos) > max_sq;
            let s12 = dist_sq(v1.pos, v2.pos) > max_sq;
            let s20 = dist_sq(v2.pos, v0.pos) > max_sq;

            match (s01, s12, s20) {
                (false, false, false) => next.push(*tri),
                (true, false, false) => {
                    any_split = true;
                    emit_one_edge_split(v0, v1, v2, &mut next);
                }
                (false, true, false) => {
                    any_split = true;
                    emit_one_edge_split(v1, v2, v0, &mut next);
                }
                (false, false, true) => {
                    any_split = true;
                    emit_one_edge_split(v2, v0, v1, &mut next);
                }
                (true, false, true) => {
                    any_split = true;
                    emit_two_edge_split(v0, v1, v2, &mut next);
                }
                (true, true, false) => {
                    any_split = true;
                    emit_two_edge_split(v1, v2, v0, &mut next);
                }
                (false, true, true) => {
                    any_split = true;
                    emit_two_edge_split(v2, v0, v1, &mut next);
                }
                (true, true, true) => {
                    any_split = true;
                    let m01 = midpoint(v0, v1);
                    let m12 = midpoint(v1, v2);
                    let m20 = midpoint(v2, v0);
                    next.push(SubdivTriangle { v: [v0, m01, m20] });
                    next.push(SubdivTriangle { v: [m01, v1, m12] });
                    next.push(SubdivTriangle { v: [m20, m12, v2] });
                    next.push(SubdivTriangle { v: [m01, m12, m20] });
                }
            }
        }

        std::mem::swap(&mut current, &mut next);
        if !any_split {
            break;
        }
    }

    current
}

/// Audits a mesh for needle slivers below `sliver_threshold` (recommended `0.05`).
pub fn audit_mesh_slivers(triangles: &[SubdivTriangle], sliver_threshold: f32) -> SliverReport {
    if triangles.is_empty() {
        return SliverReport {
            triangle_count: 0,
            sliver_count: 0,
            min_ratio: 1.0,
            max_edge_len: 0.0,
        };
    }

    let mut sliver_count = 0usize;
    let mut min_ratio = f32::INFINITY;
    let mut max_edge_sq = 0.0f32;

    for tri in triangles {
        let [a, b, c] = [tri.v[0].pos, tri.v[1].pos, tri.v[2].pos];
        let ratio = chord_sliver_ratio(a, b, c);
        if ratio < min_ratio {
            min_ratio = ratio;
        }
        if ratio < sliver_threshold {
            sliver_count += 1;
        }
        let e = dist_sq(a, b).max(dist_sq(b, c)).max(dist_sq(c, a));
        if e > max_edge_sq {
            max_edge_sq = e;
        }
    }

    SliverReport {
        triangle_count: triangles.len(),
        sliver_count,
        min_ratio,
        max_edge_len: max_edge_sq.sqrt(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vert(x: f32, y: f32, z: f32, u: f32, v: f32) -> SubdivVertex {
        SubdivVertex {
            pos: [x, y, z],
            normal: [0.0, 0.0, 1.0],
            uv: [u, v],
        }
    }

    #[test]
    fn doom_8m_wall_subdivides_within_2m_without_slivers_or_area_loss() {
        // 8 m x 2.5 m rectangular wall composed of 2 triangles
        let bl = vert(0.0, 0.0, 0.0, 0.0, 0.0);
        let br = vert(8.0, 0.0, 0.0, 4.0, 0.0);
        let tr = vert(8.0, 2.5, 0.0, 4.0, 1.25);
        let tl = vert(0.0, 2.5, 0.0, 0.0, 1.25);

        let wall = [
            SubdivTriangle { v: [bl, br, tr] },
            SubdivTriangle { v: [bl, tr, tl] },
        ];

        let sub = subdivide_mesh(&wall, SubdivConfig::default());
        let report = audit_mesh_slivers(&sub, 0.05);

        assert!(
            report.max_edge_len <= 2.001,
            "max edge was {}",
            report.max_edge_len
        );
        assert_eq!(report.sliver_count, 0, "min ratio was {}", report.min_ratio);

        // Verify total area and positive Z winding are preserved exactly
        let mut total_area = 0.0f32;
        for tri in &sub {
            let [a, b, c] = [tri.v[0].pos, tri.v[1].pos, tri.v[2].pos];
            let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let cr = cross3(ab, ac);
            assert!(cr[2] > 0.0, "winding flipped on subdivided triangle");
            total_area += 0.5 * cr[2];
        }
        assert!(
            (total_area - 20.0).abs() < 1e-4,
            "area drifted: {total_area}"
        );
    }

    #[test]
    fn shared_edge_splits_match_bit_for_bit_across_adjacent_triangles() {
        let a = vert(0.0, 0.0, 0.0, 0.0, 0.0);
        let b = vert(6.0, 0.0, 0.0, 3.0, 0.0);
        let c = vert(3.0, 1.0, 0.0, 1.5, 0.5);
        let d = vert(3.0, -1.0, 0.0, 1.5, -0.5);

        let t1 = subdivide_mesh(&[SubdivTriangle { v: [a, b, c] }], SubdivConfig::default());
        let t2 = subdivide_mesh(&[SubdivTriangle { v: [b, a, d] }], SubdivConfig::default());

        let mut seam1: Vec<u32> = t1
            .iter()
            .flat_map(|t| t.v.iter())
            .filter(|v| v.pos[1].abs() < 1e-6)
            .map(|v| v.pos[0].to_bits())
            .collect();
        let mut seam2: Vec<u32> = t2
            .iter()
            .flat_map(|t| t.v.iter())
            .filter(|v| v.pos[1].abs() < 1e-6)
            .map(|v| v.pos[0].to_bits())
            .collect();

        seam1.sort_unstable();
        seam1.dedup();
        seam2.sort_unstable();
        seam2.dedup();
        assert_eq!(seam1, seam2, "T-junction detected along shared edge");
    }
}
