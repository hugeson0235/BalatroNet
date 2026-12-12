//! CPU implementation of the target encoder's linear, SiLU and dot product.
//! Avoids a dense float conversion of every sparse row and broadcasting the
//! entire query to every alternative. All 32 channels and every move are used.
use crate::features::{Features, WIDTH};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::types::PyByteArray;
use rayon::prelude::*;
use wide::{f32x16 as Lane, u8x64};

const INPUT: usize = WIDTH - 2;
const EMBED: usize = INPUT + 1;
const QUERIES: usize = EMBED + jackdaw_data::CENTERS.len() + 1;
const BLOCK: usize = 64;
type Row = [f32; 32];

// Normal-range specialization of wide 1.7.1 f32x16::exp (MIT, see
// THIRD_PARTY_NOTICES.md). The range check proves the reduced binary
// exponent fits in a normal f32. Keep the same arithmetic and fall back
// to the full path for large magnitudes, infinities and NaNs.
#[cold]
#[inline(never)]
fn full_exp(x: Lane) -> Lane {
    x.exp()
}

#[inline]
fn ordinary_exp(t: Lane) -> Lane {
    if !t.abs().simd_lt(Lane::splat(80.)).all() {
        return full_exp(t);
    }
    let r = (t * Lane::LOG2_E).round_ties_even();
    let x = r.mul_neg_add(Lane::splat(0.6933594), t);
    let x = r.mul_neg_add(Lane::splat(-2.1219444e-4), x);
    let x2 = x * x;
    let a = Lane::splat(1. / 6.).mul_add(x, Lane::splat(1. / 2.));
    let b = Lane::splat(1. / 120.).mul_add(x, Lane::splat(1. / 24.));
    let c = Lane::splat(1. / 5040.).mul_add(x, Lane::splat(1. / 720.));
    let poly = b.mul_add(x2, c.mul_add(x2 * x2, a));
    let scale: Lane = bytemuck::cast((r.fast_trunc_int() + wide::i32x16::splat(127)) << 23);
    (poly.mul_add(x2, x) + Lane::ONE) * scale
}

#[derive(Clone, Copy, Default)]
struct V(Lane, Lane);
impl V {
    #[inline]
    fn from_row(row: Row) -> Self {
        let [a, b] = bytemuck::cast(row);
        V(a, b)
    }
    #[inline]
    fn row(self) -> Row {
        bytemuck::cast([self.0, self.1])
    }
    #[inline]
    fn add(&mut self, x: Self) {
        self.0 += x.0;
        self.1 += x.1;
    }
    #[inline]
    fn madd(&mut self, x: Self, f: f32) {
        let s = Lane::splat(f);
        self.0 = x.0.mul_add(s, self.0);
        self.1 = x.1.mul_add(s, self.1);
    }
    #[inline]
    fn dot(self, x: Self) -> f32 {
        (self.0 * x.0 + self.1 * x.1).reduce_add()
    }
    #[inline]
    fn mul(self, x: Self) -> Self {
        V(self.0 * x.0, self.1 * x.1)
    }
    #[inline]
    fn sigmoid(self) -> Self {
        let one = Lane::ONE;
        Self(
            one / (one + ordinary_exp(-self.0)),
            one / (one + ordinary_exp(-self.1)),
        )
    }
}

#[inline]
fn active(row: &Features, mut apply: impl FnMut(usize, f32)) {
    let mut mask = u8x64::new(*row).simd_ne(u8x64::ZERO).to_bitmask() & ((1 << INPUT) - 1);
    while mask != 0 {
        let i = mask.trailing_zeros() as usize;
        apply(i, f32::from(row[i]) * (1. / 64.));
        mask &= mask - 1;
    }
}

#[inline]
fn identity(row: &Features) -> usize {
    u16::from_le_bytes([row[INPUT], row[INPUT + 1]]) as usize
}

fn read_rows(bytes: &[u8], size: usize) -> PyResult<Vec<V>> {
    if bytes.len() != size * size_of::<Row>() {
        return Err(PyValueError::new_err("Incorrect vector shape"));
    }
    Ok(bytes
        .as_chunks::<{ size_of::<Row>() }>()
        .0
        .iter()
        .map(|x| V::from_row(bytemuck::pod_read_unaligned(x)))
        .collect())
}
fn read_targets(bytes: &[u8], size: usize) -> PyResult<&[Features]> {
    if bytes.len() != size * WIDTH {
        return Err(PyValueError::new_err("Incorrect number of targets"));
    }
    let rows = bytes.as_chunks::<WIDTH>().0;
    if rows.iter().any(|f| identity(f) >= QUERIES - EMBED) {
        return Err(PyValueError::new_err("Invalid target ID"));
    }
    Ok(rows)
}

#[derive(Clone, Copy)]
struct Group {
    start: usize,
    end: usize,
    pick: usize,
}

fn groups(bytes: &[u8], counts: &[usize], choices: Option<&[usize]>) -> PyResult<Vec<Group>> {
    if counts.is_empty() || counts.contains(&0) || choices.is_some_and(|p| p.len() != counts.len())
    {
        return Err(PyValueError::new_err("Invalid group count"));
    }
    let mut offset = 0usize;
    let mut out = Vec::with_capacity(counts.len());
    for (i, &n) in counts.iter().enumerate() {
        let p = choices.map_or(0, |x| x[i]);
        if p >= n {
            return Err(PyValueError::new_err("Invalid choice"));
        }
        let end = offset
            .checked_add(n)
            .filter(|&v| v <= bytes.len() / WIDTH)
            .ok_or_else(|| PyValueError::new_err("Missing target row"))?;
        out.push(Group {
            start: offset,
            end,
            pick: p,
        });
        offset = end;
    }
    read_targets(bytes, offset)?;
    Ok(out)
}

/// One immutable, validated rollout shared by all shuffled minibatches.
#[pyclass(frozen, module = "barlatro._native")]
pub struct TargetTable {
    data: PyBackedBytes,
    groups: Vec<Group>,
}
#[pymethods]
impl TargetTable {
    #[new]
    fn new(data: PyBackedBytes, counts: Vec<usize>, choices: Vec<usize>) -> PyResult<Self> {
        let groups = groups(&data, &counts, Some(&choices))?;
        Ok(Self { data, groups })
    }
}

#[inline]
fn encode(row: &Features, weights: &[V]) -> (V, V) {
    let mut z = weights[INPUT];
    active(row, |i, x| z.madd(weights[i], x));
    z.add(weights[EMBED + identity(row)]);
    let s = z.sigmoid();
    let y = z.mul(s);
    (y, s)
}

#[derive(Default)]
struct Saved {
    activations: Vec<(V, V)>,
    jacobian: Vec<[f32; 2]>,
}
struct Output {
    picked: Vec<Row>,
    stats: Vec<[f32; 2]>,
    saved: Saved,
}

// Lower both segmented normalizations to the same stable log-softmax.
// d(log p[pick])/dz[i] = 1(i=pick) - p[i]
// dH/dz[i] = -p[i] * (log p[i] + H)
fn normalize(scores: &[f32], pick: usize, jacobian: &mut Vec<[f32; 2]>) -> [f32; 2] {
    if scores.len() == 1 {
        jacobian.push([0., 0.]);
        return [0., 0.];
    }
    let high = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let start = jacobian.len();
    let mut total = 0.;
    let mut moment = 0.;
    for &value in scores {
        let z = value - high;
        let e = z.exp();
        total += e;
        moment += e * z;
        jacobian.push([e, z]);
    }
    let expected = moment / total;
    let log_z = total.ln();
    for [dlog, dh] in &mut jacobian[start..] {
        let p = *dlog / total;
        *dlog = -p;
        *dh = p * (expected - *dh);
    }
    jacobian[start + pick][0] += 1.;
    [scores[pick] - high - log_z, log_z - expected]
}

fn forward(groups: &[Group], f: &[Features], weights: &[V], queries: &[V]) -> Output {
    let size = groups.iter().map(|g| g.end - g.start).sum::<usize>();
    let mut out = Output {
        picked: Vec::with_capacity(groups.len()),
        stats: Vec::with_capacity(groups.len()),
        saved: Saved {
            activations: Vec::with_capacity(size),
            jacobian: Vec::with_capacity(size),
        },
    };
    let mut scores = Vec::new();
    for (g, &q) in groups.iter().zip(queries) {
        scores.clear();
        let first = out.saved.activations.len();
        for row in &f[g.start..g.end] {
            let (y, s) = encode(row, weights);
            let deriv = V(s.0 + y.0 * (Lane::ONE - s.0), s.1 + y.1 * (Lane::ONE - s.1));
            out.saved.activations.push((y, deriv));
            scores.push(q.dot(y));
        }
        out.picked
            .push(out.saved.activations[first + g.pick].0.row());
        out.stats
            .push(normalize(&scores, g.pick, &mut out.saved.jacobian));
    }
    out
}

struct Gradients {
    params: Vec<V>,
    queries: Vec<Row>,
}
fn backward(
    groups: &[Group],
    f: &[Features],
    queries: &[V],
    saved: &Saved,
    stats: &[[f32; 2]],
    dy: &[V],
) -> Gradients {
    let mut params = vec![V::default(); QUERIES];
    let mut rows = Vec::with_capacity(groups.len());
    let mut n = 0;
    for (i, g) in groups.iter().enumerate() {
        let mut dq = V::default();
        let [dl, dh] = stats[i];
        let query = queries[i];
        for (j, row) in f[g.start..g.end].iter().enumerate() {
            let [a, b] = saved.jacobian[n];
            let ds = dl * a + dh * b;
            let (y, deriv) = saved.activations[n];
            n += 1;
            dq.madd(y, ds);
            let mut grad = if j == g.pick { dy[i] } else { V::default() };
            grad.madd(query, ds);
            let dz = grad.mul(deriv);
            active(row, |k, x| params[k].madd(dz, x));
            params[INPUT].add(dz);
            let id = identity(row);
            if id != 0 {
                params[EMBED + id].add(dz);
            }
        }
        rows.push(dq.row());
    }
    Gradients {
        params,
        queries: rows,
    }
}

#[pyclass(frozen, module = "barlatro._native")]
pub struct Cache {
    data: PyBackedBytes,
    groups: Vec<Group>,
    queries: Vec<V>,
    blocks: Vec<Saved>,
}
#[pyclass(frozen, module = "barlatro._native")]
pub struct TargetOps {
    pool: rayon::ThreadPool,
}

type ResultParts<'py> = (Bound<'py, PyByteArray>, Bound<'py, PyByteArray>, Cache);
#[pymethods]
impl TargetOps {
    #[new]
    fn new(threads: usize) -> PyResult<Self> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self { pool })
    }
    fn score<'py>(
        &self,
        py: Python<'py>,
        params: &[u8],
        features: &[u8],
        counts: Vec<usize>,
    ) -> PyResult<Bound<'py, PyByteArray>> {
        let groups = groups(features, &counts, None)?;
        let weights = read_rows(params, QUERIES + groups.len())?;
        let f = features.as_chunks::<WIDTH>().0;
        let blocks = self.pool.install(|| {
            groups
                .par_chunks(BLOCK)
                .zip(weights[QUERIES..].par_chunks(BLOCK))
                .map(|(block, queries)| {
                    let mut scores = Vec::with_capacity(block.last().unwrap().end - block[0].start);
                    for (g, &q) in block.iter().zip(queries) {
                        for row in &f[g.start..g.end] {
                            scores.push(q.dot(encode(row, &weights).0));
                        }
                    }
                    scores
                })
                .collect::<Vec<_>>()
        });
        Ok(PyByteArray::new(py, bytemuck::cast_slice(&blocks.concat())))
    }
    fn train<'py>(
        &self,
        py: Python<'py>,
        params: &[u8],
        table: &TargetTable,
        index: Vec<usize>,
    ) -> PyResult<ResultParts<'py>> {
        let size = index.len();
        if size == 0 || index.iter().any(|&i| i >= table.groups.len()) {
            return Err(PyValueError::new_err("Invalid target group index"));
        }
        let groups = index
            .into_iter()
            .map(|i| table.groups[i])
            .collect::<Vec<_>>();
        let mut weights = read_rows(params, QUERIES + size)?;
        let queries = weights.split_off(QUERIES);
        let f = table.data.as_chunks::<WIDTH>().0;
        let outputs = self.pool.install(|| {
            groups
                .par_chunks(BLOCK)
                .zip(queries.par_chunks(BLOCK))
                .map(|(g, q)| forward(g, f, &weights, q))
                .collect::<Vec<_>>()
        });
        let mut picked = Vec::with_capacity(size);
        let mut stats = Vec::with_capacity(size);
        let mut blocks = Vec::with_capacity(outputs.len());
        for out in outputs {
            picked.extend(out.picked);
            stats.extend(out.stats);
            blocks.push(out.saved);
        }
        Ok((
            PyByteArray::new(py, bytemuck::cast_slice(&picked)),
            PyByteArray::new(py, bytemuck::cast_slice(&stats)),
            Cache {
                data: table.data.clone_ref(py),
                groups,
                queries,
                blocks,
            },
        ))
    }
    fn backward<'py>(
        &self,
        py: Python<'py>,
        cache: &Cache,
        dy: &[u8],
        d_stats: &[u8],
    ) -> PyResult<Bound<'py, PyByteArray>> {
        let size = cache.groups.len();
        let f = cache.data.as_chunks::<WIDTH>().0;
        let dy = read_rows(dy, size)?;
        if d_stats.len() != size * 8 {
            return Err(PyValueError::new_err("Invalid group gradient"));
        }
        let stats = d_stats
            .as_chunks::<8>()
            .0
            .iter()
            .map(|x| bytemuck::pod_read_unaligned::<[f32; 2]>(x))
            .collect::<Vec<_>>();
        let chunks = self.pool.install(|| {
            cache
                .blocks
                .par_iter()
                .enumerate()
                .map(|(i, s)| {
                    let range = (i * BLOCK)..((i + 1) * BLOCK).min(size);
                    backward(
                        &cache.groups[range.clone()],
                        f,
                        &cache.queries[range.clone()],
                        s,
                        &stats[range.clone()],
                        &dy[range],
                    )
                })
                .collect::<Vec<_>>()
        });
        // Add the per-block gradients in a fixed order, independent of thread scheduling.
        let mut params = vec![V::default(); QUERIES];
        let mut rows = Vec::with_capacity(QUERIES + size);
        for block in &chunks {
            for (dst, src) in params.iter_mut().zip(&block.params) {
                dst.add(*src);
            }
        }
        rows.extend(params.into_iter().map(V::row));
        for b in chunks {
            rows.extend(b.queries);
        }
        Ok(PyByteArray::new(py, bytemuck::cast_slice(&rows)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigmoid_exp_matches_the_complete_wide_path() {
        for i in -1024..=1024 {
            let x = Lane::new(std::array::from_fn(|k| (16 * i + k as i32) as f32 / 180.));
            assert_eq!(ordinary_exp(x), x.exp(), "first value {}", i);
        }
    }
}
