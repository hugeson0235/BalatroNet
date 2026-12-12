//! CPU implementation of the target encoder's linear, SiLU and dot product.
//! Avoids a dense float conversion of every sparse row and broadcasting the
//! entire query to every alternative. All 32 channels and every move are used.
use crate::features::{Features, WIDTH};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyByteArray;
use rayon::prelude::*;
use wide::{f32x16 as Lane, u8x64};

const INPUT: usize = WIDTH - 2;
const EMBED: usize = INPUT + 1;
const QUERIES: usize = EMBED + jackdaw_data::CENTERS.len() + 1;
const BLOCK: usize = 64;
type Row = [f32; 32];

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
        Self(one / (one + (-self.0).exp()), one / (one + (-self.1).exp()))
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

struct Group {
    start: usize,
    end: usize,
    pick: Option<usize>,
    query: V,
}
struct Block {
    // Nonempty only when the autograd backward pass will need these values.
    cache: Vec<(V, V)>,
    logits: Vec<f32>,
    picked: Vec<Row>,
}
fn forward(groups: &[Group], features: &[Features], weights: &[V], training: bool) -> Block {
    let len = groups.last().unwrap().end - groups[0].start;
    let mut result = Block {
        cache: Vec::with_capacity(if training { len } else { 0 }),
        logits: Vec::with_capacity(len),
        picked: Vec::with_capacity(groups.len()),
    };
    let one = Lane::ONE;
    for g in groups {
        for (j, f) in features[g.start..g.end].iter().enumerate() {
            let mut z = weights[INPUT];
            active(f, |i, x| z.madd(weights[i], x));
            z.add(weights[EMBED + identity(f)]);
            let s = z.sigmoid();
            let y = z.mul(s);
            result.logits.push(g.query.dot(y));
            if training {
                let derivative = V(s.0 + y.0 * (one - s.0), s.1 + y.1 * (one - s.1));
                result.cache.push((y, derivative));
                if g.pick == Some(g.start + j) {
                    result.picked.push(y.row());
                }
            }
        }
    }
    result
}

struct Gradients {
    params: Vec<V>,
    queries: Vec<Row>,
}

fn backward(
    groups: &[Group],
    features: &[Features],
    saved: &[(V, V)],
    ds: &[f32],
    dy: &[V],
) -> Gradients {
    let mut params = vec![V::default(); QUERIES];
    let mut queries = Vec::with_capacity(groups.len());
    let start = groups[0].start;
    for (g, target) in groups.iter().zip(dy) {
        let mut dq = V::default();
        for j in g.start..g.end {
            let (y, derivative) = saved[j - start];
            dq.madd(y, ds[j]);
            let mut grad = if g.pick == Some(j) {
                *target
            } else {
                V::default()
            };
            grad.madd(g.query, ds[j]);
            let dz = grad.mul(derivative);
            let f = &features[j];
            active(f, |i, x| params[i].madd(dz, x));
            params[INPUT].add(dz);
            let id = identity(f);
            if id != 0 {
                params[EMBED + id].add(dz);
            }
        }
        queries.push(dq.row());
    }
    Gradients { params, queries }
}

#[pyclass(frozen, module = "barlatro._native")]
pub struct Cache {
    groups: Vec<Group>,
    blocks: Vec<Vec<(V, V)>>,
}
#[pyclass(frozen, module = "barlatro._native")]
pub struct TargetOps {
    pool: rayon::ThreadPool,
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

type Output<'py> = (
    Bound<'py, PyByteArray>,
    Bound<'py, PyByteArray>,
    Option<Cache>,
);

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
    #[pyo3(signature=(params, features, counts, picks=None))]
    fn score<'py>(
        &self,
        py: Python<'py>,
        params: &[u8],
        features: &[u8],
        counts: Vec<usize>,
        picks: Option<Vec<usize>>,
    ) -> PyResult<Output<'py>> {
        let n = counts.len();
        if n == 0 || counts.contains(&0) || picks.as_ref().is_some_and(|p| p.len() != n) {
            return Err(PyValueError::new_err("Invalid group count"));
        }
        let weights = read_rows(params, QUERIES + n)?;
        let mut groups = Vec::with_capacity(n);
        let mut start = 0usize;
        for (i, count) in counts.into_iter().enumerate() {
            let end = start
                .checked_add(count)
                .filter(|&v| v <= features.len() / WIDTH)
                .ok_or_else(|| PyValueError::new_err("Invalid group size"))?;
            let pick = picks.as_ref().map(|p| p[i]);
            if pick.is_some_and(|x| x < start || x >= end) {
                return Err(PyValueError::new_err("Target outside group"));
            }
            groups.push(Group {
                start,
                end,
                pick,
                query: weights[QUERIES + i],
            });
            start = end;
        }
        let f = read_targets(features, start)?;
        let train = picks.is_some();
        let chunks = self.pool.install(|| {
            groups
                .par_chunks(BLOCK)
                .map(|g| forward(g, f, &weights, train))
                .collect::<Vec<_>>()
        });
        let mut logits = Vec::with_capacity(start);
        let mut picked = Vec::with_capacity(n);
        let mut blocks = Vec::with_capacity(chunks.len());
        for b in chunks {
            logits.extend(b.logits);
            picked.extend(b.picked);
            blocks.push(b.cache);
        }
        Ok((
            PyByteArray::new(py, bytemuck::cast_slice(&logits)),
            PyByteArray::new(py, bytemuck::cast_slice(&picked)),
            train.then_some(Cache { groups, blocks }),
        ))
    }
    fn backward<'py>(
        &self,
        py: Python<'py>,
        cache: &Cache,
        features: &[u8],
        ds: &[u8],
        dy: &[u8],
    ) -> PyResult<Bound<'py, PyByteArray>> {
        let size = cache.groups.last().unwrap().end;
        let f = read_targets(features, size)?;
        if ds.len() != size * 4 {
            return Err(PyValueError::new_err("Invalid logit gradient shape"));
        }
        let ds = ds
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&x| f32::from_ne_bytes(x))
            .collect::<Vec<_>>();
        let dy = read_rows(dy, cache.groups.len())?;
        let chunks = self.pool.install(|| {
            cache
                .groups
                .par_chunks(BLOCK)
                .zip(&cache.blocks)
                .zip(dy.par_chunks(BLOCK))
                .map(|((g, s), d)| backward(g, f, s, &ds, d))
                .collect::<Vec<_>>()
        });
        let mut params = vec![V::default(); QUERIES];
        let mut rows = Vec::with_capacity(QUERIES + cache.groups.len());
        for b in &chunks {
            for (dst, src) in params.iter_mut().zip(&b.params) {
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
