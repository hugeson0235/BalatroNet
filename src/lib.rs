//! Rust batches for policy training. The environment, legality and all game
//! transitions come from the pinned Jackdaw library.
#![forbid(unsafe_code)]
mod moves;
mod play;

use jackdaw_core::run::RunSpec;
use jackdaw_data::centers;
use jackdaw_env::env::{EnvConfig, GYM_OBS_LEN, GymEnv};
use jackdaw_env::reward::{Reward, ShapedWeights};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyByteArray;
use rayon::prelude::*;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

const META: usize = 8;
const STATE: usize = 640;
const OPTIONS: usize = 24;
const WIDTH: usize = 32;
const ROW: usize = META + STATE + OPTIONS * WIDTH;

fn spec(seed: &str) -> RunSpec {
    RunSpec {
        back: centers::B_RED,
        stake: 1,
        seed: seed.into(),
        challenge: None,
    }
}

struct Lane {
    env: GymEnv,
    start: u64,
    episodes: u64,
    indices: [usize; OPTIONS],
    n: usize,
}

impl Lane {
    fn new(seed: u64, max_steps: u64) -> Result<Self, String> {
        let cfg = EnvConfig {
            max_steps,
            end_on_win: true,
            reward: Reward::Shaped(ShapedWeights {
                score_progress: 0.10,
                blind_beaten: 0.50,
                boss_beaten: 0.30,
                loss: 0.0,
                win: 1.50,
                ..Default::default()
            }),
            ..Default::default()
        };
        let env = GymEnv::new(&spec(&seed.to_string()), cfg, seed)?;
        Ok(Self {
            env,
            start: seed,
            episodes: 0,
            indices: [0; OPTIONS],
            n: 0,
        })
    }

    fn encode(&mut self, row: &mut [f32]) {
        let (state, candidates) = row[META..].split_at_mut(STATE);
        self.env.write_obs(&mut state[..GYM_OBS_LEN]);
        self.n = moves::encode(&self.env, state, candidates, &mut self.indices);
        assert!(self.n > 0 && self.n <= OPTIONS);
    }

    fn transition(&mut self, selected: usize, row: &mut [f32], auto: bool) -> Result<(), String> {
        row.fill(0.0);
        if self.env.ended() {
            // Finish a fixed seed batch without playing any extra episodes.
            row[META + STATE] = 1.;
            return Ok(());
        }
        let index = self.indices[selected];
        let result = self.env.step(index).map_err(|e| e.to_string())?;
        if let Some(e) = result.not_ported {
            return Err(e);
        }
        let done = result.transition.done();
        let cleared = result.transition.blind_beaten();
        // Give early blinds a useful signal even before the ante-scaled term grows.
        row[0] = result.reward as f32 + if cleared { 0.15 } else { 0. };
        row[1] = f32::from(done);
        row[2] = self.env.blinds_beaten as f32;
        row[3] = self.env.max_ante as f32;
        row[4] = f32::from(self.env.episode_won);
        row[5] = self.env.episode_length as f32;
        row[6] = f32::from(result.truncated());
        row[7] = index as f32;
        if done {
            if !auto {
                self.n = 1;
                row[META + STATE] = 1.;
                return Ok(());
            }
            self.episodes += 1;
            let next = format!("TRAIN{}_{}", self.start, self.episodes);
            self.env.reset(&spec(&next), None)?;
        }
        self.encode(row);
        Ok(())
    }
}

/// A row is [transition statistics, visible state, candidate features].
/// Positions in a row belong to that decision only.
#[pyclass(module = "barlatro._native")]
struct Batch {
    lanes: Vec<Lane>,
    rows: Vec<f32>,
    pool: rayon::ThreadPool,
    auto: bool,
}

#[pymethods]
impl Batch {
    #[new]
    #[pyo3(signature=(seeds, threads=2, auto=true, max_steps=2000))]
    fn new(seeds: Vec<u64>, threads: usize, auto: bool, max_steps: u64) -> PyResult<Self> {
        if seeds.is_empty() || seeds.len() > 8192 || !(1..=64).contains(&threads) || max_steps == 0
        {
            return Err(PyValueError::new_err(
                "Expected 1–8192 seeds, 1–64 threads and a positive episode cap",
            ));
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let mut rows = vec![0f32; seeds.len() * ROW];
        let lanes = pool
            .install(|| {
                seeds
                    .into_par_iter()
                    .zip(rows.par_chunks_mut(ROW))
                    .map(|(seed, row)| {
                        let mut lane = Lane::new(seed, max_steps)?;
                        lane.encode(row);
                        Ok(lane)
                    })
                    .collect::<Result<Vec<_>, String>>()
            })
            .map_err(PyRuntimeError::new_err)?;
        Ok(Self {
            lanes,
            rows,
            pool,
            auto,
        })
    }

    fn observe<'py>(&self, py: Python<'py>) -> Bound<'py, PyByteArray> {
        PyByteArray::new(py, bytemuck::cast_slice(&self.rows))
    }

    fn step<'py>(
        &mut self,
        py: Python<'py>,
        choices: Vec<usize>,
    ) -> PyResult<Bound<'py, PyByteArray>> {
        if choices.len() != self.lanes.len()
            || choices.iter().zip(&self.lanes).any(|(&i, l)| i >= l.n)
        {
            return Err(PyValueError::new_err(
                "One in-range, unmasked move per lane is required",
            ));
        }
        let auto = self.auto;
        self.pool
            .install(|| {
                self.lanes
                    .par_iter_mut()
                    .zip(self.rows.par_chunks_mut(ROW))
                    .zip(choices)
                    .try_for_each(|((lane, row), i)| lane.transition(i, row, auto))
            })
            .map_err(PyRuntimeError::new_err)?;
        Ok(self.observe(py))
    }

    fn action_indices(&self, lane: usize) -> PyResult<Vec<usize>> {
        let l = self
            .lanes
            .get(lane)
            .ok_or_else(|| PyValueError::new_err("Unknown lane"))?;
        if l.env.ended() {
            return Ok(Vec::new());
        }
        Ok(l.indices[..l.n].to_vec())
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Batch>()?;
    m.add("META", META)?;
    m.add("STATE", STATE)?;
    m.add("OPTIONS", OPTIONS)?;
    m.add("WIDTH", WIDTH)?;
    m.add("ACTION_VERSION", jackdaw_env::ACTION_VERSION)?;
    m.add("CENTERS", jackdaw_data::CENTERS.len())?;
    Ok(())
}
