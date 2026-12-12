//! Rust batches for policy training. The environment, legality and all game
//! transitions come from the pinned Jackdaw library.
#![forbid(unsafe_code)]
mod commerce;
mod context;
mod history;
mod lineup;
mod moves;
mod play;
mod project;
mod rank;
mod signals;

use jackdaw_core::card::{Card, Facing};
use jackdaw_core::run::RunSpec;
use jackdaw_core::state::Phase;
use jackdaw_data::centers;
use jackdaw_env::env::{EnvConfig, GYM_OBS_LEN, GymEnv, StepResult};
use jackdaw_env::reward::{Reward, ShapedWeights};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyDict};
use rayon::prelude::*;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

const META: usize = 8;
const STATE: usize = 768;
const OPTIONS: usize = 24;
const WIDTH: usize = 80;
const ROW: usize = META + STATE + OPTIONS * WIDTH;

fn spec(seed: &str) -> RunSpec {
    RunSpec {
        back: centers::B_RED,
        stake: 1,
        seed: seed.into(),
        challenge: None,
    }
}

type Episode = (u64, Vec<u16>);

type PairedStep<'py> = (Bound<'py, PyByteArray>, Vec<usize>, Bound<'py, PyByteArray>);

#[derive(Clone)]
struct Lane {
    env: GymEnv,
    start: u64,
    episodes: u64,
    history: Vec<u16>,
    memory: play::Memory,
    scores: history::Scores,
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
            history: Vec::new(),
            memory: play::Memory::default(),
            scores: history::Scores::default(),
            indices: [0; OPTIONS],
            n: 0,
        })
    }

    // Every training episode has an independent sampler seed, so restoring
    // a lane only needs to replay its current episode, not the entire run.
    fn reset_episode(&mut self) -> Result<(), String> {
        let next = format!("TRAIN{}_{}", self.start, self.episodes);
        let rng_seed = self
            .start
            .wrapping_add(self.episodes.wrapping_mul(0x9e3779b97f4a7c15));
        self.env.reset(&spec(&next), Some(rng_seed))?;
        self.history.clear();
        self.memory = play::Memory::default();
        self.scores = history::Scores::default();
        Ok(())
    }

    fn restore(&mut self, (count, steps): Episode) -> Result<(), String> {
        if count == u64::MAX || steps.len() as u64 >= self.env.config.max_steps {
            return Err("Invalid episode counter or history length".into());
        }
        self.episodes = count;
        if count > 0 {
            self.reset_episode()?;
        }
        for &i in &steps {
            self.memory.observe(&self.env.game().gs);
            let result = self.env.step(i as usize).map_err(|e| e.to_string())?;
            self.scores
                .record(&result.transition, self.env.game().gs.last_hand_played);
            if result.not_ported.is_some()
                || result.transition.done()
                || self.env.table().is_empty()
            {
                return Err("Checkpoint contains a finished game".into());
            }
        }
        self.history = steps;
        Ok(())
    }

    fn encode(&mut self, row: &mut [f32]) -> Result<(), String> {
        let (state, candidates) = row[META..].split_at_mut(STATE);
        self.env.write_obs(&mut state[..GYM_OBS_LEN]);
        self.n = moves::encode(
            &self.env,
            state,
            candidates,
            &mut self.indices,
            &self.memory,
        );
        self.scores.write(&self.env.game().gs, state);
        if self.n == 0 {
            return Err("Expected at least one action in a new or restored game".into());
        }
        Ok(())
    }

    fn transition(&mut self, selected: usize, row: &mut [f32], auto: bool) -> Result<(), String> {
        row.fill(0.0);
        if self.env.table().is_empty() {
            // Finish a fixed seed batch without playing any extra episodes.
            row[META + STATE] = 1.;
            return Ok(());
        }
        self.memory.observe(&self.env.game().gs);
        let index = self.indices[selected];
        let result = self.env.step(index).map_err(|e| e.to_string())?;
        self.finish(index, result, row, auto)
    }

    fn finish(
        &mut self,
        index: usize,
        result: StepResult,
        row: &mut [f32],
        auto: bool,
    ) -> Result<(), String> {
        if let Some(e) = result.not_ported {
            return Err(e);
        }
        self.scores
            .record(&result.transition, self.env.game().gs.last_hand_played);
        // Very rarely Jackdaw returns a live transition with no legal moves.
        // End this lane once, without taking an invented action or bootstrapping.
        let stalled = !result.transition.done() && self.env.table().is_empty();
        if stalled {
            eprintln!(
                "No legal moves: start={} episode={} history={:?} last={index}",
                self.start, self.episodes, self.history
            );
        }
        let done = result.transition.done() || stalled;
        let cleared = result.transition.blind_beaten();
        // Give early blinds a useful signal even before the ante-scaled term grows.
        row[0] = result.reward as f32 + if cleared { 0.15 } else { 0. };
        row[1] = f32::from(done);
        row[2] = self.env.blinds_beaten as f32;
        row[3] = self.env.max_ante as f32;
        row[4] = f32::from(self.env.episode_won);
        row[5] = self.env.episode_length as f32;
        row[6] = f32::from(result.truncated() || stalled);
        row[7] = index as f32;
        if done {
            if !auto {
                self.n = 1;
                row[META + STATE] = 1.;
                return Ok(());
            }
            self.episodes += 1;
            self.reset_episode()?;
        } else if auto {
            // The Jackdaw table has at most 500 slots.
            self.history.push(index as u16);
        }
        self.encode(row)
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
    #[pyo3(signature=(seeds, threads=2, auto=true, max_steps=2000, *, episodes=None))]
    fn new(
        seeds: Vec<u64>,
        threads: usize,
        auto: bool,
        max_steps: u64,
        episodes: Option<Vec<Episode>>,
    ) -> PyResult<Self> {
        if seeds.is_empty() || seeds.len() > 8192 || !(1..=64).contains(&threads) || max_steps == 0
        {
            return Err(PyValueError::new_err(
                "Expected 1–8192 seeds, 1–64 threads and a positive episode cap",
            ));
        }
        if episodes
            .as_ref()
            .is_some_and(|x| !auto || x.len() != seeds.len())
        {
            return Err(PyValueError::new_err(
                "One episode per training lane is required",
            ));
        }
        let episodes = episodes.unwrap_or_else(|| vec![Episode::default(); seeds.len()]);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let mut rows = vec![0f32; seeds.len() * ROW];
        let lanes = pool
            .install(|| {
                seeds
                    .into_par_iter()
                    .zip(episodes)
                    .zip(rows.par_chunks_mut(ROW))
                    .map(|((seed, episode), row)| {
                        let mut lane = Lane::new(seed, max_steps)?;
                        lane.restore(episode)?;
                        lane.encode(row)?;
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
        py.detach(|| {
            self.pool.install(|| {
                self.lanes
                    .par_iter_mut()
                    .zip(self.rows.par_chunks_mut(ROW))
                    .zip(choices)
                    .try_for_each(|((lane, row), i)| lane.transition(i, row, auto))
            })
        })
        .map_err(PyRuntimeError::new_err)?;
        Ok(self.observe(py))
    }

    /// Commit both training samples before revealing either outcome. Only the
    /// first move changes the run, including its action sampler and replay log.
    /// For different moves, return a single extra transition from a temporary
    /// copy. Identical moves have zero difference and need no extra work.
    fn paired_step<'py>(
        &mut self,
        py: Python<'py>,
        choices: Vec<[usize; 2]>,
    ) -> PyResult<PairedStep<'py>> {
        if !self.auto {
            return Err(PyValueError::new_err(
                "Only training lanes support paired steps",
            ));
        }
        if choices.len() != self.lanes.len()
            || choices
                .iter()
                .zip(&self.lanes)
                .any(|(&[a, b], lane)| a >= lane.n || b >= lane.n)
        {
            return Err(PyValueError::new_err("Two legal moves per lane required"));
        }
        let changed: Vec<_> = choices
            .iter()
            .enumerate()
            .filter_map(|(i, [a, b])| (a != b).then_some(i))
            .collect();
        let mut alternatives = vec![0f32; changed.len() * ROW];
        py.detach(|| {
            self.pool.install(|| {
                changed
                    .par_iter()
                    .zip(alternatives.par_chunks_mut(ROW))
                    .try_for_each(|(&i, row)| {
                        self.lanes[i].clone().transition(choices[i][1], row, false)
                    })
            })
        })
        .map_err(PyRuntimeError::new_err)?;
        let primary = self.step(py, choices.iter().map(|c| c[0]).collect())?;
        let other = PyByteArray::new(py, bytemuck::cast_slice(&alternatives));
        Ok((primary, changed, other))
    }

    fn episodes(&self) -> PyResult<Vec<Episode>> {
        if !self.auto {
            return Err(PyValueError::new_err("Only training lanes are resumable"));
        }
        Ok(self
            .lanes
            .iter()
            .map(|l| (l.episodes, l.history.clone()))
            .collect())
    }

    /// Explain one candidate before advancing the game. Hidden identities
    /// stay hidden in the trace, just as they do in the policy input.
    fn describe<'py>(
        &self,
        py: Python<'py>,
        lane: usize,
        choice: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let l = self
            .lanes
            .get(lane)
            .ok_or_else(|| PyValueError::new_err("Unknown lane"))?;
        if l.env.table().is_empty() || choice >= l.n {
            return Err(PyValueError::new_err(
                "Expected an available move in a live game",
            ));
        }
        let slot = l.indices[choice];
        let a = l.env.table().get(slot).unwrap();
        let gs = &l.env.game().gs;
        let item = PyDict::new(py);
        let name = |card: &Card| {
            if card.facing == Facing::Back {
                "?"
            } else {
                card.name()
            }
        };
        let show = |card: &Card| {
            if card.facing == Facing::Back {
                return "?".to_owned();
            }
            if let Some(b) = card.base.filter(|_| !card.is_stone()) {
                return format!("{}{}", b.value.letter(), b.suit.letter());
            }
            card.name().to_owned()
        };
        let blind = if gs.phase == Phase::BlindSelect {
            gs.blind_on_deck
                .and_then(|s| gs.round_resets.blind_choice(s))
        } else {
            gs.blind.as_ref().and_then(|b| b.key)
        };
        item.set_item("phase", gs.phase.name())?;
        item.set_item("ante", gs.round_resets.ante)?;
        item.set_item("blind", blind.map(|b| b.get().name))?;
        item.set_item("dollars", gs.dollars)?;
        item.set_item(
            "jokers",
            gs.areas.jokers().iter().map(name).collect::<Vec<_>>(),
        )?;
        item.set_item("hand", gs.areas.hand().iter().map(show).collect::<Vec<_>>())?;
        item.set_item("slot", slot)?;
        item.set_item("action", a.action_type.name())?;
        item.set_item("entity", a.entity_target)?;
        item.set_item("target", moves::target(gs, a).map(show))?;
        item.set_item(
            "cards",
            a.card_target
                .map(|s| {
                    s.as_slice()
                        .iter()
                        .copied()
                        .map(usize::from)
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default(),
        )?;
        Ok(item)
    }

    fn action_indices(&self, lane: usize) -> PyResult<Vec<usize>> {
        let l = self
            .lanes
            .get(lane)
            .ok_or_else(|| PyValueError::new_err("Unknown lane"))?;
        if l.env.table().is_empty() {
            return Ok(Vec::new());
        }
        Ok(l.indices[..l.n].to_vec())
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Batch>()?;
    m.add("META", META)?;
    let names = jackdaw_env::action::ActionType::ALL.map(|action| action.name());
    m.add("ACTIONS", names.to_vec())?;
    m.add("TAGS", jackdaw_data::TAGS.len())?;
    m.add("BLINDS", jackdaw_data::BLINDS.len())?;
    m.add("STATE", STATE)?;
    m.add("OPTIONS", OPTIONS)?;
    m.add("WIDTH", WIDTH)?;
    m.add("ACTION_VERSION", jackdaw_env::ACTION_VERSION)?;
    m.add("CENTERS", jackdaw_data::CENTERS.len())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_table_does_not_create_a_move() {
        let mut lane = Lane::new(340, 1).unwrap();
        lane.env.step(0).unwrap();
        assert!(lane.env.table().is_empty());
        let mut row = [0.0; ROW];
        let (state, candidates) = row[META..].split_at_mut(STATE);
        assert_eq!(
            moves::encode(
                &lane.env,
                state,
                candidates,
                &mut lane.indices,
                &lane.memory,
            ),
            0
        );
        assert!(candidates.iter().all(|x| *x == 0.0));
    }

    #[test]
    fn no_successor_actions_truncates_only_the_affected_episode() {
        for auto in [true, false] {
            let mut lane = Lane::new(340, 1).unwrap();
            let mut row = [0.0; ROW];
            let mut result = lane.env.step(0).unwrap();
            // Reproduce a table with no actions and a live transition. Jackdaw
            // normally clears the table when the step limit fires.
            assert!(lane.env.table().is_empty());
            result.transition.truncated = false;
            assert!(!result.transition.done());
            lane.finish(0, result, &mut row, auto).unwrap();
            assert_eq!((row[1], row[4], row[5], row[6]), (1., 0., 1., 1.));
            assert!(lane.history.is_empty());
            assert_eq!(lane.episodes, u64::from(auto));
            assert_eq!(lane.env.table().is_empty(), !auto);
            assert!(row[META + STATE] > 0.);
            if !auto {
                lane.transition(0, &mut row, false).unwrap();
                assert!(row[..META].iter().all(|x| *x == 0.0));
            }
        }
    }
}
