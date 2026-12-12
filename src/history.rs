//! Remember scores already awarded to the player. A score enters this
//! history only after a real play. Skips, purchases and discards do not
//! count as low-scoring hands. Replay uses exactly the same update.
use jackdaw_core::hand_eval::HandType;
use jackdaw_core::state::{BlindSlot, GameState, Phase};
use jackdaw_env::reward::Transition;

#[derive(Clone, Default)]
pub struct Scores {
    by_hand: [f32; 12],
    recent: [f32; 6],
    pair: [bool; 6],
    len: usize,
}

fn log_score(chips: f32) -> f32 {
    libm::log1pf(chips) / 10.
}

impl Scores {
    pub fn record(&mut self, t: &Transition, hand: Option<HandType>) {
        let amount = t.chips_scored();
        if amount <= 0. {
            return;
        }
        let points = amount.min(1e12) as f32;
        self.recent.rotate_right(1);
        self.pair.rotate_right(1);
        self.recent[0] = points;
        self.pair[0] = hand == Some(HandType::Pair);
        self.len = (self.len + 1).min(self.recent.len());
        if let Some(hand) = hand {
            self.by_hand[hand.index()] = points;
        }
    }

    pub fn write(&self, gs: &GameState, state: &mut [f32]) {
        let rr = &gs.round_resets;
        let level = jackdaw_data::blind_amount(1, rr.ante as i64).max(1.) as f32;
        let goal = |slot| {
            level
                * rr.blind_choice(slot)
                    .map_or(1., |id| id.get().mult as f32)
                    .max(1.)
        };
        let boss = goal(BlindSlot::Boss);
        let needle = rr
            .blind_choice(BlindSlot::Boss)
            .is_some_and(|id| id.key() == "bl_needle");
        let next = crate::context::next_blind(gs);
        let boss_hands = if needle { 1. } else { rr.hands.max(1.) as f32 };
        let next_hands = if next == Some(BlindSlot::Boss) {
            boss_hands
        } else {
            rr.hands.max(1.) as f32
        };
        let (target, hands) = if gs.phase == Phase::SelectingHand {
            let left = gs
                .blind
                .as_ref()
                .map_or(1., |b| (b.chips - gs.chips).max(1.)) as f32;
            (left, gs.current_round.hands_left.max(1.) as f32)
        } else {
            (next.map_or(level, goal), next_hands)
        };
        let n = self.len.max(1) as f32;
        let mean = self.recent.iter().sum::<f32>() / n;
        let peak = self.recent.iter().copied().fold(0., f32::max);
        let pair = self.by_hand[HandType::Pair.index()];
        let x = &mut state[736..768];
        x[..12].copy_from_slice(&self.by_hand.map(log_score));
        x[12..18].copy_from_slice(&self.recent.map(log_score));
        x[18] = log_score(mean);
        x[19] = log_score(peak);
        x[20] = self.pair.iter().filter(|&&pair| pair).count() as f32 / n;
        x[21] = self.len as f32 / 6.;
        x[22] = log_score(target);
        x[23] = log_score(boss);
        x[24] = (mean * hands / target).min(4.);
        x[25] = (peak / target).min(4.);
        x[26] = (self.recent[0] * hands / target).min(4.);
        x[27] = (pair * hands / target).min(4.);
        x[28] = (mean * boss_hands / boss).min(4.);
        x[29] = (peak * boss_hands / boss).min(4.);
        x[30] = (pair * boss_hands / boss).min(4.);
        x[31] = f32::from(needle);
    }
}
