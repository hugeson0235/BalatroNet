//! Relate visible shop and pack offers to the player's current scoring engine.
//! A full row of Jokers hides BuyCard in the action mask. A sell decision
//! therefore needs features for the card that would become affordable.
//!
//! These are coarse comparisons of repeated Pair hands, not game rollouts.
//! The network can use the original item ID, inventory and hand-level features
//! when the player is building around a different hand type.

use crate::lineup::{Power, edition, estimate};
use crate::moves::{Choice, target};
use jackdaw_core::card::{Card, EditionKind, Facing};
use jackdaw_core::hand_eval::HandType;
use jackdaw_core::state::{BlindSlot, GameState, Phase};
use jackdaw_env::action::{ActionType as T, FactoredAction};

impl Power {
    fn points(self) -> f32 {
        (self.chips * self.mult.max(1.) * self.factor).clamp(1., 1e15)
    }
    fn remove(self, old: Self) -> Self {
        Self {
            chips: (self.chips - old.chips).max(1.),
            mult: (self.mult - old.mult).max(1.),
            factor: (self.factor / old.factor.max(1.)).max(1.),
        }
    }
}

#[derive(Copy, Clone, Default)]
struct Projection {
    now: Power,
    later: Power,
}

impl Projection {
    fn combine(self, rhs: Self) -> Self {
        Self {
            now: self.now.add(rhs.now),
            later: self.later.add(rhs.later),
        }
    }
    fn remove(self, rhs: Self) -> Self {
        Self {
            now: self.now.remove(rhs.now),
            later: self.later.remove(rhs.later),
        }
    }
    fn gain(self, baseline: Self) -> [f32; 2] {
        [
            (self.now.points() / baseline.now.points())
                .ln()
                .clamp(-4., 4.),
            (self.later.points() / baseline.later.points())
                .ln()
                .clamp(-4., 4.),
        ]
    }
}

fn current(gs: &GameState, c: &Card, rounds: f32) -> Projection {
    if c.facing == Facing::Back {
        return Projection::default();
    }
    let now = estimate(gs, c);
    let mut later = now;
    match c.center.key() {
        "j_supernova" | "j_green_joker" => later.mult += 1.7 * rounds,
        "j_fortune_teller" => later.mult += rounds * 0.4,
        "j_square" => later.chips += 5. * rounds,
        "j_trousers" => later.mult += rounds,
        "j_constellation" => later.factor += 0.09 * rounds,
        "j_hologram" => later.factor += 0.1 * rounds,
        "j_flash" => later.mult += 1.2 * rounds,
        "j_ride_the_bus" => later.mult += rounds,
        "j_ice_cream" => later.chips = (now.chips - 10. * rounds).max(0.),
        "j_ramen" => later.factor = (now.factor - 0.04 * rounds).max(1.),
        "j_popcorn" => later.mult = (now.mult - 4. * rounds).max(0.),
        "j_gros_michel" => later.mult *= (1. - rounds * 0.12).max(0.),
        _ => (),
    }
    Projection { now, later }
}

fn is_copy(c: &Card) -> bool {
    c.facing == Facing::Front && matches!(c.center.key(), "j_blueprint" | "j_brainstorm")
}

fn offer_price(c: &Card, phase: Phase) -> f32 {
    if phase == Phase::PackOpening {
        0.
    } else {
        c.cost as f32
    }
}

fn negative(c: &Card) -> bool {
    c.facing == Facing::Front && matches!(c.edition.map(|e| e.kind), Some(EditionKind::Negative))
}

fn with_edition(p: Projection, c: &Card) -> Projection {
    let e = edition(c);
    p.combine(Projection { now: e, later: e })
}

fn score(gain: [f32; 2]) -> f32 {
    0.55 * gain[0] + 0.45 * gain[1]
}

// A large reserve is worth less when few shops remain. Leave room
// for the actor to save for boss rerolls and cash-dependent Jokers.
fn exit_adjustment(ante: f64, dollars: f64) -> f32 {
    let cash = dollars as f32;
    let mut offset = 0.;
    if ante >= 4. && cash > 32. {
        offset -= 1.5;
    }
    if ante >= 7. {
        offset -= ((cash - 18.) / 15.).clamp(0., 2.);
    }
    if ante >= 8. {
        offset -= ((cash - 8.) / 10.).clamp(0., 3.);
    }
    offset
}

pub fn enrich(gs: &GameState, state: &mut [f32], choices: &mut [Choice], table: &[FactoredAction]) {
    let rr = &gs.round_resets;
    let remaining = (((gs.win_ante - rr.ante) * 3.) as f32
        + match gs.blind_on_deck {
            Some(BlindSlot::Small) => 2.,
            Some(BlindSlot::Big) => 1.,
            _ => 0.,
        })
    .clamp(0., 24.);
    let horizon = remaining.min(5.);
    let pair = gs.hands[HandType::Pair.index()];
    let now = Power {
        chips: pair.chips as f32 + 16.,
        mult: pair.mult as f32,
        factor: 1.,
    };
    let base = Projection {
        now,
        later: now.add(Power {
            chips: horizon * 6.,
            mult: horizon * 0.4,
            factor: 1.,
        }),
    };
    let cards = gs.areas.jokers();
    let mut team = base;
    let mut components = Vec::with_capacity(cards.len());
    let mut copy = Projection::default();
    let mut copy_value = 0.;
    let mut copies = 0;
    let mut chips = 0.;
    let mut times = 0.;
    let mut scaling = 0.;
    for c in cards.iter() {
        let mut part = Projection::default();
        if c.facing == Facing::Front {
            let raw = current(gs, c, horizon);
            if is_copy(c) {
                copies += 1;
            } else if c.center().blueprint_compat {
                let benefit = score(base.combine(raw).gain(base));
                if benefit > copy_value {
                    copy_value = benefit;
                    copy = raw;
                }
            }
            part = with_edition(raw, c);
            chips += f32::from(part.now.chips >= 30.);
            times += f32::from(part.now.factor >= 1.3);
            scaling += f32::from(
                part.later.factor > part.now.factor
                    || part.later.mult > part.now.mult
                    || part.later.chips > part.now.chips,
            );
        }
        team = team.combine(part);
        components.push(part);
    }
    if copies > 0 {
        for (c, v) in cards.iter().zip(&mut components) {
            if is_copy(c) {
                *v = v.combine(copy);
                team = team.combine(copy);
            }
        }
    }

    let available = match gs.phase {
        Phase::Shop => Some(gs.areas.shop_jokers()),
        Phase::PackOpening => Some(gs.areas.pack_cards()),
        _ => None,
    };
    let offers = available
        .into_iter()
        .flatten()
        .filter(|c| c.facing == Facing::Front && c.is_joker())
        .map(|c| {
            let p = if is_copy(c) {
                copy
            } else {
                current(gs, c, horizon)
            };
            (c, with_edition(p, c), offer_price(c, gs.phase))
        })
        .collect::<Vec<_>>();
    let full = cards.len() as f64 >= gs.joker_slots;
    let budget = (gs.dollars - gs.bankrupt_at) as f32;
    let mut best_gain = 0_f32;
    let mut weakest = 4_f32;
    let mut best_offer_gain = 0_f32;
    let mut next_cost = 0.;
    let mut best_id = 0.;
    for (c, p, price) in &offers {
        let gain = score(team.combine(*p).gain(team));
        if gain > best_offer_gain {
            best_offer_gain = gain;
            best_id = (c.center.0 + 1) as f32;
            next_cost = *price;
        }
    }
    for choice in choices.iter_mut() {
        let a = table[choice.slot];
        let x = choice.x.last_chunk_mut::<16>().unwrap();
        if a.action_type == T::NextRound {
            x[14] = exit_adjustment(rr.ante, gs.dollars);
        }
        let c = target(gs, a);
        let mut after;
        let mut cost = 0.;
        let mut alternative = None;
        let mut replacement = Projection::default();
        let mut lost = Projection::default();
        if a.action_type == T::SellJoker {
            let Some(old) = c else {
                continue;
            };
            let pos = a.entity_target.unwrap() as usize;
            lost = components[pos];
            after = team.remove(lost);
            x[3] = -score(after.gain(team));
            x[4] = f32::from(negative(old));
            if old.facing == Facing::Front && !negative(old) {
                weakest = weakest.min(x[3]);
            }
            if !negative(old) && full {
                let mut high = f32::NEG_INFINITY;
                for &(offer, part, price) in &offers {
                    if price > budget + old.sell_cost as f32 || negative(offer) {
                        continue;
                    }
                    let gain = score(after.combine(part).gain(team));
                    if gain > high {
                        alternative = Some(offer);
                        replacement = part;
                        cost = price - old.sell_cost as f32;
                        high = gain;
                    }
                }
                if alternative.is_some() {
                    after = after.combine(replacement);
                }
            }
        } else if matches!(a.action_type, T::BuyCard | T::PickPackCard)
            && c.is_some_and(|j| j.is_joker())
        {
            let item = c.unwrap();
            let Some(&(_, part, price)) = offers.iter().find(|(o, _, _)| std::ptr::eq(*o, item))
            else {
                continue;
            };
            replacement = part;
            cost = price;
            after = team.combine(replacement);
            x[4] = f32::from(negative(item));
        } else {
            x[15] = best_id;
            continue;
        }
        let gain = after.gain(team);
        x[0] = gain[0];
        x[1] = gain[1];
        x[2] = score(gain);
        if alternative.is_some() || a.action_type != T::SellJoker {
            best_gain = best_gain.max(x[2]);
        }
        x[5] = f32::from(alternative.is_some());
        x[6] = (cost / 8.).clamp(-3., 3.);
        x[7] = ((budget - cost) / 25.).clamp(-3., 3.);
        x[8] = (replacement.now.chips - lost.now.chips) / 125.;
        x[9] = (replacement.now.mult - lost.now.mult) / 25.;
        x[10] = (replacement.now.factor / lost.now.factor).ln();
        x[11] = replacement.later.factor - replacement.now.factor;
        x[12] = f32::from(alternative.is_some_and(is_copy));
        x[15] = alternative.map_or(0., |j| (j.center.0 + 1) as f32);
    }
    for choice in choices.iter_mut() {
        let x = choice.x.last_chunk_mut::<16>().unwrap();
        x[13] = x[2] - best_gain;
    }

    let ante_chips = jackdaw_data::blind_amount(1, rr.ante as i64).max(1.) as f32;
    let boss = rr.blind_choice(BlindSlot::Boss);
    let boss_need = ante_chips * boss.map_or(2., |id| id.get().mult as f32).max(1.);
    let n = rr.hands.max(1.) as f32;
    let bits = &mut state[672..704];
    bits[0] = libm::log1pf(team.now.points()) / 10.;
    bits[1] = libm::log1pf(team.later.points()) / 10.;
    bits[2] = (team.now.points() * n / boss_need).min(5.);
    bits[3] = (team.now.points() * n / ante_chips).min(5.);
    bits[4] = team.now.chips / 250.;
    bits[5] = team.now.mult / 50.;
    bits[6] = team.now.factor.ln();
    bits[7] = team.later.chips / 250.;
    bits[8] = team.later.mult / 50.;
    bits[9] = team.later.factor.ln();
    bits[10] = chips / 3.;
    bits[11] = times / 3.;
    bits[12] = scaling / 3.;
    bits[13] = copies as f32;
    bits[14] = f32::from(full);
    bits[15] = offers.len() as f32 / 3.;
    bits[16] = best_gain;
    bits[17] = best_offer_gain;
    bits[18] = if weakest < 4. { weakest } else { 0. };
    bits[19] = next_cost / 8.;
    bits[20] = ((budget - next_cost) / 25.).clamp(-3., 3.);
    bits[21] = remaining / 24.;
    bits[22] = pair.played as f32 / 32.;
    bits[23] = pair.level as f32 / 8.;
    bits[24] = ((gs.dollars - 25.) as f32 / 5.).clamp(-4., 4.);
    bits[25] = f32::from(gs.dollars >= 25.);
    bits[26] = f32::from(remaining <= 3.);
    bits[27] = f32::from(remaining <= 1.);
    bits[28] = f32::from(rr.ante >= 5.);
    bits[29] = f32::from(gs.phase == Phase::PackOpening);
    bits[30] = f32::from(boss.is_some_and(|b| {
        matches!(
            b.key(),
            "bl_eye" | "bl_needle" | "bl_wall" | "bl_final_vessel"
        )
    }));
    bits[31] = (team.later.points() / team.now.points()).ln();
}

#[cfg(test)]
mod tests {
    use super::*;
    use jackdaw_core::area::AreaId;
    use jackdaw_core::debug::{AddKey, AddSpec};
    use jackdaw_core::game::Game;

    fn shop() -> Game {
        let mut game = Game::new_run(&crate::spec("TRADE")).unwrap();
        for key in [
            "j_stuntman",
            "j_joker",
            "j_half",
            "j_blue_joker",
            "j_abstract",
        ] {
            game.debug_add(&AddSpec::new(AddKey::parse(key).unwrap()))
                .unwrap();
        }
        let mut offer = game.gs.areas.remove(AreaId::Jokers, 0);
        offer.cost = 7.;
        game.gs.areas.push(AreaId::ShopJokers, offer);
        game.gs.phase = Phase::Shop;
        game.gs.dollars = 10.;
        game.gs.joker_slots = 4.;
        game
    }

    fn sale(gs: &GameState, index: u32) -> [f32; crate::WIDTH] {
        let mut action = FactoredAction::new(T::SellJoker);
        action.entity_target = Some(index);
        let mut moves = [Choice::new(0, action)];
        let mut state = [0.; crate::STATE];
        enrich(gs, &mut state, &mut moves, &[action]);
        assert!(state.iter().all(|v| v.is_finite()));
        moves[0].x
    }

    #[test]
    fn reserve_pressure_is_limited_and_grows_towards_the_end() {
        assert_eq!(exit_adjustment(3., 100.), 0.);
        assert_eq!(exit_adjustment(8., 8.), 0.);
        assert_eq!(exit_adjustment(4., 33.), -1.5);
        assert_eq!(exit_adjustment(7., 33.), -2.5);
        assert_eq!(exit_adjustment(8., 33.), -5.);
        assert_eq!(exit_adjustment(8., 1e6), -6.5);
    }

    #[test]
    fn identifies_affordable_improvements_only() {
        let mut game = shop();
        let offer = &game.gs.areas.shop_jokers()[0];
        let id = offer.center.0 as f32 + 1.;
        let candidate = sale(&game.gs, 0);
        assert_eq!(candidate[63], id);
        assert_eq!(candidate[53], 1.);
        assert!(candidate[50] > 0.);
        assert!(candidate[50] > sale(&game.gs, 1)[50]);
        game.gs.dollars = 7. - game.gs.areas.jokers()[0].sell_cost;
        assert_eq!(sale(&game.gs, 0)[63], id);
        game.gs.dollars -= 1.;
        assert_eq!(sale(&game.gs, 0)[63], 0.);
        game.gs.dollars = 10.;
        game.gs.joker_slots = 5.;
        assert_eq!(sale(&game.gs, 0)[53], 0.);
    }

    #[test]
    fn face_down_and_unavailable_replacements_are_excluded() {
        let mut game = shop();
        game.gs.areas.shop_jokers_mut()[0].facing = Facing::Back;
        assert_eq!(sale(&game.gs, 0)[63], 0.);
        game.gs.areas.shop_jokers_mut()[0].facing = Facing::Front;
        game.gs.phase = Phase::PackOpening;
        assert_eq!(sale(&game.gs, 0)[63], 0.);
        game.gs.phase = Phase::Shop;
        game.gs.areas.jokers_mut()[0].facing = Facing::Back;
        let first = sale(&game.gs, 1);
        game.gs.areas.jokers_mut()[0].ability.mult = 999.;
        game.gs.areas.jokers_mut()[0].ability.x_mult = 99.;
        assert_eq!(sale(&game.gs, 1), first);
    }
}
