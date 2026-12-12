//! Visible interactions between Jokers, spending, hand pressure and move choices.
//! Features augment the existing inputs at a transfer boundary. None of these
//! scalars forces the actor to choose a particular move.
use crate::WIDTH;
use crate::context::{interest, projected_cash};
use crate::moves::{Choice, target};
use jackdaw_core::card::Facing;
use jackdaw_core::state::{BlindSlot, GameState, Phase};
use jackdaw_data::CenterSet;
use jackdaw_data::centers::*;
use jackdaw_env::action::{ActionType as T, FactoredAction};

// Keep these counts in one place so state and conditional action features
// agree on which Jokers are currently active, including extra slots.
fn active(gs: &GameState) -> [f32; 16] {
    let mut counts = [0.; 16];
    for c in gs.areas.jokers() {
        if c.facing != Facing::Front || c.debuff {
            continue;
        }
        let index = match c.center {
            J_CONSTELLATION => 0,
            J_HOLOGRAM => 1,
            J_CAMPFIRE => 2,
            J_FLASH => 3,
            J_FORTUNE_TELLER => 4,
            J_RED_CARD => 5,
            J_BULL => 6,
            J_BOOTSTRAPS => 7,
            J_BASEBALL => 8,
            J_BLUEPRINT | J_BRAINSTORM => 9,
            J_BANNER => 10,
            J_BLACKBOARD => 11,
            J_CARD_SHARP => 12,
            J_GREEN_JOKER => 13,
            J_MR_BONES => 14,
            J_LUCHADOR => 15,
            _ => continue,
        };
        counts[index] += 1.;
    }
    counts
}

fn play_signals(x: &mut [f32; WIDTH], play: bool, counts: &[f32; 16], best: f32, hands: f32) {
    let takes = f32::from(play);
    let skips = 1. - takes;
    let ratio = x[15];
    let urgent = f32::from(hands * best < 1.);
    let wins = f32::from(ratio >= 1.) * takes;
    x[64] = best - ratio;
    x[65] = (hands * ratio - 1.).clamp(-1., 2.);
    x[66] = urgent * takes;
    x[67] = urgent * skips;
    x[68] = f32::from(hands < 2.) * (1. - wins);
    x[69] = wins * x[37]; // Blue seals retained on a potential clearing hand.
    x[70] = wins * x[38]; // Gold cards retained.
    x[71] = x[33] * skips; // Purple seals discarded.
    x[72] = counts[10] * skips; // Banner loses chips per discard.
    x[73] = counts[11] * x[40]; // Blackboard needs no red cards left.
    x[74] = counts[12] * x[26] * takes;
    x[75] = counts[13] * (takes - skips);
    x[76] = counts[14] * f32::from(hands == 1.);
    x[77] = x[41] * (1. - wins); // Spare pairs when another hand is needed.
}

pub fn enrich(gs: &GameState, state: &mut [f32], choices: &mut [Choice], table: &[FactoredAction]) {
    let counts = active(gs);
    let dollars = gs.dollars;
    let cr = &gs.current_round;
    let cost = cr.reroll_cost.max(1.);
    let hands = cr.hands_left.max(1.) as f32;
    let last = gs.last_tarot_planet;
    let best = choices
        .iter()
        .filter(|c| table[c.slot].action_type == T::PlayHand)
        .map(|c| c.x[15])
        .fold(0_f32, f32::max);
    let boss = gs
        .round_resets
        .blind_choice(BlindSlot::Boss)
        .map(|b| b.key());
    let boss_next = crate::context::next_blind(gs) == Some(BlindSlot::Boss);
    let danger = matches!(
        boss,
        Some("bl_needle" | "bl_wall" | "bl_eye" | "bl_final_vessel" | "bl_final_heart")
    );
    let used = &gs.sets.used_vouchers;
    let reroll = used.contains(V_RETCON)
        || (used.contains(V_DIRECTORS_CUT) && !gs.round_resets.boss_rerolled);
    let sell_value = state[658] as f64 * 25.;
    let s = &mut state[704..736];
    s[..16].copy_from_slice(&counts);
    s[16] = f32::from(last.is_some_and(|id| id.get().set == CenterSet::Planet));
    s[17] = f32::from(last == Some(C_MERCURY));
    s[18] = f32::from(matches!(last, Some(C_HERMIT | C_TEMPERANCE)));
    s[19] = gs
        .areas
        .consumables()
        .iter()
        .filter(|c| c.facing == Facing::Front)
        .map(|c| c.sell_cost as f32 / 5.)
        .sum();
    s[20] = f32::from(danger);
    s[21] = f32::from(danger && boss_next);
    s[22] = f32::from(reroll && dollars - gs.bankrupt_at >= 10.);
    s[23] = f32::from(boss_next && gs.round_resets.hands <= 3.);
    s[24] = gs.shop_joker_max as f32 / 4.;
    s[25] = (gs.base_reroll_cost / 5.) as f32;
    s[26] = ((dollars - gs.interest_cap) / cost).clamp(-4., 4.) as f32;
    s[27] = ((dollars - gs.bankrupt_at) / cost / 5.).clamp(0., 4.) as f32;
    if gs.phase == Phase::SelectingHand {
        s[28] = best;
        s[29] = (hands * best).min(4.);
        s[30] = f32::from(best * hands < 1.);
        s[31] = f32::from(hands <= 1. && best < 1. && cr.discards_left > 0.);
    }

    for choice in choices {
        let a = table[choice.slot];
        let t = a.action_type;
        let x = &mut choice.x;
        if matches!(t, T::PlayHand | T::Discard) {
            play_signals(x, t == T::PlayHand, &counts, best, hands);
            continue;
        }
        let card = target(gs, a);
        let id = card.map(|c| c.center);
        let mut after = projected_cash(gs, a, card);
        if t == T::RerollBoss {
            after -= 10.;
        }
        let use_now = matches!(t, T::UseConsumable | T::BuyAndUse | T::PickPackCard);
        let sell = matches!(t, T::SellJoker | T::SellConsumable);
        if use_now {
            after += match id {
                Some(C_HERMIT) => after.clamp(0., 20.),
                Some(C_TEMPERANCE) => sell_value.min(50.),
                _ => 0.,
            };
        }
        x[64] = ((after - dollars) / 10.) as f32;
        x[65] = interest(gs, after) - interest(gs, dollars);
        x[66] = ((after - gs.interest_cap) / cost).clamp(-4., 4.) as f32;
        x[67] = f32::from(reroll && after - gs.bankrupt_at >= 10. && danger && boss_next);
        x[68] = counts[0] * f32::from(use_now && x[23] > 0.);
        x[69] = counts[1] * f32::from(x[28] > 0. && matches!(t, T::BuyCard | T::PickPackCard));
        x[70] = counts[2] * f32::from(sell && id != Some(J_CAMPFIRE));
        x[71] = counts[3] * f32::from(t == T::Reroll);
        x[72] = counts[4] * f32::from(use_now && x[24] > 0.);
        x[73] = counts[5] * f32::from(t == T::SkipPack);
        x[74] = counts[6] * x[64];
        x[75] = counts[7] * ((after.max(0.) / 5.).floor() - (dollars.max(0.) / 5.).floor()) as f32;
        x[76] = counts[8] * f32::from(x[22] > 0. && x[17] == 0.5);
        x[77] = counts[9]
            * f32::from(card.is_some_and(|c| c.is_joker() && c.center().blueprint_compat));
        if id == Some(C_FOOL) {
            x[79] = last.map_or(0., |id| (id.0 + 1) as f32);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jackdaw_core::debug::{AddKey, AddSpec};
    use jackdaw_core::game::Game;

    fn fixture(keys: &[&str]) -> Game {
        let mut game = Game::new_run(&crate::spec("SIGNALS")).unwrap();
        for key in keys {
            game.debug_add(&AddSpec::new(AddKey::parse(key).unwrap()))
                .unwrap();
        }
        game
    }

    fn use_first(gs: &GameState) -> [f32; WIDTH] {
        let action = FactoredAction::with_entity(T::UseConsumable, 0);
        let mut moves = [Choice::new(0, action)];
        let mut state = [0.; crate::STATE];
        enrich(gs, &mut state, &mut moves, &[action]);
        assert!(state.iter().all(|v| v.is_finite()));
        moves[0].x
    }

    #[test]
    fn fool_uses_the_public_consumable_history_only() {
        let mut game = fixture(&["c_fool"]);
        assert_eq!(use_first(&game.gs)[79], 0.);
        game.gs.last_tarot_planet = Some(C_MERCURY);
        assert_eq!(use_first(&game.gs)[79], (C_MERCURY.0 + 1) as f32);
        game.gs.areas.consumables_mut().into_at(0).facing = Facing::Back;
        assert_eq!(use_first(&game.gs)[79], 0.);
    }

    #[test]
    fn hidden_or_disabled_jokers_do_not_condition_moves() {
        let mut game = fixture(&["j_constellation", "j_flash"]);
        assert_eq!(active(&game.gs)[0], 1.);
        assert_eq!(active(&game.gs)[3], 1.);
        game.gs.areas.jokers_mut().into_at(0).facing = Facing::Back;
        game.gs.areas.jokers_mut().into_at(1).debuff = true;
        assert_eq!(active(&game.gs), [0.; 16]);
    }

    #[test]
    fn hermit_cash_includes_its_cap() {
        let mut game = fixture(&["c_hermit"]);
        game.gs.dollars = 12.;
        assert_eq!(use_first(&game.gs)[64], 1.2);
        game.gs.dollars = 30.;
        assert_eq!(use_first(&game.gs)[64], 2.);
    }

    #[test]
    fn discard_features_use_the_purple_seal_count() {
        let mut x = [0.; WIDTH];
        x[33] = 1.;
        play_signals(&mut x, false, &[0.; 16], 0.9, 1.);
        assert_eq!(x[67], 1.);
        assert_eq!(x[71], 1.);
        play_signals(&mut x, true, &[0.; 16], 0.9, 1.);
        assert_eq!(x[71], 0.);
    }

    #[test]
    fn pack_and_shop_account_for_skips_and_the_new_ante() {
        use crate::context::next_blind;
        use BlindSlot::{Big, Boss, Small};
        let mut game = fixture(&["c_hermit"]);
        let gs = &mut game.gs;
        gs.blind_on_deck = Some(Small);
        for phase in [Phase::Shop, Phase::PackOpening] {
            gs.phase = phase;
            gs.round_resets.set_blind_state(Small, "Upcoming");
            gs.round_resets.set_blind_state(Big, "Upcoming");
            gs.round_resets.set_blind_state(Boss, "Upcoming");
            assert_eq!(next_blind(gs), Some(Small));
            gs.round_resets.set_blind_state(Small, "Skipped");
            assert_eq!(next_blind(gs), Some(Big));
            gs.round_resets.set_blind_state(Big, "Defeated");
            assert_eq!(next_blind(gs), Some(Boss));
        }
    }

    #[test]
    fn saving_for_a_boss_reroll_requires_a_usable_voucher() {
        let mut game = fixture(&["c_hermit"]);
        let gs = &mut game.gs;
        gs.dollars = 7.;
        gs.blind_on_deck = Some(BlindSlot::Boss);
        gs.round_resets.blind_choices[BlindSlot::Boss.index()] =
            Some(jackdaw_data::blinds::BL_NEEDLE);
        // The Hermit doubles cash, crossing the $10 reroll threshold.
        assert_eq!(use_first(gs)[67], 0.);
        gs.sets.used_vouchers.insert(V_DIRECTORS_CUT);
        assert_eq!(use_first(gs)[67], 1.);
        gs.round_resets.boss_rerolled = true;
        assert_eq!(use_first(gs)[67], 0.);
        gs.sets.used_vouchers.insert(V_RETCON);
        assert_eq!(use_first(gs)[67], 1.);
        gs.dollars = 4.;
        assert_eq!(use_first(gs)[67], 0.);
        gs.bankrupt_at = -20.;
        assert_eq!(use_first(gs)[67], 1.);
    }
}
