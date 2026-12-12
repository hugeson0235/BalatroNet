//! Extra public features for long-range decisions. The first 640 state
//! entries and first 32 move entries keep the original model's layout.
use jackdaw_core::card::{Card, EditionKind, Facing, Seal};
use jackdaw_core::hand_eval::HandType;
use jackdaw_core::state::{BlindSlot, GameState, Phase};
use jackdaw_data::CenterSet;
use jackdaw_env::action::{ActionType as T, FactoredAction};

use crate::moves::{Choice, target};

/// Identify the current or upcoming blind from visible round progress.
/// In shops, the on-deck slot is refreshed only after leaving the shop.
/// Packs may be opened there or as a result of skipping a blind.
pub(super) fn next_blind(gs: &GameState) -> Option<BlindSlot> {
    if matches!(gs.phase, Phase::Shop | Phase::PackOpening) {
        return BlindSlot::ALL.into_iter().find(|&slot| {
            !matches!(
                gs.round_resets.blind_state(slot),
                "Defeated" | "Skipped" | "Hide"
            )
        });
    }
    gs.blind_on_deck
}

fn planet(key: &str) -> Option<HandType> {
    use HandType::*;
    Some(match key {
        "c_mercury" => Pair,
        "c_pluto" => HighCard,
        "c_uranus" => TwoPair,
        "c_jupiter" => Flush,
        "c_saturn" => Straight,
        "c_venus" => ThreeOfAKind,
        "c_earth" => FullHouse,
        "c_mars" => FourOfAKind,
        "c_neptune" => StraightFlush,
        "c_ceres" => FlushHouse,
        "c_planet_x" => FiveOfAKind,
        "c_eris" => FlushFive,
        _ => return None,
    })
}

pub(super) fn interest(gs: &GameState, dollars: f64) -> f32 {
    (dollars.max(0.).min(gs.interest_cap) / 5.).floor() as f32 * gs.interest_amount as f32
}

fn visible(c: &Card) -> bool {
    c.facing == Facing::Front
}

// A rough contribution to a typical pair, plus flags for scaling and economy.
// These are input features. The learned actor weighs them against item identity.
fn joker(gs: &GameState, c: &Card) -> [f32; 5] {
    let a = &c.ability;
    let mut flat = 0.;
    let mut chips = 0.;
    let mut factor = 1.;
    let mut scaling = 0.;
    let mut income = 0.;
    match c.center.key() {
        "j_joker" => flat = 4.,
        "j_jolly" => flat = 8.,
        "j_half" => flat = 20.,
        "j_sly" => chips = 50.,
        "j_abstract" => flat = 3. * gs.areas.jokers().len() as f32,
        "j_supernova" => {
            flat = gs.hands[HandType::Pair.index()].played as f32 + 1.;
            scaling = 1.;
        }
        "j_green_joker" | "j_trousers" | "j_ride_the_bus" | "j_red_card" | "j_fortune_teller"
        | "j_flash" | "j_ceremonial" => {
            flat = a.mult as f32;
            scaling = 1.;
        }
        "j_popcorn" | "j_swashbuckler" => flat = a.mult as f32,
        "j_raised_fist" | "j_misprint" => flat = 11.,
        "j_gros_michel" => flat = 15.,
        "j_stuntman" => chips = 250.,
        "j_banner" => chips = gs.round_resets.discards as f32 * 30.,
        "j_blue_joker" => chips = 80.,
        "j_bull" => chips = gs.dollars.max(0.) as f32 * 2.,
        "j_square" | "j_runner" | "j_castle" | "j_wee" | "j_ice_cream" => {
            chips = a.extra.table().and_then(|t| t.num("chips")).unwrap_or(0.) as f32;
            scaling = f32::from(c.center.key() != "j_ice_cream");
        }
        "j_hologram" | "j_constellation" | "j_vampire" | "j_lucky_cat" | "j_madness"
        | "j_campfire" | "j_throwback" | "j_obelisk" => {
            factor = a.x_mult as f32;
            scaling = 1.;
        }
        "j_ramen" | "j_stencil" => factor = a.x_mult as f32,
        "j_cavendish" | "j_card_sharp" | "j_blackboard" | "j_acrobat" => factor = 3.,
        "j_duo" | "j_photograph" => factor = 2.,
        "j_golden" | "j_business" | "j_to_the_moon" | "j_reserved_parking" | "j_rocket"
        | "j_mail" | "j_cloud_9" | "j_rebate" | "j_trading" | "j_faceless" => income = 1.,
        _ => {}
    }
    match c.edition.map(|e| e.kind) {
        Some(EditionKind::Foil) => chips += 50.,
        Some(EditionKind::Holo) => flat += 10.,
        Some(EditionKind::Polychrome) => factor *= 1.5,
        _ => {}
    }
    [
        (flat / 30.).clamp(0., 4.),
        (chips / 125.).clamp(0., 4.),
        (factor - 1.).clamp(0., 6.) / 2.,
        scaling,
        income,
    ]
}

pub(super) fn projected_cash(gs: &GameState, a: FactoredAction, c: Option<&Card>) -> f64 {
    let amount = c.map_or(0., |item| item.cost);
    gs.dollars
        + match a.action_type {
            T::Reroll => -gs.current_round.reroll_cost,
            T::BuyCard | T::OpenBooster | T::BuyAndUse | T::RedeemVoucher => -amount,
            T::SellJoker | T::SellConsumable => c.map_or(0., |item| item.sell_cost),
            _ => 0.,
        }
}

fn remaining(gs: &GameState, a: FactoredAction, x: &mut [f32]) {
    let Some(chosen) = a.card_target else { return };
    let sel = chosen.as_slice();
    let mut ranks = [0u8; 15];
    let mut suits = [0u8; 4];
    let mut held = 0.;
    for (i, c) in gs.areas.hand().iter().enumerate() {
        if !visible(c) {
            continue;
        }
        let id = c.get_id().unwrap_or(0) as usize;
        if sel.contains(&(i as u8)) {
            x[0] += f32::from(c.debuff);
            x[1] += f32::from(c.seal == Some(Seal::Purple));
            x[2] += f32::from(!c.debuff && matches!(id, 11..=13));
            x[3] += f32::from(c.center.key() != "c_base");
            x[4] += f32::from(c.seal == Some(Seal::Gold));
        } else {
            if id > 0 {
                ranks[id] += 1;
            }
            let bits = c.flush_suits(false);
            for (s, v) in suits.iter_mut().enumerate() {
                *v += u8::from((bits & (1 << s)) != 0);
            }
            x[5] += f32::from(c.seal == Some(Seal::Blue));
            x[6] += f32::from(!c.debuff && c.center.key() == "m_gold");
            x[7] += f32::from(c.get_chip_h_x_mult() > 1.);
            x[8] += f32::from(bits & 5 == 0);
            held += 1.;
        }
    }
    x[9] = ranks.iter().filter(|&&v| v > 1).count() as f32 / 3.;
    x[10] = *ranks.iter().max().unwrap() as f32 / 4.;
    x[11] = *suits.iter().max().unwrap() as f32 / 5.;
    x[12] = held / 8.;
    x[13] = gs.current_round.hands_left as f32 / 4.;
    x[14] = gs.current_round.discards_left as f32 / 4.;
}

/// Late in a run, the saved cash has fewer opportunities to earn interest.
/// Counter particularly costly bosses when the relevant tag or voucher is
/// offered. The policy also gets the unmodified item and hand features.
fn tactical_score(gs: &GameState, a: FactoredAction, choice: &Choice) -> f32 {
    let rr = &gs.round_resets;
    let upcoming = rr.blind_choice(BlindSlot::Boss).map_or("", |b| b.key());
    let vessel = upcoming == "bl_final_vessel";
    let trouble = |key: &str| matches!(key, "bl_needle" | "bl_wall" | "bl_final_vessel");
    match a.action_type {
        T::RerollBoss if vessel || trouble(upcoming) && gs.dollars >= 14. => 18.,
        T::SkipBlind if vessel => {
            let tag = gs
                .blind_on_deck
                .filter(|&slot| slot != BlindSlot::Boss)
                .and_then(|slot| rr.blind_tags.and_then(|t| t[slot.index()]));
            if tag.is_some_and(|t| t.key() == "tag_boss") {
                18.
            } else {
                0.
            }
        }
        T::SellJoker
            if gs
                .blind
                .as_ref()
                .is_some_and(|b| !b.disabled && b.key.is_some_and(|k| trouble(k.key())))
                && target(gs, a).is_some_and(|c| c.center.key() == "j_luchador") =>
        {
            18.
        }
        T::RedeemVoucher
            if (gs.dollars >= 26. || (vessel && gs.dollars >= 14.))
                && target(gs, a).is_some_and(|c| c.center.key() == "v_directors_cut") =>
        {
            10.
        }
        T::NextRound => {
            let last = rr.ante >= gs.win_ante && next_blind(gs) == Some(BlindSlot::Boss);
            let late = rr.ante >= gs.win_ante - 1.;
            if last && gs.dollars > 4. {
                -4. - f32::from(gs.dollars > 12.)
            } else if late && gs.dollars > 12. {
                -1.
            } else {
                0.
            }
        }
        T::SwapJokersRight => 2.,
        T::PickPackCard if target(gs, a).is_some_and(|c| c.seal == Some(Seal::Blue)) => 2.,
        T::PlayHand if choice.x[25] > 0.34 => -1.5,
        _ => 0.,
    }
}

/// State positions 640..646 hold categorical IDs, followed by 26 scalars.
pub fn enrich(gs: &GameState, state: &mut [f32], choices: &mut [Choice], table: &[FactoredAction]) {
    let rr = &gs.round_resets;
    let boss = rr.blind_choice(BlindSlot::Boss);
    state[640] = boss.map_or(0., |b| (b.0 + 1) as f32);
    if let Some(tags) = rr.blind_tags {
        for (i, t) in tags.iter().enumerate() {
            state[641 + i] = t.map_or(0., |k| (k.0 + 1) as f32);
        }
    }
    let mut team = [0f32; 5];
    let mut sell_value = 0.;
    let mut max_offer = [0f32; 5];
    let mut visible_jokers = 0.;
    for (i, c) in gs
        .areas
        .jokers()
        .iter()
        .enumerate()
        .filter(|(_, c)| visible(c))
    {
        if (5..8).contains(&i) {
            state[643 + i - 5] = (c.center.0 + 1) as f32;
        }
        for (v, s) in team.iter_mut().zip(joker(gs, c)) {
            *v += s;
        }
        sell_value += c.sell_cost;
        visible_jokers += 1.;
    }
    let mut offer_count = 0.;
    for c in gs
        .areas
        .shop_jokers()
        .iter()
        .chain(gs.areas.pack_cards())
        .filter(|c| visible(c) && c.is_joker())
    {
        offer_count += 1.;
        for (v, s) in max_offer.iter_mut().zip(joker(gs, c)) {
            *v = v.max(s);
        }
    }
    let stats = &mut state[646..];
    stats[..5].copy_from_slice(&team);
    stats[5..10].copy_from_slice(&max_offer);
    stats[10] = interest(gs, gs.dollars) / 5.;
    stats[11] = ((gs.dollars - gs.interest_cap) / 10.).clamp(-3., 5.) as f32;
    stats[12] = (sell_value / 25.) as f32;
    stats[13] = rr.hands as f32 / 4.;
    stats[14] = rr.discards as f32 / 4.;
    stats[15] = gs.current_round.hands_played as f32 / 4.;
    stats[16] = gs.current_round.discards_used as f32 / 4.;
    stats[17] = boss.map_or(0., |b| b.get().mult as f32 / 4.);
    stats[18] = f32::from(rr.boss_rerolled);
    stats[19] = visible_jokers / 5.;
    stats[20] = offer_count / 3.;
    stats[21] = f32::from(next_blind(gs) == Some(BlindSlot::Boss));
    stats[22] = f32::from(rr.ante >= gs.win_ante);
    stats[23] = f32::from(rr.ante >= gs.win_ante && next_blind(gs) == Some(BlindSlot::Boss));
    stats[24] = (gs.consumable_slots - gs.areas.consumables().len() as f64) as f32 / 2.;
    stats[25] = (gs.current_round.reroll_cost_increase / 10.).min(5.) as f32;

    for choice in choices {
        let a = table[choice.slot];
        choice.x[47] = tactical_score(gs, a, choice);
        let x = &mut choice.x[32..];
        if matches!(a.action_type, T::PlayHand | T::Discard) {
            remaining(gs, a, x);
            continue;
        }
        let c = target(gs, a);
        let after = projected_cash(gs, a, c);
        x[10] = ((after - gs.interest_cap) / 10.).clamp(-3., 5.) as f32;
        x[11] = (interest(gs, after) - interest(gs, gs.dollars)) / 2.;
        x[12] = f32::from(after >= gs.interest_cap);
        x[13] = f32::from(gs.areas.jokers().len() as f64 >= gs.joker_slots);
        x[14] = (gs.current_round.reroll_cost / 5.) as f32;
        let Some(c) = c else {
            continue;
        };
        if c.is_joker() {
            let strength = joker(gs, c);
            x[..5].copy_from_slice(&strength);
            for i in 0..5 {
                x[5 + i] = if a.action_type == T::SellJoker {
                    max_offer[i] - strength[i]
                } else {
                    team[i] - strength[i]
                };
            }
        } else if let Some(h) = planet(c.center.key()) {
            let hs = &gs.hands[h.index()];
            x[0] = ((hs.level - 1.) / 6.) as f32;
            x[1] = ((hs.played + 1.).ln() / 4.) as f32;
            x[2] = hs.played_this_round as f32 / 4.;
            x[3] = f32::from(h == gs.current_round.most_played_poker_hand);
            x[4] = f32::from(gs.last_hand_played == Some(h));
        } else if matches!(c.set(), CenterSet::Tarot | CenterSet::Spectral) {
            x[0] = match c.center.key() {
                "c_hermit" => after.clamp(0., 20.) as f32 / 20.,
                "c_temperance" => sell_value.min(50.) as f32 / 20.,
                _ => 0.,
            };
        } else if c.set() == CenterSet::Booster {
            x[0] = c.center().config_num("extra").unwrap_or(0.) as f32 / 5.;
            x[1] = c.center().config_num("choose").unwrap_or(0.) as f32 / 2.;
        } else if let Some(id) = c.get_id() {
            x[0] = id as f32 / 14.;
            x[1] = f32::from(c.seal == Some(Seal::Blue));
            x[2] = f32::from(c.seal == Some(Seal::Purple));
            x[3] = f32::from(c.seal == Some(Seal::Red));
            x[4] = f32::from(c.center.key() == "m_steel");
            x[5] = f32::from(c.center.key() == "m_gold");
        }
    }
}
