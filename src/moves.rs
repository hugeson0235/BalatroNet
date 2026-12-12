//! Compress the legal table into a short list of decisions described by their
//! effects. An option always points back to an actual Jackdaw table index.
use jackdaw_core::card::{Card, EditionKind, Facing, Seal};
use jackdaw_core::state::GameState;
use jackdaw_data::CenterSet;
use jackdaw_env::action::{ActionType as T, FactoredAction};
use jackdaw_env::env::GymEnv;

use crate::{OPTIONS, WIDTH, play};

#[derive(Clone, Copy)]
pub struct Choice {
    pub slot: usize,
    pub x: [f32; WIDTH],
}

impl Choice {
    pub fn new(slot: usize, a: FactoredAction) -> Self {
        let mut x = [0.; WIDTH];
        x[0] = 1.;
        x[1] = a.action_type.index() as f32;
        if let Some(e) = a.entity_target {
            x[5] = (e + 1) as f32 / 10.;
        }
        if let Some(cards) = a.card_target {
            x[6] = cards.len() as f32 / 5.;
            for &i in cards.as_slice() {
                if i < 8 {
                    x[7 + i as usize] = 1.;
                }
            }
        }
        Self { slot, x }
    }
}

fn visible(c: &Card) -> bool {
    c.facing == Facing::Front
}

pub(super) fn target(gs: &GameState, a: FactoredAction) -> Option<&Card> {
    let i = a.entity_target? as usize;
    let v = &gs.areas;
    match a.action_type {
        T::BuyCard | T::BuyAndUse => v.shop_jokers().get(i),
        T::SellJoker | T::SwapJokersLeft | T::SwapJokersRight => v.jokers().get(i),
        T::SellConsumable | T::UseConsumable => v.consumables().get(i),
        T::RedeemVoucher => v.shop_vouchers().get(i),
        T::OpenBooster => v.shop_booster().get(i),
        T::PickPackCard => v.pack_cards().get(i),
        _ => None,
    }
    .filter(|c| visible(c))
}

fn center(c: &Card) -> f32 {
    if visible(c) {
        (c.center.0 + 1) as f32
    } else {
        0.
    }
}

fn edition(c: &Card) -> f32 {
    match c.edition.map(|e| e.kind) {
        Some(EditionKind::Negative) => 1.4,
        Some(EditionKind::Polychrome) => 1.2,
        Some(EditionKind::Holo) => 1.1,
        Some(EditionKind::Foil) => 0.9,
        None => 0.,
    }
}

/// Soft preferences for the initial policy. PPO can learn a different ranking.
pub fn joker_value(key: &str) -> f32 {
    match key {
        "j_blueprint" | "j_brainstorm" | "j_hologram" | "j_constellation" | "j_cavendish"
        | "j_card_sharp" | "j_stuntman" | "j_blackboard" | "j_vampire" | "j_drivers_license"
        | "j_campfire" | "j_throwback" | "j_baseball" | "j_acrobat" | "j_duo" | "j_trio" => 1.7,
        "j_half" | "j_abstract" | "j_fortune_teller" | "j_green_joker" | "j_supernova"
        | "j_gros_michel" | "j_ride_the_bus" | "j_red_card" | "j_trousers" | "j_square"
        | "j_ice_cream" | "j_blue_joker" | "j_banner" | "j_popcorn" | "j_swashbuckler"
        | "j_walkie_talkie" | "j_even_steven" | "j_odd_todd" | "j_scholar" | "j_fibonacci"
        | "j_misprint" | "j_castle" | "j_runner" | "j_sly" | "j_jolly" | "j_ceremonial"
        | "j_stencil" | "j_ramen" | "j_wee" | "j_splash" | "j_dna" | "j_erosion" | "j_hiker" => 1.0,
        "j_credit_card" | "j_golden" | "j_rocket" | "j_business" | "j_egg" | "j_mail"
        | "j_mime" | "j_satellite" | "j_to_the_moon" | "j_reserved_parking" | "j_faceless"
        | "j_delayed_grat" => 0.1,
        "j_seance" | "j_smeared" | "j_juggler" | "j_chicot" | "j_matador" | "j_luchador"
        | "j_merry_andy" | "j_chaos" | "j_diet_cola" | "j_marble" | "j_sixth_sense"
        | "j_ring_master" | "j_oops" | "j_shortcut" | "j_drunkard" => -0.75,
        _ => 0.35,
    }
}

fn item_score(c: &Card) -> f32 {
    match c.set() {
        CenterSet::Joker => joker_value(c.center.key()) + edition(c),
        CenterSet::Planet => match c.center.key() {
            "c_mercury" | "c_uranus" | "c_jupiter" | "c_venus" => 0.65,
            "c_saturn" | "c_earth" | "c_pluto" => 0.25,
            _ => -0.4,
        },
        CenterSet::Tarot => match c.center.key() {
            "c_temperance" | "c_hermit" | "c_judgement" | "c_wheel_of_fortune" | "c_emperor" => 0.6,
            _ => 0.,
        },
        CenterSet::Booster => match c.center().kind {
            Some("Buffoon") => 1.3,
            Some("Celestial") => 0.35,
            Some("Arcana") => 0.25,
            _ => 0.,
        },
        _ => 0.,
    }
}

fn item_features(gs: &GameState, a: FactoredAction, c: &Card, x: &mut [f32; WIDTH]) {
    x[2] = center(c);
    x[15] = c.cost as f32 / 10.;
    x[16] = c.sell_cost as f32 / 10.;
    x[17] = c.center().rarity.unwrap_or_default() as f32 / 4.;
    x[18] = edition(c);
    x[19] = item_score(c);
    x[20] = ((gs.dollars - c.cost) / 25.).clamp(-1., 2.) as f32;
    x[21] = f32::from(c.debuff);
    let kind = match c.set() {
        CenterSet::Joker => 0,
        CenterSet::Planet => 1,
        CenterSet::Tarot => 2,
        CenterSet::Booster => 3,
        CenterSet::Spectral => 4,
        CenterSet::Voucher => 5,
        _ => 6,
    };
    x[22 + kind] = 1.;
    x[29] = c.ability.mult.clamp(-50., 100.) as f32 / 20.;
    x[30] = c.ability.x_mult.clamp(0., 10.) as f32 / 3.;
    x[31] = f32::from(c.ability.eternal);
    let shop_tax = if gs.dollars < 10. {
        0.5
    } else if gs.dollars - c.cost >= 25. {
        -0.25
    } else {
        0.
    };
    let full = gs.areas.jokers().len() as f64 >= gs.joker_slots;
    let early = gs.areas.jokers().len() < 2;
    x[4] = match a.action_type {
        T::BuyCard if kind == 0 => 0.25 + x[19] + if early { 1.65 } else { 0.25 } - 0.4 * shop_tax,
        T::BuyCard => -1.4 + x[19] - shop_tax,
        T::BuyAndUse => -0.45 + x[19] - shop_tax,
        T::SellJoker => {
            if full {
                -1.8 - x[19] * 1.75
            } else {
                -4.5 - x[19]
            }
        }
        T::SellConsumable => -2.5,
        T::UseConsumable => 1.25 + x[19],
        T::PickPackCard => 1.6 + x[19],
        T::OpenBooster if c.center().kind == Some("Buffoon") && !full => 2.5,
        T::OpenBooster => -0.7 + x[19] - shop_tax,
        T::RedeemVoucher => -2.3 - shop_tax,
        _ => x[4],
    };
}

fn target_preference(gs: &GameState, a: FactoredAction) -> f32 {
    let Some(sel) = a.card_target else {
        return 0.;
    };
    let mut pref = 0.;
    let destroy =
        target(gs, a).is_some_and(|c| matches!(c.center.key(), "c_hanged_man" | "c_death"));
    for &i in sel.as_slice() {
        if let Some(c) = gs.areas.hand().get(i as usize).filter(|c| visible(c)) {
            let rank = c.get_id().unwrap_or(0) as f32;
            pref += 1.5 + if destroy { 1. - rank / 14. } else { rank / 14. };
        }
    }
    pref
}

fn arrange(gs: &GameState, a: FactoredAction) -> bool {
    if !matches!(a.action_type, T::SwapJokersRight) {
        return false;
    }
    let i = a.entity_target.unwrap() as usize;
    let jokers = gs.areas.jokers();
    let (Some(l), Some(r)) = (jokers.get(i), jokers.get(i + 1)) else {
        return false;
    };
    let times = |c: &Card| {
        c.ability.x_mult > 1.
            || matches!(
                c.center.key(),
                "j_card_sharp"
                    | "j_acrobat"
                    | "j_blackboard"
                    | "j_baseball"
                    | "j_duo"
                    | "j_trio"
                    | "j_stencil"
                    | "j_hologram"
                    | "j_constellation"
                    | "j_cavendish"
            )
    };
    visible(l)
        && visible(r)
        && times(l)
        && !times(r)
        && !matches!(r.center.key(), "j_blueprint" | "j_brainstorm")
}

pub fn encode(env: &GymEnv, state: &mut [f32], out: &mut [f32], indices: &mut [usize]) -> usize {
    let gs = &env.game().gs;
    let areas = &gs.areas;
    // Identity slots for a shared embedding. Ignore the identities of flipped cards.
    state[614..].fill(0.);
    for (j, c) in areas.jokers().iter().take(5).enumerate() {
        state[614 + j] = center(c);
    }
    for (j, c) in areas.consumables().iter().take(2).enumerate() {
        state[619 + j] = center(c);
    }
    for (j, c) in areas
        .shop_jokers()
        .iter()
        .chain(areas.shop_vouchers())
        .chain(areas.shop_booster())
        .take(10)
        .enumerate()
    {
        state[621 + j] = center(c);
    }
    for (j, c) in areas.pack_cards().iter().take(5).enumerate() {
        state[631 + j] = center(c);
    }
    state[636] = gs
        .blind
        .as_ref()
        .and_then(|b| b.key)
        .map_or(0., |id| (id.0 + 1) as f32);
    state[637] = (gs.dollars / 25.).clamp(-2., 4.) as f32;
    state[638] = (gs.joker_slots - areas.jokers().len() as f64) as f32 / 5.;
    state[639] = areas
        .hand()
        .iter()
        .filter(|c| visible(c) && c.seal == Some(Seal::Blue))
        .count() as f32;
    let table = env.table().actions();
    let mut choices = Vec::with_capacity(OPTIONS);
    let n = table
        .iter()
        .take_while(|a| matches!(a.action_type, T::PlayHand | T::Discard))
        .count();
    if n > 0 {
        play::add(gs, &table[..n], &mut choices);
    }
    let mut slot = n;
    while slot < table.len() {
        let mut selected = slot;
        let a = table[slot];
        slot += 1;
        if a.action_type.is_free() && !arrange(gs, a) {
            continue;
        }
        if a.card_target.is_some() {
            let mut best = target_preference(gs, a);
            while slot < table.len()
                && table[slot].action_type == a.action_type
                && table[slot].entity_target == a.entity_target
            {
                let s = target_preference(gs, table[slot]);
                if s > best {
                    selected = slot;
                    best = s;
                }
                slot += 1;
            }
        }
        let a = table[selected];
        let mut choice = Choice::new(selected, a);
        choice.x[4] = match a.action_type {
            T::SelectBlind => 1.9,
            T::SkipBlind => -2.0,
            T::Reroll => {
                if gs.dollars > 26. {
                    -0.7
                } else {
                    -2.6
                }
            }
            T::SkipPack => -0.4,
            T::SwapJokersRight => 1.2,
            T::RerollBoss => -3.,
            _ => 0.,
        };
        if let Some(c) = target(gs, a) {
            item_features(gs, a, c, &mut choice.x);
        }
        choices.push(choice);
    }
    if choices.is_empty() {
        choices.push(Choice::new(0, table[0]));
    }
    crate::context::enrich(gs, state, &mut choices, &table);
    if choices.len() > OPTIONS {
        choices.sort_by(|a, b| b.x[4].total_cmp(&a.x[4]));
        choices.truncate(OPTIONS);
    }
    let count = choices.len();
    for (i, c) in choices.iter().enumerate() {
        indices[i] = c.slot;
        out[i * WIDTH..(i + 1) * WIDTH].copy_from_slice(&c.x);
    }
    count
}
