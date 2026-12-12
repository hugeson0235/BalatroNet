//! A stable ordering for known Joker effects. Every proposed move is a
//! neighbouring swap from the Gym table. Only inversions are offered, so
//! finishing a reordering cannot generate an invitation to undo it.
use jackdaw_core::card::{Card, EditionKind, Facing};
use jackdaw_core::hand_eval::HandType;
use jackdaw_core::state::GameState;

#[derive(Clone, Copy, Debug)]
pub struct Power {
    pub chips: f32,
    pub mult: f32,
    pub factor: f32,
}

impl Default for Power {
    fn default() -> Self {
        Self {
            chips: 0.,
            mult: 0.,
            factor: 1.,
        }
    }
}

impl Power {
    pub fn add(self, extra: Self) -> Self {
        Self {
            chips: self.chips + extra.chips,
            mult: self.mult + extra.mult,
            factor: self.factor * extra.factor,
        }
    }

    fn priority(self) -> u8 {
        if self.factor > 1.01 { 4 } else { 1 }
    }
}

fn counter(c: &Card) -> f32 {
    c.ability
        .extra
        .table()
        .and_then(|x| x.num("chips"))
        .unwrap_or(0.) as f32
}

fn is_copy(card: &Card) -> bool {
    matches!(card.center.key(), "j_blueprint" | "j_brainstorm")
}

// A typical repeated Pair, with partial credit for intermittent effects.
// This is an estimate of value, not a transition or a hidden-hand preview.
pub fn estimate(gs: &GameState, c: &Card) -> Power {
    if c.facing == Facing::Back {
        return Power::default();
    }
    let a = &c.ability;
    let mut chips = 0.;
    let mut mult = 0.;
    let mut factor = 1.;
    match c.center.key() {
        "j_joker" => mult = 4.,
        "j_jolly" => mult = 8.,
        "j_half" => mult = 19.,
        "j_sly" => chips = 50.,
        "j_abstract" => mult = 3. * (gs.areas.jokers().len() as f32).max(2.),
        "j_supernova" => mult = gs.hands[HandType::Pair.index()].played as f32 + 1.,
        "j_green_joker" => mult = a.mult as f32 + 1.,
        "j_trousers" | "j_ride_the_bus" | "j_red_card" | "j_flash" | "j_ceremonial"
        | "j_popcorn" | "j_swashbuckler" => mult = a.mult as f32,
        "j_fortune_teller" => {
            mult = gs
                .consumeable_usage
                .totals
                .get("tarot")
                .copied()
                .unwrap_or(0.) as f32
        }
        "j_raised_fist" => mult = 10.,
        "j_misprint" => mult = 11.,
        "j_gros_michel" => mult = 15.,
        "j_stuntman" => chips = 250.,
        "j_banner" => chips = gs.round_resets.discards as f32 * 28.,
        "j_blue_joker" => chips = 78.,
        "j_bull" => chips = gs.dollars.max(0.) as f32 * 2.,
        "j_bootstraps" => mult = (gs.dollars.max(0.) as f32 / 5.).floor() * 2.,
        "j_square" | "j_runner" | "j_castle" | "j_wee" | "j_ice_cream" => chips = counter(c),
        "j_odd_todd" => chips = 33.,
        "j_even_steven" => mult = 4.5,
        "j_fibonacci" => mult = 8.,
        "j_scholar" => {
            chips = 12.;
            mult = 2.;
        }
        "j_scary_face" => chips = 22.,
        "j_smiley" => mult = 4.,
        "j_walkie_talkie" => {
            chips = 6.;
            mult = 2.4;
        }
        "j_shoot_the_moon" => mult = 7.,
        "j_hanging_chad" => chips = 16.,
        "j_arrowhead" => chips = 28.,
        "j_onyx_agate" => mult = 4.,
        "j_hologram" | "j_constellation" | "j_vampire" | "j_lucky_cat" | "j_madness"
        | "j_campfire" | "j_throwback" | "j_obelisk" | "j_ramen" | "j_stencil" | "j_yorick"
        | "j_caino" => factor = (a.x_mult as f32).max(1.),
        "j_cavendish" => factor = 3.,
        "j_card_sharp" => factor = 2.25,
        "j_blackboard" => factor = 2.05,
        "j_acrobat" => factor = 1.5,
        "j_duo" => factor = 2.,
        "j_photograph" => factor = 1.07,
        "j_seeing_double" => factor = 1.32,
        "j_drivers_license" if a.tally.unwrap_or(0.) >= 16. => factor = 3.,
        "j_steel_joker" => factor = 1. + 0.2 * a.tally.unwrap_or(0.) as f32,
        "j_baseball" => {
            factor = 1.5_f32.powi(
                gs.areas
                    .jokers()
                    .iter()
                    .filter(|x| x.facing == Facing::Front && x.center().rarity == Some(2))
                    .count() as i32,
            )
        }
        _ => (),
    }
    Power {
        chips,
        mult,
        factor,
    }
}

pub fn edition(c: &Card) -> Power {
    let mut p = Power::default();
    if c.facing == Facing::Front {
        match c.edition.map(|e| e.kind) {
            Some(EditionKind::Foil) => p.chips = 50.,
            Some(EditionKind::Holo) => p.mult = 10.,
            Some(EditionKind::Polychrome) => p.factor = 1.5,
            _ => (),
        }
    }
    p
}

fn priority(c: &Card) -> u8 {
    if c.ability.x_mult > 1.
        || matches!(c.edition.map(|e| e.kind), Some(EditionKind::Polychrome))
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
                | "j_family"
                | "j_tribe"
                | "j_order"
                | "j_seeing_double"
                | "j_flower_pot"
                | "j_steel_joker"
                | "j_drivers_license"
                | "j_loyalty_card"
        )
    {
        4
    } else {
        1
    }
}

pub fn order(gs: &GameState) -> Vec<u8> {
    let cards = gs.areas.jokers();
    if cards.len() < 2 || cards.iter().any(|c| c.facing == Facing::Back) {
        return vec![];
    }
    let mut keys = cards.iter().map(priority).collect::<Vec<_>>();
    if !cards.iter().any(is_copy) {
        return keys;
    }
    let hand = &gs.hands[HandType::Pair.index()];
    let base = Power {
        chips: hand.chips as f32 + 16.,
        mult: hand.mult as f32,
        factor: 1.,
    };
    let roster = cards
        .iter()
        .fold(base, |acc, c| acc.add(estimate(gs, c)).add(edition(c)));
    let brainstorm = cards.iter().any(|c| c.center.key() == "j_brainstorm");
    let pick = |front: bool| {
        cards
            .iter()
            .enumerate()
            .filter(|(_, c)| !c.debuff && c.center().blueprint_compat && !is_copy(c))
            .map(|(i, c)| {
                let p = estimate(gs, c);
                let chips = (roster.chips + p.chips) / roster.chips.max(1.);
                let mut value = (roster.mult + p.mult) / roster.mult.max(1.) * p.factor * chips;
                // Putting a multiplier first forfeits its effect on later +Mult.
                if front && p.factor > 1. {
                    value *=
                        (base.mult + (roster.mult - base.mult) / p.factor) / roster.mult.max(1.);
                }
                (i, value, c.center.0)
            })
            .max_by(|a, b| a.1.total_cmp(&b.1).then(a.2.cmp(&b.2)))
            .map(|x| x.0)
    };
    let left = if brainstorm { pick(true) } else { None };
    let target = pick(false);
    let mut copy_key = 1;
    if let Some(i) = target {
        let p = estimate(gs, &cards[i]);
        keys[i] = if p.priority() > 1 { 6 } else { 3 };
        copy_key = keys[i] - 1;
    }
    if let Some(i) = left {
        keys[i] = 0;
        let k = estimate(gs, &cards[i]).priority();
        for (j, c) in cards.iter().enumerate() {
            if c.center.key() == "j_brainstorm" {
                keys[j] = k;
            }
        }
        if target == left {
            // Blueprint can also copy the leftmost card through Brainstorm.
            if let Some(j) = cards.iter().position(|c| c.center.key() == "j_brainstorm") {
                keys[j] = if k == 4 { 6 } else { 3 };
                copy_key = keys[j] - 1;
            }
        }
    }
    for (j, c) in cards.iter().enumerate() {
        if c.center.key() == "j_blueprint" {
            keys[j] = copy_key;
        }
    }
    keys
}

#[cfg(test)]
mod tests {
    use super::*;
    use jackdaw_core::debug::{AddKey, AddSpec};
    use jackdaw_core::game::Game;

    fn setup(keys: &[&str]) -> Game {
        let mut g = Game::new_run(&crate::spec("LINEUP")).unwrap();
        for k in keys {
            g.debug_add(&AddSpec::new(AddKey::parse(k).unwrap()))
                .unwrap();
        }
        g
    }

    #[test]
    fn copy_has_an_effective_neighbour() {
        let mut g = setup(&["j_cavendish", "j_blueprint", "j_half"]);
        let keys = order(&g.gs);
        assert!(keys[2] < keys[1] && keys[1] < keys[0]);
        g.gs.areas.jokers_mut().get_mut(0).unwrap().facing = Facing::Back;
        assert!(order(&g.gs).is_empty());
    }

    #[test]
    fn chips_or_flat_mult_precede_multiplication() {
        let g = setup(&["j_card_sharp", "j_banner", "j_half", "j_cavendish"]);
        let keys = order(&g.gs);
        assert!(keys[0] > keys[1] && keys[2] < keys[3]);
    }
}
