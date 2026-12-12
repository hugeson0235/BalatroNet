//! Candidate generation for a dealt hand. Scores are estimates from face-up
//! cards. No trial steps, hidden draw order or future random results are used.
use crate::moves::Choice;
use jackdaw_core::card::{Card, EditionKind, Facing, Seal};
use jackdaw_core::hand_eval::{EvalCard, EvalFlags, HandType};
use jackdaw_core::state::GameState;
use jackdaw_env::action::{ActionType as T, FactoredAction};

const UNKNOWN: EvalCard = EvalCard {
    id: None,
    flush_suits: 0,
    nominal: 0.,
};

#[derive(Clone, Copy)]
struct Face {
    eval: EvalCard,
    chips: f32,
    add: f32,
    times: f32,
    held: f32,
    keep: f32,
    discard: f32,
    hidden: bool,
    active: bool,
    face: bool,
    repeats: i32,
    held_add: f32,
}

impl Face {
    fn new(c: &Card, gs: &GameState, smeared: bool, jokers: &[&Card]) -> Self {
        if c.facing == Facing::Back {
            return Self {
                eval: UNKNOWN,
                chips: 0.,
                add: 0.,
                times: 1.,
                held: 1.,
                keep: 0.,
                discard: 0.35,
                hidden: true,
                active: false,
                face: false,
                repeats: 0,
                held_add: 0.,
            };
        }
        let id = c.get_id();
        let rank = id.unwrap_or(0);
        let eval = EvalCard {
            id,
            flush_suits: c.flush_suits(smeared),
            nominal: rank as f64,
        };
        let mut chips = c.get_chip_bonus() as f32;
        let mut add = if c.debuff {
            0.
        } else if c.center.key() == "m_lucky" {
            4.
        } else {
            c.ability.mult as f32
        };
        let mut times = (c.get_chip_x_mult() as f32).max(1.);
        let mut held = (c.get_chip_h_x_mult() as f32).max(1.);
        let mut repeats = 1;
        let mut held_repeats = 1;
        let mut held_add = 0.;
        let face = !c.debuff
            && (matches!(rank, 11..=13) || jokers.iter().any(|j| j.center.key() == "j_pareidolia"));
        let mut keep = 0.;
        let mut discard = 0.;
        if !c.debuff {
            match c.edition.map(|e| e.kind) {
                Some(EditionKind::Holo) => add += 10.,
                Some(EditionKind::Foil) => chips += 50.,
                Some(EditionKind::Polychrome) => times *= 1.5,
                _ => {}
            }
            match c.seal {
                Some(Seal::Red) => {
                    repeats += 1;
                    held_repeats += 1;
                }
                Some(Seal::Blue) => keep += 1.3,
                Some(Seal::Purple) => discard += 2.,
                _ => {}
            }
            if c.center.key() == "m_gold" {
                keep += 0.5;
            }
            for j in jokers {
                let suits = eval.flush_suits;
                match j.center.key() {
                    "j_odd_todd" if matches!(rank, 3 | 5 | 7 | 9 | 14) => chips += 31.,
                    "j_even_steven" if matches!(rank, 2 | 4 | 6 | 8 | 10) => add += 4.,
                    "j_fibonacci" if matches!(rank, 2 | 3 | 5 | 8 | 14) => add += 8.,
                    "j_scholar" if rank == 14 => {
                        chips += 20.;
                        add += 4.;
                    }
                    "j_walkie_talkie" if matches!(rank, 4 | 10) => {
                        chips += 10.;
                        add += 4.;
                    }
                    "j_smiley" if face => add += 5.,
                    "j_mime" => held_repeats += 1,
                    "j_seltzer" => repeats += 1,
                    "j_dusk" if gs.current_round.hands_left == 1. => repeats += 1,
                    "j_shoot_the_moon" if rank == 12 => held_add += 13.,
                    "j_mail" if rank == gs.current_round.mail_card as u8 => discard += 2.,
                    "j_castle" if suits & gs.current_round.castle_card.flush_bit() != 0 => {
                        discard += 0.7
                    }
                    "j_ancient"
                        if gs
                            .current_round
                            .ancient_card
                            .is_some_and(|s| s.flush_bit() & suits != 0) =>
                    {
                        times *= 1.5
                    }
                    "j_wee" if rank == 2 => chips += 8.,
                    "j_scary_face" if face => chips += 30.,
                    "j_sock_and_buskin" if face => repeats += 1,
                    "j_baron" if rank == 13 => held *= 1.5,
                    "j_hack" if matches!(rank, 2..=5) => repeats += 1,
                    "j_arrowhead" if suits & 1 != 0 => chips += 50.,
                    "j_onyx_agate" if suits & 4 != 0 => add += 7.,
                    "j_bloodstone" if suits & 2 != 0 => times *= 1.25,
                    "j_wrathful_joker" if suits & 1 != 0 => add += 3.,
                    "j_lusty_joker" if suits & 2 != 0 => add += 3.,
                    "j_gluttenous_joker" if suits & 4 != 0 => add += 3.,
                    "j_greedy_joker" if suits & 8 != 0 => add += 3.,
                    _ => (),
                }
            }
        }
        Self {
            eval,
            chips,
            add,
            times,
            repeats,
            face,
            active: !c.debuff,
            held_add: held_add * held_repeats as f32,
            held: held.powi(held_repeats),
            keep,
            discard,
            hidden: false,
        }
    }
}

#[derive(Clone, Copy)]
struct Bonus {
    chips: f32,
    add: f32,
    times: f32,
}

/// Resolve copy effects without consulting the identity of a face-down Joker.
/// Following at most one pass along the row also excludes copy cycles.
fn effects(gs: &GameState) -> Vec<&Card> {
    let cards = gs.areas.jokers();
    (0..cards.len())
        .filter_map(|start| {
            let mut i = start;
            for _ in 0..cards.len() {
                let c = cards.get(i)?;
                if c.debuff
                    || c.facing == Facing::Back
                    || (i != start && !c.center().blueprint_compat)
                {
                    return None;
                }
                match c.center.key() {
                    "j_brainstorm" => i = 0,
                    "j_blueprint" => i += 1,
                    _ => return Some(c),
                }
            }
            None
        })
        .collect()
}

/// The player saw this lineup before Amber Acorn shuffled it. Remember only
/// the previously active effects, in their old order, as a score estimate.
/// No entry is associated with a position among the face-down Jokers.
#[derive(Clone, Default)]
pub struct Memory {
    count: usize,
    before: Vec<Card>,
}

impl Memory {
    pub fn observe(&mut self, gs: &GameState) {
        use jackdaw_core::state::{BlindSlot, Phase};
        if gs.phase != Phase::BlindSelect {
            return;
        }
        self.count = 0;
        self.before.clear();
        if gs.blind_on_deck == Some(BlindSlot::Boss)
            && gs
                .round_resets
                .blind_choice(BlindSlot::Boss)
                .is_some_and(|b| b.key() == "bl_final_acorn")
            && gs.areas.jokers().iter().all(|j| j.facing == Facing::Front)
        {
            self.count = gs.areas.jokers().len();
            self.before.extend(effects(gs).into_iter().copied());
        }
    }

    fn active<'a>(&'a self, gs: &'a GameState) -> Vec<&'a Card> {
        if self.count != 0
            && self.count == gs.areas.jokers().len()
            && gs
                .blind
                .as_ref()
                .is_some_and(|b| !b.disabled && b.key.is_some_and(|k| k.key() == "bl_final_acorn"))
            && gs.areas.jokers().iter().all(|j| j.facing == Facing::Back)
        {
            return self.before.iter().collect();
        }
        effects(gs)
    }
}

fn chip_counter(c: &Card) -> f32 {
    c.ability
        .extra
        .table()
        .and_then(|t| t.num("chips"))
        .unwrap_or(0.) as f32
}

fn bonus(gs: &GameState, jokers: &[&Card], ht: HandType) -> Bonus {
    use HandType::*;
    let mut total = Bonus {
        chips: 0.,
        add: 0.,
        times: 1.,
    };
    let pair = matches!(
        ht,
        Pair | TwoPair
            | FullHouse
            | FlushHouse
            | ThreeOfAKind
            | FourOfAKind
            | FiveOfAKind
            | FlushFive
    );
    let triple = matches!(
        ht,
        ThreeOfAKind | FullHouse | FlushHouse | FourOfAKind | FiveOfAKind | FlushFive
    );
    let two = matches!(ht, TwoPair | FullHouse | FlushHouse);
    let flush = matches!(ht, Flush | StraightFlush | FlushHouse | FlushFive);
    let straight = matches!(ht, Straight | StraightFlush);
    let hs = &gs.hands[ht.index()];
    for j in jokers {
        let mut b = Bonus {
            chips: 0.,
            add: 0.,
            times: 1.,
        };
        let a = &j.ability;
        match j.edition.map(|e| e.kind) {
            Some(EditionKind::Holo) => b.add += 10.,
            Some(EditionKind::Foil) => b.chips += 50.,
            Some(EditionKind::Polychrome) => b.times *= 1.5,
            _ => {}
        }
        match j.center.key() {
            "j_jolly" if pair => b.add += 8.,
            "j_zany" if triple => b.add += 12.,
            "j_mad" if two => b.add += 10.,
            "j_droll" if flush => b.add += 10.,
            "j_crazy" if straight => b.add += 12.,
            "j_sly" if pair => b.chips += 50.,
            "j_wily" if triple => b.chips += 100.,
            "j_clever" if two => b.chips += 80.,
            "j_devious" if straight => b.chips += 100.,
            "j_crafty" if flush => b.chips += 80.,
            "j_duo" if pair => b.times *= 2.,
            "j_trio" if triple => b.times *= 3.,
            "j_order" if straight => b.times *= 3.,
            "j_tribe" if flush => b.times *= 2.,
            "j_family" if matches!(ht, FourOfAKind | FiveOfAKind | FlushFive) => b.times *= 4.,
            "j_joker" => b.add += 4.,
            "j_abstract" => b.add += 3. * gs.areas.jokers().len() as f32,
            "j_supernova" => b.add += hs.played as f32 + 1.,
            "j_card_sharp" if hs.played_this_round > 0. => b.times *= 3.,
            "j_gros_michel" => b.add += 15.,
            "j_cavendish" => b.times *= 3.,
            "j_stuntman" => b.chips += 250.,
            "j_bull" => b.chips += gs.dollars.max(0.) as f32 * 2.,
            "j_bootstraps" => b.add += 2. * (gs.dollars / 5.).floor().max(0.) as f32,
            "j_banner" => b.chips += 30. * gs.current_round.discards_left as f32,
            "j_blue_joker" => b.chips += gs.areas.deck().len() as f32 * 2.,
            "j_mystic_summit" if gs.current_round.discards_left == 0. => b.add += 15.,
            "j_acrobat" if gs.current_round.hands_left == 1. => b.times *= 3.,
            "j_misprint" => b.add += 11.,
            "j_green_joker" => b.add += a.mult as f32 + 1.,
            "j_trousers" => b.add += a.mult as f32 + if two { 2. } else { 0. },
            "j_square" | "j_ice_cream" | "j_castle" | "j_wee" => b.chips += chip_counter(j),
            "j_runner" => b.chips += chip_counter(j) + if straight { 15. } else { 0. },
            "j_stone" => b.chips += 25. * a.tally.unwrap_or(0.) as f32,
            "j_steel_joker" => b.times *= 1. + 0.2 * a.tally.unwrap_or(0.) as f32,
            "j_drivers_license" if a.tally.unwrap_or(0.) >= 16. => b.times *= 3.,
            "j_baseball" => {
                b.times *= 1.5f32.powi(
                    gs.areas
                        .jokers()
                        .iter()
                        .filter(|c| c.facing == Facing::Front && c.center().rarity == Some(2))
                        .count() as i32,
                )
            }
            "j_loyalty_card" if a.loyalty_remaining.unwrap_or(1.) == 0. => b.times *= 4.,
            "j_fortune_teller" => {
                b.add += gs
                    .consumeable_usage
                    .totals
                    .get("tarot")
                    .copied()
                    .unwrap_or(0.) as f32
            }
            "j_swashbuckler" | "j_popcorn" | "j_flash" | "j_red_card" | "j_ceremonial" => {
                b.add += a.mult as f32
            }
            "j_stencil" | "j_hologram" | "j_throwback" | "j_constellation" | "j_ramen"
            | "j_madness" | "j_vampire" | "j_lucky_cat" | "j_campfire" | "j_obelisk" => {
                b.times *= (a.x_mult as f32).max(1.)
            }
            _ => (),
        }
        // Model the order of +Mult and xMult effects with an affine map.
        total.chips += b.chips;
        total.add = (total.add + b.add) * b.times;
        total.times *= b.times;
    }
    total
}

#[derive(Clone, Copy)]
struct Play {
    slot: usize,
    value: f32,
    points: f32,
    chips: f32,
    mult: f32,
    scoring: f32,
    unknown: f32,
    kept: f32,
    tactical: [f32; 13],
}

/// Four draw plans: keep duplicates, chase one suit, chase a straight, cycle
/// low cards. Compare only the discard subsets the sampled table actually offers.
fn discards(
    faces: &[Face],
    table: &[FactoredAction],
    best: f32,
    need: f32,
    hands: f32,
    blackboard: bool,
    out: &mut Vec<Choice>,
) {
    let mut counts = [0u8; 15];
    let mut suits = [0u8; 4];
    let mut ranks = 0u32;
    for f in faces {
        if let Some(r) = f.eval.id {
            counts[r as usize] += 1;
            ranks |= 1 << r;
        }
        for (s, n) in suits.iter_mut().enumerate() {
            *n += u8::from(f.eval.flush_suits & (1 << s) != 0);
        }
    }
    if ranks & (1 << 14) != 0 {
        ranks |= 1 << 1;
    }
    let suit = suits.iter().enumerate().max_by_key(|(_, v)| **v).unwrap().0;
    let window = (1..=10)
        .map(|i| 0b11111u32 << i)
        .max_by_key(|&w| (ranks & w).count_ones())
        .unwrap();
    let mut seen = 0u32;
    let scores: Vec<_> = faces
        .iter()
        .map(|f| {
            let r = f.eval.id.unwrap_or(0) as usize;
            let bit = if r == 14 { 1 << 14 | 1 << 1 } else { 1 << r };
            let straight = window & bit != 0 && seen & bit == 0;
            seen |= bit;
            let base = 1.4 - r as f32 / 18. + f.discard
                - f.keep
                - 0.8 * (f.held - 1.)
                - f.add * 0.05
                - 0.06 * f.held_add
                - 0.4 * (f.times - 1.);
            [
                base - if counts[r] >= 2 {
                    3. + counts[r] as f32 * 0.5
                } else {
                    0.
                },
                base - 4. * f32::from(f.eval.flush_suits & (1 << suit) != 0),
                base - 4. * f32::from(straight),
                if blackboard {
                    base + if f.eval.flush_suits & 5 == 0 {
                        2.5
                    } else {
                        -2.
                    }
                } else {
                    base
                },
            ]
        })
        .collect();
    let mut top = [(f32::NEG_INFINITY, 0usize); 4];
    for (slot, a) in table
        .iter()
        .enumerate()
        .filter(|(_, a)| a.action_type == T::Discard)
    {
        let mut values = [0f32; 4];
        for &i in a.card_target.unwrap().as_slice() {
            let s = scores[i as usize];
            for j in 0..4 {
                values[j] += s[j];
            }
        }
        for k in 0..4 {
            if values[k] > top[k].0 {
                top[k] = (values[k], slot);
            }
        }
    }
    let pairs = counts.iter().skip(2).filter(|&&n| n >= 2).count();
    let group = counts.iter().skip(2).copied().max().unwrap_or(0);
    let potential = [
        if group >= 3 || pairs >= 2 {
            1.6
        } else if pairs == 1 {
            0.55
        } else {
            -0.45
        },
        (suits[suit] as f32 - 3.) * 1.35 + 0.45,
        ((window & ranks).count_ones() as f32 - 3.) * 1.25,
        -0.55,
    ];
    for (k, &(value, slot)) in top.iter().enumerate() {
        if !value.is_finite() || out.iter().any(|c| c.slot == slot) {
            continue;
        }
        let mut c = Choice::new(slot, table[slot]);
        c.x[3] = (13 + k) as f32;
        let ratio = best / need;
        c.x[4] = potential[k]
            - if ratio >= 1. {
                5.
            } else if ratio * hands >= 1. {
                1.6
            } else {
                0.
            };
        c.x[15] = ratio.min(3.);
        c.x[16] = suits[suit] as f32 / 5.;
        c.x[17] = (window & ranks).count_ones() as f32 / 5.;
        c.x[18] = group as f32 / 4.;
        c.x[19] = pairs as f32 / 3.;
        c.x[20] = value / 6.;
        c.x[21] = (ratio * hands).min(3.);
        c.x[48] = f32::from(blackboard);
        c.x[49] = f32::from(k == 3 && blackboard);
        c.x[50] = (best / need).min(1.);
        c.x[53] = f32::from(hands == 1.);
        c.x[60] = (hands * best / need).min(3.);

        out.push(c);
    }
}

pub fn add(gs: &GameState, table: &[FactoredAction], out: &mut Vec<Choice>, memory: &Memory) {
    let jokers = memory.active(gs);
    let has = |key: &str| jokers.iter().any(|c| c.center.key() == key);
    let flags = EvalFlags {
        four_fingers: has("j_four_fingers"),
        shortcut: has("j_shortcut"),
    };
    let smeared = has("j_smeared");
    let faces: Vec<_> = gs
        .areas
        .hand()
        .iter()
        .map(|c| Face::new(c, gs, smeared, &jokers))
        .collect();
    let mut top: [Option<Play>; 12] = [None; 12];
    let mut bonuses = [None; 12];
    let count = |key: &str| jokers.iter().filter(|c| c.center.key() == key).count() as i32;
    let half = count("j_half");
    let fist = count("j_raised_fist");
    let square = count("j_square");
    let chad = count("j_hanging_chad");
    let photo = count("j_photograph");
    let bus: f32 = jokers
        .iter()
        .filter(|c| c.center.key() == "j_ride_the_bus")
        .map(|c| c.ability.mult as f32 + 1.)
        .sum();
    let seeing = count("j_seeing_double");
    let flower = count("j_flower_pot");
    let held_mult = faces.iter().map(|f| f.held_add).sum::<f32>();
    let splash = has("j_splash");
    let blackboard = count("j_blackboard");
    let sharp = has("j_card_sharp");
    let pair = gs.hands[HandType::Pair.index()];
    let favour_pairs = sharp || has("j_supernova") || has("j_duo") || pair.level >= 3.;
    let mut freq = [0_u8; 15];
    for f in &faces {
        if let Some(r) = f.eval.id {
            freq[r as usize] += 1;
        }
    }
    let pairs = freq.iter().filter(|&&v| v >= 2).count();
    let blind = gs.blind.as_ref().filter(|b| !b.disabled);
    let boss = blind.and_then(|b| b.key).map_or("", |k| k.key());
    let hands = gs.current_round.hands_left.max(1.) as f32;
    let need = (gs.blind.as_ref().map_or(1., |b| b.chips) - gs.chips).max(1.) as f32;
    let total_held = faces.iter().map(|f| f.held).product::<f32>();
    let red = faces.iter().filter(|f| f.eval.flush_suits & 5 == 0).count();
    let mut best = 0f32;
    for (slot, a) in table
        .iter()
        .enumerate()
        .take_while(|(_, a)| a.action_type == T::PlayHand)
    {
        let cards = a.card_target.unwrap();
        let ids = cards.as_slice();
        let mut input = [UNKNOWN; 5];
        for (j, &i) in ids.iter().enumerate() {
            input[j] = faces[i as usize].eval;
        }
        let info = crate::rank::rank(&input[..ids.len()], flags);
        let ht = info.hand;
        let h = ht.index();
        let invalid = match boss {
            "bl_psychic" => ids.len() != 5,
            "bl_eye" => blind.is_some_and(|b| b.eye_hands.contains(&ht)),
            "bl_mouth" => blind
                .and_then(|b| b.mouth_hand)
                .is_some_and(|locked| ht != locked),
            _ => false,
        };
        let b = *bonuses[h].get_or_insert_with(|| bonus(gs, &jokers, ht));
        let level = gs.hands[h];
        let m = if boss == "bl_flint" { 0.5 } else { 1. };
        let mut chips = (level.chips as f32 * m).round() + b.chips;
        let mut mult = (level.mult as f32 * m).round().max(1.);
        let mut held = total_held;
        let mut extra = held_mult;
        let mut first = true;
        let mut scored_face = false;
        let mut suits = 0u8;
        let mut scoring = 0;
        let mut cycle = 0.;
        let mut unknown = 0.;
        let mut keep = 0.;
        let mut red_left = red;
        let mut left = freq;
        let mut intact = pairs;
        for (p, &i) in ids.iter().enumerate() {
            let f = faces[i as usize];
            held /= f.held;
            extra -= f.held_add;
            red_left -= usize::from(f.eval.flush_suits & 5 == 0);
            unknown += f32::from(f.hidden);
            keep += f.keep;
            if let Some(rank) = f.eval.id {
                let v = &mut left[rank as usize];
                if *v == 2 {
                    intact -= 1;
                }
                *v -= 1;
            }
            if info.scoring & (1 << p) != 0 || splash || f.eval.id.is_none() {
                if f.active {
                    let n = f.repeats + if first { 2 * chad } else { 0 };
                    chips += f.chips * n as f32;
                    mult += f.add * n as f32;
                    if f.times != 1. {
                        mult *= f.times.powi(n);
                    }
                    if f.face && !scored_face && photo > 0 {
                        mult *= 2f32.powi(n * photo);
                    }
                    suits |= f.eval.flush_suits;
                    scoring += 1;
                }
                first = false;
                scored_face |= f.face;
            } else {
                cycle += 1. - f.chips / 14.;
            }
        }
        if fist > 0 {
            let low = faces
                .iter()
                .enumerate()
                .filter(|(i, f)| f.eval.id.is_some() && !ids.contains(&(*i as u8)))
                .map(|(_, f)| f)
                .min_by_key(|f| f.eval.id);
            if let Some(f) = low.filter(|f| f.active) {
                let rank = f.eval.id.unwrap();
                extra += 2. * fist as f32 * if rank == 14 { 11. } else { rank.min(10) as f32 };
            }
        }
        if square > 0 && ids.len() == 4 {
            chips += 4. * square as f32;
        }
        mult = (mult + extra) * held;
        if ids.len() <= 3 {
            mult += 20. * half as f32;
        }
        if !scored_face {
            mult += bus;
        }
        mult = mult * b.times + b.add;
        if blackboard > 0 && red_left == 0 {
            mult *= 3f32.powi(blackboard);
        }
        if seeing > 0 && scoring >= 2 && suits & 4 != 0 && suits & 11 != 0 {
            mult *= 2f32.powi(seeing);
        }
        if flower > 0 && scoring >= 4 && suits == 15 {
            mult *= 3f32.powi(flower);
        }
        let points = if invalid {
            0.
        } else {
            (chips * mult).clamp(0., 1e12)
        };
        let growth = if square > 0 && ids.len() == 4 {
            0.16
        } else {
            0.
        };
        let reset_cost = if bus > 0. && scored_face { 0.45 } else { 0. };
        // If more hands will be needed, do not split the next
        // pair for a few extra chips or leave a lone red card for Blackboard.
        let clear = points >= need;
        let can_build = hands > 1. && !clear;
        let preserve = if can_build && favour_pairs {
            0.085 * intact as f32
        } else {
            0.
        };
        let black = if can_build && blackboard > 0 {
            0.065 * red_left as f32
        } else {
            0.
        };
        let hold = if hands > 1. || clear { keep } else { 0. };
        let value = libm::log1pf(points) + 0.015 * cycle - 0.14 * hold + growth - reset_cost
            + preserve
            - black
            + 0.8 * f32::from(clear);
        if top[h].is_none_or(|p| value > p.value) {
            top[h] = Some(Play {
                slot,
                value,
                points,
                chips,
                mult,
                scoring: info.scoring.count_ones() as f32,
                unknown,
                kept: keep,
                tactical: [
                    blackboard as f32,
                    f32::from(blackboard > 0 && red_left == 0),
                    (points / need).min(1.),
                    f32::from(invalid),
                    intact as f32 / 3.,
                    f32::from(hands == 1.),
                    f32::from(sharp),
                    f32::from(sharp && level.played_this_round > 0.),
                    f32::from(favour_pairs),
                    f32::from(ht == HandType::Pair),
                    (points / need).max(0.001).ln().clamp(-5., 3.),
                    (red_left as f32) / 5.,
                    growth - reset_cost,
                ],
            });
        }
    }
    for p in top.iter().flatten() {
        best = best.max(p.points);
    }
    for (h, opt) in top.iter().enumerate() {
        let Some(p) = opt else {
            continue;
        };
        let mut c = Choice::new(p.slot, table[p.slot]);
        let ratio = p.points / need;
        let rel = (p.points + 1.) / (best + 1.);
        c.x[3] = (h + 1) as f32;
        c.x[4] = 1.35
            + 2.3 * rel.ln().max(-3.)
            + if ratio >= 1. {
                3.
            } else if hands * ratio >= 1. {
                0.7
            } else {
                0.
            };
        c.x[15] = ratio.min(3.);
        c.x[16] = rel;
        c.x[17] = libm::log1pf(p.chips) / 6.;
        c.x[18] = libm::log1pf(p.mult) / 5.;
        c.x[19] = libm::log1pf(p.points) / 10.;
        c.x[20] = p.scoring / 5.;
        c.x[21] = (hands * ratio).min(3.);
        c.x[22] = f32::from(p.points >= need);
        c.x[23] = f32::from(p.points == best);
        c.x[24] = p.unknown / 5.;
        c.x[25] = p.kept / 3.;
        c.x[26] = f32::from(gs.hands[h].played_this_round > 0.);
        c.x[27] = gs.hands[h].level as f32 / 10.;
        c.x[48..61].copy_from_slice(&p.tactical);
        out.push(c);
    }
    if table.last().is_some_and(|a| a.action_type == T::Discard) {
        let start = out.len();
        discards(&faces, table, best, need, hands, blackboard > 0, out);
        // With one hand left, even an unlikely draw is useful when no
        // candidate reaches the target. Mr. Bones can save a run at 25%.
        if hands == 1. && best < need {
            let saved = has("j_mr_bones")
                && gs
                    .blind
                    .as_ref()
                    .is_some_and(|b| gs.chips + best as f64 >= 0.25 * b.chips);
            if !saved {
                for option in &mut out[start..] {
                    option.x[62] = 8.;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jackdaw_core::action::Action;
    use jackdaw_core::debug::{AddKey, AddSpec};
    use jackdaw_core::game::Game;
    use jackdaw_env::action::Selection;

    fn fixture(keys: &[&str]) -> Game {
        let mut game = Game::new_run(&crate::spec("FEATURES")).unwrap();
        for key in keys {
            let add = AddSpec::new(AddKey::parse(key).unwrap());
            game.debug_add(&add).unwrap();
        }
        game
    }

    #[test]
    fn copy_effects_stop_on_hidden_or_cyclic_jokers() {
        let mut game = fixture(&["j_blueprint", "j_stuntman"]);
        let jokers = effects(&game.gs);
        assert_eq!(jokers.len(), 2);
        assert_eq!(bonus(&game.gs, &jokers, HandType::Pair).chips, 500.);
        game.gs.areas.jokers_mut().get_mut(1).unwrap().facing = Facing::Back;
        assert!(effects(&game.gs).is_empty());
        let cycle = fixture(&["j_blueprint", "j_brainstorm"]);
        assert!(effects(&cycle.gs).is_empty());
    }

    #[test]
    fn added_multiplier_depends_on_order() {
        let score = |keys: &[&str]| {
            let game = fixture(keys);
            let b = bonus(&game.gs, &effects(&game.gs), HandType::Pair);
            2. * b.times + b.add
        };
        assert_eq!(score(&["j_joker", "j_cavendish"]), 18.);
        assert_eq!(score(&["j_cavendish", "j_joker"]), 10.);
    }

    #[test]
    fn a_face_down_card_cannot_affect_play_or_discard_estimates() {
        let mut game = fixture(&["j_hanging_chad", "j_photograph", "j_odd_todd"]);
        game.step(&Action::SelectBlind).unwrap();
        let mut table = Vec::new();
        for kind in [T::PlayHand, T::Discard] {
            for group in [&[0usize][..], &[1], &[0, 1], &[0, 1, 2, 3, 4]] {
                let mut action = FactoredAction::new(kind);
                action.card_target = Selection::new(group);
                table.push(action);
            }
        }
        let features = |gs: &GameState| {
            let mut options = Vec::new();
            add(gs, &table, &mut options, &Memory::default());
            options.iter().map(|c| (c.slot, c.x)).collect::<Vec<_>>()
        };
        game.gs.areas.hand_mut().get_mut(0).unwrap().facing = Facing::Back;
        let before = features(&game.gs);
        assert!(before.len() >= 2);
        let other = game.gs.areas.hand()[1].base;
        let mut hand = game.gs.areas.hand_mut();
        let c = hand.get_mut(0).unwrap();
        c.base = other;
        c.seal = Some(Seal::Blue);
        c.ability.bonus = 9999.;
        c.ability.mult = 888.;
        c.debuff = !c.debuff;
        assert_eq!(before, features(&game.gs));
    }

    fn hand(keys: &[&str], fronts: &[&str]) -> Game {
        use jackdaw_core::area::AreaId;
        use jackdaw_core::card::set_base;
        let mut game = fixture(keys);
        game.step(&Action::SelectBlind).unwrap();
        while game.gs.areas.hand().len() > fronts.len() {
            game.gs.areas.remove(AreaId::Hand, 0);
        }
        for (i, &front) in fronts.iter().enumerate() {
            let card = jackdaw_data::card_by_key(front).unwrap();
            game.gs.areas.hand_mut()[i].base = Some(set_base(None, card, true));
        }
        game
    }

    fn candidate(typ: T, selection: &[usize]) -> FactoredAction {
        let mut a = FactoredAction::new(typ);
        a.card_target = Selection::new(selection);
        a
    }

    #[test]
    fn amber_acorn_uses_only_the_previous_visible_lineup() {
        use jackdaw_core::state::BlindSlot;
        use jackdaw_data::blinds::BL_FINAL_ACORN;
        let mut game = fixture(&["j_stuntman", "j_jolly"]);
        let mut memory = Memory::default();
        let boss = BlindSlot::Boss;
        game.gs.blind_on_deck = Some(boss);
        game.gs.round_resets.blind_choices[boss.index()] = Some(BL_FINAL_ACORN);
        memory.observe(&game.gs);
        game.step(&Action::SelectBlind).unwrap();
        assert!(effects(&game.gs).is_empty());
        assert_eq!(memory.active(&game.gs).len(), 2);
        let table = [candidate(T::PlayHand, &[0, 1]), candidate(T::Discard, &[1])];
        let options = |gs: &GameState, remembered: &Memory| {
            let mut choices = Vec::new();
            add(gs, &table, &mut choices, remembered);
            choices.iter().map(|c| (c.slot, c.x)).collect::<Vec<_>>()
        };
        let before = options(&game.gs, &memory);
        assert_ne!(before, options(&game.gs, &Memory::default()));
        let mut hidden = game.gs.areas.jokers_mut();
        hidden[0].ability.x_mult = 98.;
        hidden[0].center = jackdaw_data::centers::J_GREEN_JOKER;
        hidden[1].center = jackdaw_data::centers::J_BLACKBOARD;
        assert_eq!(before, options(&game.gs, &memory));
        game.gs.areas.remove(jackdaw_core::area::AreaId::Jokers, 0);
        assert!(memory.active(&game.gs).is_empty());
    }

    #[test]
    fn final_draw_respects_known_saves_and_scoring_chances() {
        let adjustments = |keys: &[&str], hands: f64, target: f64| {
            let mut game = hand(keys, &["H_A", "D_A", "C_2", "H_8", "S_K"]);
            // debug_add can roll Foil. Use a plain two-ace Pair worth 64 chips.
            game.gs.areas.jokers_mut().for_each(|c| c.edition = None);
            game.gs.current_round.hands_left = hands;
            game.gs.blind.as_mut().unwrap().chips = target;
            game.gs.chips = 0.;
            let mut choices = Vec::new();
            let table = [
                candidate(T::PlayHand, &[0, 1]),
                candidate(T::Discard, &[2, 3]),
            ];
            add(&game.gs, &table, &mut choices, &Memory::default());
            assert_eq!(choices.len(), 2);
            (choices[0].x[62], choices[1].x[62])
        };
        assert_eq!(adjustments(&[], 2., 200.), (0., 0.));
        assert_eq!(adjustments(&[], 1., 200.), (0., 8.));
        assert_eq!(adjustments(&[], 1., 55.), (0., 0.));
        assert_eq!(adjustments(&["j_mr_bones"], 1., 256.), (0., 0.));
        assert_eq!(adjustments(&["j_mr_bones"], 1., 257.), (0., 8.));
    }

    #[test]
    fn keep_another_pair_for_a_repeat_bonus() {
        let game = hand(&["j_card_sharp"], &["H_A", "S_A", "C_2", "H_2", "D_8"]);
        let candidates = [
            candidate(T::PlayHand, &[0, 1, 2]),
            candidate(T::PlayHand, &[0, 1, 4]),
        ];
        let mut choices = Vec::new();
        add(&game.gs, &candidates, &mut choices, &Memory::default());
        assert_eq!(choices.len(), 1);
        assert_eq!(choices[0].slot, 1);
        assert!(choices[0].x[52] > 0.);
    }

    #[test]
    fn blackboard_scores_a_pair_with_only_black_cards_left() {
        let game = hand(&["j_blackboard"], &["H_A", "D_A", "C_2", "H_8", "S_K"]);
        let candidates = [
            candidate(T::PlayHand, &[0, 1, 2]),
            candidate(T::PlayHand, &[0, 1, 3]),
        ];
        let mut choices = Vec::new();
        add(&game.gs, &candidates, &mut choices, &Memory::default());
        assert_eq!(choices[0].slot, 1);
        assert_eq!(choices[0].x[49], 1.);
        assert_eq!(choices[0].x[59], 0.);
    }
}
