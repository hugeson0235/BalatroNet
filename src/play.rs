//! Candidate generation for a dealt hand. Scores are estimates from face-up
//! cards. No trial steps, hidden draw order or future random results are used.
use crate::moves::Choice;
use jackdaw_core::card::{Card, EditionKind, Facing, Seal};
use jackdaw_core::hand_eval::{EvalCard, EvalFlags, HandType, get_poker_hand_info};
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
}

impl Face {
    fn new(c: &Card, smeared: bool, jokers: &[&Card]) -> Self {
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
                Some(Seal::Red) => repeats += 1,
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
                    "j_smiley" if matches!(rank, 11..=13) => add += 5.,
                    "j_scary_face" if matches!(rank, 11..=13) => chips += 30.,
                    "j_sock_and_buskin" if matches!(rank, 11..=13) => repeats += 1,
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
            chips: chips * repeats as f32,
            add: add * repeats as f32,
            times: times.powi(repeats),
            held: held.powi(repeats),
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

fn bonus(gs: &GameState, jokers: &[&Card], ht: HandType) -> Bonus {
    use HandType::*;
    let mut b = Bonus {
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
            "j_green_joker" | "j_trousers" | "j_fortune_teller" | "j_ride_the_bus"
            | "j_swashbuckler" | "j_popcorn" | "j_flash" | "j_red_card" | "j_ceremonial" => {
                b.add += a.mult as f32
            }
            "j_stencil" | "j_hologram" | "j_throwback" | "j_constellation" | "j_ramen"
            | "j_madness" | "j_vampire" | "j_lucky_cat" | "j_campfire" | "j_obelisk" => {
                b.times *= (a.x_mult as f32).max(1.)
            }
            _ => (),
        }
    }
    b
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
}

/// Four draw plans: keep duplicates, chase one suit, chase a straight, cycle
/// low cards. Compare only the discard subsets the sampled table actually offers.
fn discards(
    faces: &[Face],
    table: &[FactoredAction],
    best: f32,
    need: f32,
    hands: f32,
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
            let base =
                1.4 - r as f32 / 18. + f.discard - f.keep - 0.8 * (f.held - 1.) - f.add * 0.05;
            [
                base - if counts[r] >= 2 {
                    3. + counts[r] as f32 * 0.5
                } else {
                    0.
                },
                base - 4. * f32::from(f.eval.flush_suits & (1 << suit) != 0),
                base - 4. * f32::from(straight),
                base,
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
        out.push(c);
    }
}

pub fn add(gs: &GameState, table: &[FactoredAction], out: &mut Vec<Choice>) {
    let jokers: Vec<_> = gs
        .areas
        .jokers()
        .iter()
        .filter(|c| c.facing == Facing::Front && !c.debuff)
        .collect();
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
        .map(|c| Face::new(c, smeared, &jokers))
        .collect();
    let mut top: [Option<Play>; 12] = [None; 12];
    let mut bonuses = [None; 12];
    let half = has("j_half");
    let splash = has("j_splash");
    let blackboard = has("j_blackboard");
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
        let info = get_poker_hand_info(&input[..ids.len()], flags);
        let ht = info.hand.unwrap_or(HandType::HighCard);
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
        let mut mult = (level.mult as f32 * m).round().max(1.) + b.add;
        let mut times = b.times * total_held;
        let mut cycle = 0.;
        let mut unknown = 0.;
        let mut keep = 0.;
        let mut red_left = red;
        for (p, &i) in ids.iter().enumerate() {
            let f = faces[i as usize];
            times /= f.held;
            red_left -= usize::from(f.eval.flush_suits & 5 == 0);
            unknown += f32::from(f.hidden);
            keep += f.keep;
            if info.scoring.contains(p) || splash || f.eval.id.is_none() {
                chips += f.chips;
                mult += f.add;
                times *= f.times;
            } else {
                cycle += 1. - f.chips / 14.;
            }
        }
        if half && ids.len() <= 3 {
            mult += 20.;
        }
        if blackboard && red_left == 0 {
            times *= 3.;
        }
        let points = if invalid {
            0.
        } else {
            (chips * mult * times).clamp(0., 1e12)
        };
        let value = points.ln_1p() + 0.015 * cycle - 0.14 * keep;
        if top[h].is_none_or(|p| value > p.value) {
            top[h] = Some(Play {
                slot,
                value,
                points,
                chips,
                mult: mult * times,
                scoring: info.scoring.len() as f32,
                unknown,
                kept: keep,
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
        c.x[17] = p.chips.ln_1p() / 6.;
        c.x[18] = p.mult.ln_1p() / 5.;
        c.x[19] = p.points.ln_1p() / 10.;
        c.x[20] = p.scoring / 5.;
        c.x[21] = (hands * ratio).min(3.);
        c.x[22] = f32::from(p.points >= need);
        c.x[23] = f32::from(p.points == best);
        c.x[24] = p.unknown / 5.;
        c.x[25] = p.kept / 3.;
        c.x[26] = f32::from(gs.hands[h].played_this_round > 0.);
        c.x[27] = gs.hands[h].level as f32 / 10.;
        out.push(c);
    }
    if table.last().is_some_and(|a| a.action_type == T::Discard) {
        discards(&faces, table, best, need, hands, out);
    }
}
