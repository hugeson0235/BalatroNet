//! Observations and unordered set descriptors. The same representation is
//! used for every selection, whether played, discarded or targeted by an item.
//! No outcome lookahead, hand classification, item valuations or move scores.
use crate::games::GameId;
use jackdaw_core::card::{Card, Facing};
use jackdaw_core::state::GameState;
use jackdaw_data::CenterSet;
use jackdaw_env::action::{ActionType as T, FactoredAction};
use jackdaw_env::observation::Encoder;

pub const STATE: usize = 768;
pub const WIDTH: usize = 64;
pub type Features = [u8; WIDTH];

fn visible(c: &Card) -> bool {
    c.facing == Facing::Front
}

pub fn target(gs: &GameState, a: FactoredAction) -> Option<&Card> {
    let i = a.entity_target? as usize;
    let v = &gs.areas;
    match a.action_type {
        T::BuyCard | T::BuyAndUse => v.shop_jokers().get(i),
        T::SellJoker | T::SwapJokersLeft | T::SwapJokersRight => v.jokers().get(i),
        T::SellConsumable | T::UseConsumable => v.consumables().get(i),
        T::RedeemVoucher => v.shop_vouchers().get(i),
        T::OpenBooster => v.shop_booster().get(i),
        T::PickPackCard => v.pack_cards().get(i),
        T::SwapHandLeft | T::SwapHandRight => v.hand().get(i),
        _ => None,
    }
    .filter(|c| visible(c))
}

pub(crate) fn center(c: &Card) -> u16 {
    if visible(c) { c.center.0 + 1 } else { 0 }
}

/// Each multiset is represented by the frequency of each category and
/// the frequency of category sizes, invariant to a relabeling of categories.
#[derive(Clone, Copy, Default)]
pub struct Hand {
    ranks: [usize; 13],
    suits: [usize; 4],
}
fn frequency(counts: &[usize], out: &mut [u8]) {
    for &n in counts {
        if n > 0 {
            let i = (n - 1).min(out.len() - 1);
            out[i] = out[i].saturating_add(32);
        }
    }
}
impl Hand {
    pub fn of(gs: &GameState) -> Self {
        let mut h = Self::default();
        for c in gs.areas.hand() {
            if visible(c)
                && !c.is_stone()
                && let Some(b) = c.base
            {
                h.ranks[b.id() as usize - 2] += 1;
                h.suits[b.suit as usize] += 1;
            }
        }
        h
    }

    pub fn record(&self, gs: &GameState, a: FactoredAction) -> Features {
        let mut f = [0u8; WIDTH];
        if let Some(s) = a.card_target {
            let mut left = *self;
            let mut subset = Self::default();
            let mut ranks = 0u32;
            let mut sum = 0u16;
            for &j in s.as_slice() {
                let i = j as usize;
                if i < 12 {
                    f[47 + i] = 64;
                }
                let c = &gs.areas.hand()[i];
                if !visible(c) {
                    f[42] += 16;
                    continue;
                }
                f[43] += u8::from(c.debuff) * 16;
                f[44] += u8::from(c.edition.is_some()) * 16;
                f[45] += u8::from(c.seal.is_some()) * 16;
                f[46] += u8::from(c.set() == CenterSet::Enhanced) * 16;
                if !c.is_stone()
                    && let Some(b) = c.base
                {
                    let k = b.id() as usize - 2;
                    let j = b.suit as usize;
                    subset.ranks[k] += 1;
                    subset.suits[j] += 1;
                    left.ranks[k] -= 1;
                    left.suits[j] -= 1;
                    ranks |= 1 << k;
                    sum += u16::from(b.id());
                }
            }
            for (x, n) in f[..17]
                .iter_mut()
                .zip(subset.ranks.iter().chain(&subset.suits))
            {
                *x = n.saturating_mul(32).min(255) as u8;
            }
            frequency(&subset.ranks, &mut f[17..22]);
            frequency(&subset.suits, &mut f[22..27]);
            frequency(&left.ranks, &mut f[27..32]);
            frequency(&left.suits, &mut f[32..37]);
            if ranks != 0 {
                f[37] = (ranks.trailing_zeros() as u8 + 2) * 6;
                f[38] = (33 - ranks.leading_zeros() as u8) * 6;
                f[39] = (ranks & (ranks >> 1)).count_ones() as u8 * 16;
                f[40] = (ranks & (ranks >> 2)).count_ones() as u8 * 16;
                f[41] = (sum * 2).min(255) as u8;
            }
            f[59] = (s.len() as u8).saturating_mul(24);
        }
        if let Some(i) = a.entity_target {
            f[60] = (i + 1).saturating_mul(8).min(255) as u8;
            if let Some(c) = target(gs, a) {
                f[62..64].copy_from_slice(&center(c).to_le_bytes());
                f[61] = (c.cost * 6.) as u8;
                if a.card_target.is_none() {
                    match c.set() {
                        CenterSet::Joker => f[0] = 64,
                        CenterSet::Planet => f[1] = 64,
                        CenterSet::Tarot => f[2] = 64,
                        CenterSet::Booster => f[3] = 64,
                        CenterSet::Spectral => f[4] = 64,
                        CenterSet::Voucher => f[5] = 64,
                        _ => f[6] = 64,
                    }
                    f[7] = c.center().rarity.unwrap_or_default() * 16;
                    f[8] = (c.sell_cost * 8.) as u8;
                    f[9] = u8::from(c.edition.is_some()) * 64;
                    f[10] = u8::from(c.debuff) * 64;
                    f[11] = u8::from(c.ability.eternal) * 64;
                    f[12] = u8::from(c.ability.perishable) * 64;
                    f[13] = u8::from(c.ability.rental) * 64;
                    if !c.is_stone()
                        && let Some(b) = c.base
                    {
                        f[14] = b.id() * 6;
                        f[15 + b.suit as usize] = 64;
                    }
                }
            }
        }
        f
    }
}

pub fn state(encoder: &mut Encoder, gs: &GameState, (deck, stake): (u8, u8), out: &mut [f32]) {
    encoder.encode_padded(gs, [12, 6, 3, 10, 5], &mut out[..696]);
    // Exclude the Gym encoder's best-hand hints, draw analysis and scoring flags.
    out[211..235].fill(0.);
    for i in 0..12 {
        out[235 + i * 15 + 13] = 0.;
    }
    for i in 0..5 {
        out[616 + i * 15 + 13] = 0.;
    }
    // Counts (not already scaled by the Gym encoder).
    for x in &mut out[691..696] {
        *x /= 10.;
    }
    out[696..].fill(0.);
    deck_stake((deck, stake), &mut out[696..719]);
    out[719] = blind(gs);
    let v = &gs.areas;
    for (i, c) in v.jokers().iter().take(6).enumerate() {
        out[720 + i] = center(c) as f32;
    }
    for (i, c) in v.consumables().iter().take(3).enumerate() {
        out[726 + i] = center(c) as f32;
    }
    for (i, c) in v
        .shop_jokers()
        .iter()
        .chain(v.shop_vouchers())
        .chain(v.shop_booster())
        .take(10)
        .enumerate()
    {
        out[729 + i] = center(c) as f32;
    }
    for (i, c) in v.pack_cards().iter().take(5).enumerate() {
        out[739 + i] = center(c) as f32;
    }
    hand_counts(gs, &mut out[744..768]);
}

pub(crate) fn deck_stake((deck, stake): GameId, out: &mut [f32]) {
    out[deck as usize - 1] = 1.;
    out[14 + stake as usize] = 1.;
}

pub(crate) fn blind(gs: &GameState) -> f32 {
    gs.blind
        .as_ref()
        .and_then(|b| b.key)
        .map_or(0., |b| (b.0 + 1) as f32)
}

pub(crate) fn hand_counts(gs: &GameState, out: &mut [f32]) {
    let hand = Hand::of(gs);
    for (x, &n) in out[..17]
        .iter_mut()
        .zip(hand.ranks.iter().chain(&hand.suits))
    {
        *x = n as f32 / 4.;
    }
    let mut sizes = [0; 7];
    frequency(&hand.ranks, &mut sizes[..4]);
    frequency(&hand.suits, &mut sizes[4..]);
    for (x, n) in out[17..].iter_mut().zip(sizes) {
        *x = f32::from(n) / 64.;
    }
}
