//! Hot path for ranking short poker hands with ordinary rank and suit rules.
//! The environment still evaluates the selected move. Delegate combinations
//! with special rules or unknown ranks to the reference classifier.
use jackdaw_core::hand_eval::{EvalCard, EvalFlags, HandType, get_poker_hand_info};

#[derive(Debug, PartialEq, Eq)]
pub struct Ranking {
    pub hand: HandType,
    pub scoring: u8,
}

fn reference(input: &[EvalCard], flags: EvalFlags) -> Ranking {
    let info = get_poker_hand_info(input, flags);
    let mut scoring = 0;
    for &i in info.scoring.as_slice() {
        scoring |= 1 << i;
    }
    Ranking {
        hand: info.hand.unwrap_or(HandType::HighCard),
        scoring,
    }
}

pub fn rank(input: &[EvalCard], flags: EvalFlags) -> Ranking {
    use HandType::*;
    debug_assert!((1..=5).contains(&input.len()));
    if flags.four_fingers || flags.shortcut {
        return reference(input, flags);
    }
    // Each bit denotes a rank occurring at least once, twice, etc.
    let (mut seen, mut pairs, mut triples, mut quads) = (0u16, 0u16, 0u16, 0u16);
    let mut highest = 0;
    let mut high_bit = 0;
    let mut suited = 15u8;
    for (i, c) in input.iter().enumerate() {
        let Some(r) = c.id else {
            return reference(input, flags);
        };
        debug_assert!((2..=14).contains(&r));
        let bit = 1u16 << r;
        quads |= triples & bit;
        triples |= pairs & bit;
        pairs |= seen & bit;
        seen |= bit;
        suited &= c.flush_suits;
        if r > highest {
            highest = r;
            high_bit = 1 << i;
        }
    }
    if input.len() == 5 {
        let flush = suited != 0;
        let straight = pairs == 0 && (seen >> seen.trailing_zeros() == 0b11111 || seen == 0x403c);
        let all = |hand| Ranking {
            hand,
            scoring: 0b11111,
        };
        if seen.is_power_of_two() {
            return all(if flush { FlushFive } else { FiveOfAKind });
        }
        if triples != 0 && pairs != triples {
            return all(if flush { FlushHouse } else { FullHouse });
        }
        if flush && straight {
            return all(StraightFlush);
        }
        if quads == 0 && flush {
            return all(Flush);
        }
        if straight {
            return all(Straight);
        }
    }
    if pairs == 0 {
        return Ranking {
            hand: HighCard,
            scoring: high_bit,
        };
    }
    let hand = if quads != 0 {
        FourOfAKind
    } else if triples != 0 {
        ThreeOfAKind
    } else if pairs.is_power_of_two() {
        Pair
    } else {
        TwoPair
    };
    let mut scoring = 0u8;
    for (i, c) in input.iter().enumerate() {
        if (1 << c.id.unwrap()) & pairs != 0 {
            scoring |= 1 << i;
        }
    }
    Ranking { hand, scoring }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_reference_on_all_rank_sequences_and_flushes() {
        let flags = EvalFlags {
            four_fingers: false,
            shortcut: false,
        };
        let mut cards = [EvalCard {
            id: None,
            flush_suits: 0,
            nominal: 0.,
        }; 5];
        // Includes duplicated ranks, five of a kind, ace-low straights,
        // flush houses and every ordering of the scoring cards.
        for len in 1..=5 {
            for mut number in 0usize..13usize.pow(len as u32) {
                for (i, c) in cards.iter_mut().take(len).enumerate() {
                    let r = 2 + (number % 13) as u8;
                    number /= 13;
                    *c = EvalCard {
                        id: Some(r),
                        flush_suits: 1 << (i % 4),
                        nominal: r as f64,
                    };
                }
                let hand = &cards[..len];
                assert_eq!(rank(hand, flags), reference(hand, flags), "{hand:?}");
                if len == 5 {
                    for (i, c) in cards.iter_mut().enumerate() {
                        c.flush_suits = if i % 2 == 0 { 15 } else { 1 };
                    }
                    assert_eq!(rank(&cards, flags), reference(&cards, flags), "{cards:?}");
                }
            }
        }
    }
}
