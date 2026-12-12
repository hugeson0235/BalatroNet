use jackdaw_core::run::RunSpec;
use jackdaw_data::{CenterId, centers::*};

pub type GameId = (u8, u8);
pub const BACKS: [CenterId; 15] = [
    B_RED,
    B_BLUE,
    B_YELLOW,
    B_GREEN,
    B_BLACK,
    B_MAGIC,
    B_NEBULA,
    B_GHOST,
    B_ABANDONED,
    B_CHECKERED,
    B_ZODIAC,
    B_PAINTED,
    B_ANAGLYPH,
    B_PLASMA,
    B_ERRATIC,
];

pub fn valid(&(deck, stake): &GameId) -> bool {
    (1..=BACKS.len() as u8).contains(&deck) && (1..=8).contains(&stake)
}

pub fn spec((deck, stake): GameId, seed: &str) -> RunSpec {
    RunSpec {
        back: BACKS[usize::from(deck - 1)],
        stake,
        seed: seed.to_owned(),
        challenge: None,
    }
}
