//! Jackdaw's unpadded player view. Entity order is also the indexing contract
//! for every candidate stored in the PPO rollout. Index 0 denotes no target.
use crate::features::{blind, center, deck_stake, hand_counts};
use crate::{A, GameId, KINDS, T};
use jackdaw_core::card::Card;
use jackdaw_core::state::GameState;
use jackdaw_env::observation::{D_GLOBAL, ENTITY_WIDTHS, Encoder};

// Action mask, sanitized globals, five counts, deck/stake, hand statistics, blind ID.
pub const PREFIX: usize = KINDS + D_GLOBAL + 5 + 23 + 24 + 1;
pub const WIDTH: usize = 18;
pub const REFS: usize = 8;
type Entity = [f32; WIDTH];
type References = [u32; REFS];

#[derive(Default)]
pub struct Tokens {
    pub entities: Vec<Entity>,
    pub targets: Vec<References>,
}

impl Tokens {
    pub fn encode(
        &mut self,
        encoder: &mut Encoder,
        gs: &GameState,
        game: GameId,
        state: &mut [f32],
    ) {
        let obs = encoder.encode(gs);
        state.fill(0.);
        // Omit the same hand-analysis hints as the MLP.
        state[..211].copy_from_slice(&obs.global()[..211]);
        for (x, count) in state[235..240].iter_mut().zip(obs.rows()) {
            *x = count as f32 / 10.;
        }
        deck_stake(game, &mut state[240..263]);
        hand_counts(gs, &mut state[263..287]);
        state[287] = blind(gs);

        self.entities.clear();
        let v = &gs.areas;
        let mut add = |zone: usize, pos: usize, card: &Card| {
            let width = ENTITY_WIDTHS[zone];
            let mut row = [0.; WIDTH];
            let id = center(card);
            if id != 0 {
                row[..width].copy_from_slice(&obs.entity(zone)[pos * width..(pos + 1) * width]);
                if zone == 0 || zone == 4 {
                    row[13] = 0.; // No suggested scoring cards.
                }
            }
            row[15] = (zone + 1) as f32;
            row[16] = id as f32;
            row[17] = pos as f32;
            self.entities.push(row);
        };
        for (zone, cards) in [v.hand(), v.jokers(), v.consumables()]
            .into_iter()
            .enumerate()
        {
            for (pos, c) in cards.iter().enumerate() {
                add(zone, pos, c);
            }
        }
        for (pos, c) in v
            .shop_jokers()
            .iter()
            .chain(v.shop_vouchers())
            .chain(v.shop_booster())
            .enumerate()
        {
            add(3, pos, c);
        }
        for (pos, c) in v.pack_cards().iter().enumerate() {
            add(4, pos, c);
        }
    }

    pub fn index_targets(&mut self, gs: &GameState, options: &[A]) {
        self.targets.clear();
        let v = &gs.areas;
        let hand = 1;
        let joker = hand + v.hand().len();
        let item = joker + v.jokers().len();
        let shop = item + v.consumables().len();
        let voucher = shop + v.shop_jokers().len();
        let booster = voucher + v.shop_vouchers().len();
        let pack = booster + v.shop_booster().len();
        for a in options {
            // Five selected hand cards, source item, swap neighbour, selection size.
            let mut row = [0; REFS];
            if let Some(cards) = a.card_target {
                let ids = cards.as_slice();
                // Jackdaw's vanilla highlight limit is five, regardless of hand size.
                assert!(ids.len() <= 5);
                row[7] = ids.len() as u32;
                for (slot, &i) in row.iter_mut().zip(ids) {
                    *slot = (hand + i as usize) as u32;
                }
            }
            if let Some(i) = a.entity_target {
                let offset = match a.action_type {
                    T::SwapHandLeft | T::SwapHandRight => hand,
                    T::SellJoker | T::SwapJokersLeft | T::SwapJokersRight => joker,
                    T::SellConsumable | T::UseConsumable => item,
                    T::BuyCard | T::BuyAndUse => shop,
                    T::RedeemVoucher => voucher,
                    T::OpenBooster => booster,
                    T::PickPackCard => pack,
                    _ => unreachable!("action without an entity target"),
                };
                let source = offset as u32 + i;
                row[5] = source;
                row[6] = match a.action_type {
                    T::SwapHandLeft | T::SwapJokersLeft => source - 1,
                    T::SwapHandRight | T::SwapJokersRight => source + 1,
                    _ => 0,
                };
            }
            self.targets.push(row);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{actions, games};
    use jackdaw_core::action::Action;
    use jackdaw_core::card::Facing;
    use jackdaw_core::debug::{AddKey, AddSpec};
    use jackdaw_core::game::Game;
    use jackdaw_env::mask::{ActionMask, Legality};

    #[test]
    fn large_zones_keep_positions_and_legal_cross_zone_targets() {
        let mut game = Game::new_run(&games::spec((1, 1), "LONG")).unwrap();
        game.step(&Action::SelectBlind).unwrap();
        for (key, count) in [("H_A", 5), ("j_joker", 7), ("c_magician", 4)] {
            for _ in 0..count {
                game.debug_add(&AddSpec::new(AddKey::parse(key).unwrap()))
                    .unwrap();
            }
        }
        game.gs.areas.hand_mut()[0].facing = Facing::Back;
        let mut tokens = Tokens::default();
        let mut state = [0.; PREFIX - KINDS];
        tokens.encode(&mut Encoder::new(), &game.gs, (1, 1), &mut state);
        assert_eq!(tokens.entities.len(), 24);
        assert_eq!(&tokens.entities[0][..15], &[0.; 15]);
        assert_eq!(&tokens.entities[0][15..], &[1., 0., 0.]);
        for (idx, zone, pos) in [(12, 1., 12.), (19, 2., 6.), (23, 3., 3.)] {
            let row = tokens.entities[idx];
            assert_eq!((row[15], row[17]), (zone, pos));
            assert!(row[16] > 0.);
        }
        let mut mask = ActionMask::new();
        mask.compute(&game, Legality::Vanilla);
        let mut actions = Vec::new();
        actions::list(&game, &mask, T::PlayHand, &mut actions);
        tokens.index_targets(&game.gs, &actions);
        assert_eq!(tokens.targets.len(), 2379); // Sum of 13 choose k, for k = 1..5.
        assert!(tokens.targets.contains(&[13, 0, 0, 0, 0, 0, 0, 1]));
        actions::list(&game, &mask, T::SwapJokersLeft, &mut actions);
        tokens.index_targets(&game.gs, &actions);
        assert!(tokens.targets.contains(&[0, 0, 0, 0, 0, 20, 19, 0]));
        actions::list(&game, &mask, T::UseConsumable, &mut actions);
        tokens.index_targets(&game.gs, &actions);
        assert!(tokens.targets.contains(&[2, 13, 0, 0, 0, 24, 0, 2]));
    }
}
