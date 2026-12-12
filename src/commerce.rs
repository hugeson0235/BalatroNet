//! Connect the purchase of a scaling Joker with the actions that grow it.
//! Apply the same preference to a visible, affordable replacement when the
//! Joker row is full. These are additive logit priors. PPO still scores each
//! legal action, including selling a previously preferred item.
use crate::WIDTH;
use crate::moves::{Choice, target};
use jackdaw_core::state::GameState;
use jackdaw_data::centers::{J_CONSTELLATION, J_HOLOGRAM};
use jackdaw_env::action::{ActionType as T, FactoredAction};

#[derive(Default)]
struct Growth {
    ante: f64,
    can_invest: bool,
    constellation: bool,
    hologram: bool,
}

impl Growth {
    fn preference(&self, action: T, key: &str, kind: Option<&str>, x: &[f32; WIDTH]) -> f32 {
        let stars = self.ante <= 6. && self.can_invest;
        let holo = self.ante <= 5. && self.can_invest;
        let mut bonus = 0.;
        if matches!(action, T::BuyCard | T::PickPackCard)
            && ((stars && key == "j_constellation") || (holo && key == "j_hologram"))
        {
            bonus += 16.;
        }
        if action == T::SellJoker {
            match key {
                "j_constellation" => {
                    bonus -=
                        11. * f32::from(stars) + 10. * f32::from(x[30] >= 0.46 || self.ante <= 6.);
                }
                "j_hologram" => {
                    bonus -= 10. * (f32::from(holo) + f32::from(x[30] > 0.48));
                }
                _ => (),
            }
            // x[63] identifies the proposed replacement, if any. x[50] is
            // projected log score gain after the sale and purchase.
            if x[53] > 0. && x[52] < 1. {
                let gain = x[50];
                let replace = (stars && x[63] == (J_CONSTELLATION.0 + 1) as f32 && gain >= -0.38)
                    || (holo && x[63] == (J_HOLOGRAM.0 + 1) as f32 && gain >= -0.30);
                if replace {
                    bonus += 14. + 5. * gain.clamp(-0.6, 0.8);
                }
            }
        }
        if self.constellation {
            if action == T::OpenBooster && kind == Some("Celestial") {
                bonus += 4.;
            }
            if matches!(action, T::BuyAndUse | T::UseConsumable | T::PickPackCard) {
                bonus += 7. * f32::from(x[23] > 0.);
                bonus += 2. * f32::from(matches!(key, "c_high_priestess" | "c_fool"));
            }
        }
        if self.hologram {
            if action == T::OpenBooster && kind == Some("Standard") {
                bonus += 10.;
            }
            if action == T::PickPackCard && x[28] > 0. {
                bonus += 11. + 5. * f32::from(x[33] > 0.);
            }
        }
        bonus
    }
}

pub fn enrich(gs: &GameState, state: &mut [f32], choices: &mut [Choice], table: &[FactoredAction]) {
    let held = |id: u16| state[614..619].contains(&((id + 1) as f32));
    let growth = Growth {
        ante: gs.round_resets.ante,
        can_invest: gs.dollars >= 10. || state[665] >= 0.4,
        constellation: held(J_CONSTELLATION.0),
        hologram: held(J_HOLOGRAM.0),
    };
    for choice in choices {
        let a = table[choice.slot];
        if let Some(c) = target(gs, a) {
            choice.x[78] =
                growth.preference(a.action_type, c.center.key(), c.center().kind, &choice.x);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replacement_must_be_affordable_and_preserve_scoring_power() {
        let mut x = [0.; WIDTH];
        let g = Growth {
            ante: 5.,
            can_invest: true,
            ..Default::default()
        };
        x[63] = (J_HOLOGRAM.0 + 1) as f32;
        let sell = |x: &[f32; WIDTH]| g.preference(T::SellJoker, "j_joker", None, x);
        assert_eq!(sell(&x), 0.);
        x[53] = 1.;
        x[50] = -0.35;
        assert_eq!(sell(&x), 0.);
        x[50] = -0.2;
        assert_eq!(sell(&x), 13.);
        x[52] = 1.;
        assert_eq!(sell(&x), 0.);
        assert!(g.preference(T::SellJoker, "j_constellation", None, &x) < 0.);
    }

    #[test]
    fn pack_preferences_depend_on_the_matching_visible_joker() {
        let mut g = Growth::default();
        let x = [0.; WIDTH];
        let pack = |g: &Growth, kind| g.preference(T::OpenBooster, "", Some(kind), &x);
        assert_eq!(pack(&g, "Standard"), 0.);
        assert_eq!(pack(&g, "Celestial"), 0.);
        g.constellation = true;
        assert_eq!(pack(&g, "Standard"), 0.);
        assert!(pack(&g, "Celestial") > 0.);
        g.hologram = true;
        assert!(pack(&g, "Standard") > 0.);
    }
}
