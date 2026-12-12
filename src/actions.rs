//! Enumerate a single conditional distribution from Jackdaw's public mask.
//! Never sample or score the alternatives here. The engine revalidates each
//! chosen triple via GymEnv::step_factored before executing it.
use jackdaw_core::game::Game;
use jackdaw_env::action::{
    ActionType as T, FactoredAction as A, MAX_SELECTION, Selection, Targets,
    consumable_target_info, takes_card,
};
use jackdaw_env::mask::ActionMask;

fn select(
    out: &mut Vec<A>,
    mut a: A,
    legal: &[usize],
    bounds: (usize, usize),
    required: Option<usize>,
) {
    if required.is_some_and(|i| !legal.contains(&i)) {
        return;
    }
    let upper = bounds.1.min(legal.len());
    let mut p = [0; MAX_SELECTION];
    let mut values = [0; MAX_SELECTION];
    for size in bounds.0.min(upper)..=upper.min(MAX_SELECTION) {
        for (j, i) in p[..size].iter_mut().enumerate() {
            *i = j;
        }
        loop {
            for j in 0..size {
                values[j] = legal[p[j]];
            }
            if required.is_none_or(|i| values[..size].contains(&i)) {
                a.card_target = Selection::new(&values[..size]);
                if a.card_target.is_some() {
                    out.push(a);
                }
            }
            let Some(j) = (0..size).rev().find(|&j| p[j] < legal.len() - size + j) else {
                break;
            };
            p[j] += 1;
            for i in j + 1..size {
                p[i] = p[i - 1] + 1;
            }
        }
    }
}

pub fn list(game: &Game, mask: &ActionMask, t: T, out: &mut Vec<A>) {
    out.clear();
    if !mask.allows(t) {
        return;
    }
    let cards = || {
        mask.card_mask
            .iter()
            .enumerate()
            .filter_map(|(j, &ok)| ok.then_some(j))
    };
    match t.targets() {
        Targets::None => out.push(A::new(t)),
        Targets::Cards => {
            let legal = cards().collect::<Vec<_>>();
            select(
                out,
                A::new(t),
                &legal,
                (mask.min_card_select, mask.max_card_select),
                mask.forced_card,
            );
        }
        mode => {
            let areas = &game.gs.areas;
            let source = if t == T::UseConsumable {
                areas.consumables()
            } else {
                areas.pack_cards()
            };
            for (i, &allowed) in mask.entity_mask(t).unwrap_or_default().iter().enumerate() {
                if !allowed {
                    continue;
                }
                let a = A::with_entity(t, i);
                if mode == Targets::Entity {
                    out.push(a);
                    continue;
                }
                let Some(c) = source.get(i) else { continue };
                let (lo, hi, targeted) = consumable_target_info(c);
                if !targeted {
                    out.push(a);
                    continue;
                }
                let legal = cards()
                    .filter(|&j| {
                        areas
                            .hand()
                            .get(j)
                            .is_some_and(|target| takes_card(c, target))
                    })
                    .collect::<Vec<_>>();
                select(out, a, &legal, (lo, hi), mask.forced_card);
            }
        }
    }
}
