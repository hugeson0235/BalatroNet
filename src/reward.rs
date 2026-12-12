//! Track distinct clears for statistics throughout endless play.
//! Only new slots up to and including the first victory receive credit.
use jackdaw_core::state::BlindSlot;
use jackdaw_env::reward::Transition;

#[derive(Default)]
pub struct Clears {
    pub marks: Vec<(i64, BlindSlot)>,
    pub antes: usize,
    pub bosses: usize,
    pub paid: usize,
    pub won: bool,
}

impl Clears {
    pub fn reset(&mut self) {
        self.marks.clear();
        self.antes = 0;
        self.bosses = 0;
        self.paid = 0;
        self.won = false;
    }

    fn first(&mut self, ante: i64, slot: BlindSlot) -> (bool, bool) {
        let boss = slot == BlindSlot::Boss;
        self.bosses += usize::from(boss);
        if self.marks.contains(&(ante, slot)) {
            return (false, false);
        }
        self.marks.push((ante, slot));
        self.antes += usize::from(boss);
        (true, boss)
    }

    fn award(&mut self, first: bool, victory: bool) -> (bool, bool) {
        let paid = first && !self.won;
        let bonus = victory && !self.won;
        self.paid += usize::from(paid);
        self.won |= victory;
        (paid, bonus)
    }

    pub fn record(&mut self, t: &Transition) -> Result<(bool, bool, bool, bool), String> {
        let (first, boss) = self.milestone(t)?;
        let (paid, bonus) = self.award(first, t.run_won());
        Ok((first, boss, paid, bonus))
    }

    fn milestone(&mut self, t: &Transition) -> Result<(bool, bool), String> {
        if !t.blind_beaten() {
            return Ok((false, false));
        }
        let slot = t.prev.blind_on_deck.ok_or("Clear with no blind slot")?;
        let ante = t.blind_ante();
        if !ante.is_finite() || ante.fract() != 0. || ante.abs() > 9_007_199_254_740_991. {
            return Err(format!("Invalid ante number {ante}"));
        }
        Ok(self.first(ante as i64, slot))
    }

    pub fn keys(&self) -> Vec<(i64, &'static str)> {
        self.marks
            .iter()
            .map(|(ante, slot)| (*ante, slot.name()))
            .collect()
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use BlindSlot::{Big, Boss, Small};

    #[test]
    fn award_the_winning_blind_then_never_pay_again() {
        let mut b = Clears::default();
        assert_eq!(b.award(true, false), (true, false));
        assert_eq!(b.award(false, false), (false, false));
        assert_eq!(b.award(true, true), (true, true));
        assert_eq!(b.award(true, false), (false, false));
        assert_eq!(b.award(false, true), (false, false));
        assert_eq!((b.paid, b.won), (2, true));
        b.reset();
        assert_eq!((b.paid, b.won), (0, false));
        assert_eq!(b.award(false, true), (false, true));
    }

    #[test]
    fn vouchers_can_revisit_slots_in_any_order() {
        let mut book = Clears::default();
        assert_eq!(book.first(1, Small), (true, false));
        // Big was skipped on the first visit.
        assert_eq!(book.first(1, Boss), (true, true));
        assert_eq!(book.first(2, Small), (true, false));
        // Hieroglyph makes the next Big and Boss belong to ante 1.
        assert_eq!(book.first(1, Big), (true, false));
        assert_eq!(book.first(1, Boss), (false, false));
        assert_eq!(book.first(2, Small), (false, false));
        assert_eq!(book.first(2, Big), (true, false));
        assert_eq!(book.first(2, Boss), (true, true));
        // Petroglyph can repeat even the full set of three.
        for slot in [Small, Big, Boss] {
            assert_eq!(book.first(2, slot), (false, false));
        }
        assert_eq!((book.marks.len(), book.antes, book.bosses), (6, 2, 4));
        book.reset();
        assert_eq!((book.marks.len(), book.antes, book.bosses), (0, 0, 0));
        assert_eq!(book.first(1, Boss), (true, true));
    }

    #[test]
    fn ante_zero_and_endless_count_once_too() {
        let mut book = Clears::default();
        for ante in [0, -1, 1, 8, 9, 10, 72] {
            assert_eq!(book.first(ante, Boss), (true, true));
            assert_eq!(book.first(ante, Boss), (false, false));
        }
        assert_eq!(book.antes, 7);
    }
}
