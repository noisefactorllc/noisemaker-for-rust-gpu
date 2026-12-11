//! The fixed-step clock used by stateful render graphs.

const STEPS_PER_SECOND: f64 = 60.0;
const STEP_EPSILON: f64 = 1e-6;
const MAX_SAFE_INDEX: i64 = (1 << 53) - 1;
const MAX_STEPS_PER_LOOP: i64 = (MAX_SAFE_INDEX - 2) / 4;

#[derive(Debug, Default, PartialEq)]
pub(crate) struct Advance {
    pub steps: Vec<i64>,
    pub start: bool,
    pub delta_time: f64,
}

#[derive(Debug)]
pub(crate) struct SimulationClock {
    steps_per_loop: i64,
    last_time: Option<f64>,
    last_step: i64,
    loops: i64,
    steps_since_start: u64,
    seek_pending: bool,
    edit_pending: bool,
}

impl SimulationClock {
    pub fn new(duration: f64) -> Self {
        Self {
            steps_per_loop: steps_per_loop(duration),
            last_time: None,
            last_step: 0,
            loops: 0,
            steps_since_start: 0,
            seek_pending: false,
            edit_pending: false,
        }
    }

    pub fn reset(&mut self) {
        self.last_time = None;
        self.last_step = 0;
        self.loops = 0;
        self.steps_since_start = 0;
        self.seek_pending = false;
        self.edit_pending = false;
    }

    pub fn set_loop_duration(&mut self, duration: f64) {
        self.seek_pending = self.last_time.is_some();
        self.steps_per_loop = steps_per_loop(duration);
    }

    pub fn step_size(&self) -> f64 {
        1.0 / self.steps_per_loop as f64
    }

    pub fn steps_since_start(&self) -> u64 {
        self.steps_since_start
    }

    pub fn step_time(&self, step: i64) -> f64 {
        step.rem_euclid(self.steps_per_loop) as f64 / self.steps_per_loop as f64
    }

    pub fn seek(&mut self, time: f64) {
        if self.last_time.is_some()
            && let Some(step) = self.grid_step(time)
        {
            self.anchor(time, step);
        }
    }

    pub fn mark_edit(&mut self) {
        self.edit_pending = true;
    }

    pub fn clear_edit(&mut self) {
        self.edit_pending = false;
    }

    pub fn advance(&mut self, time: f64, stopped: bool) -> Advance {
        let Some(step) = self.grid_step(time) else {
            return Advance::default();
        };
        let edit = std::mem::take(&mut self.edit_pending);
        let Some(previous) = self.last_time else {
            return self.restart(time, step, true);
        };
        if self.seek_pending {
            self.anchor(time, step);
            return Advance::default();
        }

        // A small backward rounding difference stays in the current loop.
        let same_time =
            time <= previous && previous - time <= STEP_EPSILON / self.steps_per_loop as f64;
        let wrapped = !same_time && time < previous;
        let loops = self.loops + i64::from(wrapped);
        let in_loop = if same_time {
            // previous was already accepted for the current loop duration.
            self.grid_step(previous)
                .expect("valid previous simulation time")
        } else {
            step
        };
        let Some(target) = loops
            .checked_mul(self.steps_per_loop)
            .and_then(|index| index.checked_add(in_loop))
        else {
            return self.restart(time, step, false);
        };
        let delta_time = if same_time {
            0.0
        } else {
            (loops - self.loops) as f64 + (time - previous)
        };
        let jump_limit = 30.min((self.steps_per_loop + 1) / 2);
        let due = target.saturating_sub(self.last_step);
        if !(-MAX_SAFE_INDEX..MAX_SAFE_INDEX).contains(&target)
            || !(0..=jump_limit).contains(&due)
            || delta_time < 0.0
        {
            return self.restart(time, step, false);
        }

        if !same_time {
            self.loops = loops;
            self.last_time = Some(time);
        }
        let steps = if due > 0 {
            let steps = ((self.last_step + 1)..=target).collect();
            self.last_step = target;
            steps
        } else if edit && stopped {
            vec![self.last_step + 1]
        } else {
            Vec::new()
        };
        self.steps_since_start += steps.len() as u64;
        Advance {
            steps,
            delta_time,
            ..Advance::default()
        }
    }

    fn grid_step(&self, time: f64) -> Option<i64> {
        let step = (time * self.steps_per_loop as f64 + STEP_EPSILON).floor();
        let bound = (MAX_SAFE_INDEX - 1) as f64;
        (-bound..=bound).contains(&step).then_some(step as i64)
    }

    fn anchor(&mut self, time: f64, step: i64) {
        self.last_time = Some(time);
        self.last_step = step;
        self.loops = 0;
        self.seek_pending = false;
    }

    fn restart(&mut self, time: f64, step: i64, start: bool) -> Advance {
        self.anchor(time, step);
        self.steps_since_start = 1;
        Advance {
            steps: vec![step],
            start,
            delta_time: 0.0,
        }
    }
}

fn steps_per_loop(duration: f64) -> i64 {
    if !duration.is_finite() || duration <= 0.0 {
        return 1;
    }
    let steps = (STEPS_PER_SECOND * duration).round();
    steps.clamp(1.0, MAX_STEPS_PER_LOOP as f64) as i64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paused_frames_and_edits_follow_the_fixed_grid() {
        let mut clock = SimulationClock::new(10.0);
        assert_eq!(clock.advance(0.25, true).steps, [150]);
        assert!(clock.advance(0.25, true).steps.is_empty());
        clock.mark_edit();
        assert_eq!(clock.advance(0.25, true).steps, [151]);
        assert_eq!(clock.advance(151.0 / 600.0, true).steps, [151]);
        clock.mark_edit();
        assert!(clock.advance(151.0 / 600.0, false).steps.is_empty());
        assert!(clock.advance(151.0 / 600.0, true).steps.is_empty());
        assert_eq!(clock.steps_since_start(), 3);
    }

    #[test]
    fn wrap_jump_seek_and_reset_follow_reference_rules() {
        let mut clock = SimulationClock::new(10.0);
        assert!(clock.advance(598.0 / 600.0, false).start);
        assert_eq!(clock.advance(1.0 / 600.0, false).steps, [599, 600, 601]);
        assert_eq!(clock.step_time(601), 1.0 / 600.0);
        assert_eq!(clock.advance(0.7, false).steps, [420]);
        assert_eq!(clock.steps_since_start(), 1);

        clock.set_loop_duration(2.0);
        assert!(clock.advance(0.25, true).steps.is_empty());
        assert_eq!(clock.advance(31.0 / 120.0, true).steps, [31]);
        clock.seek(0.5);
        clock.mark_edit();
        clock.clear_edit();
        assert!(clock.advance(0.5, true).steps.is_empty());
        clock.reset();
        assert!(clock.advance(0.5, true).start);
    }

    #[test]
    fn invalid_and_rounded_times_preserve_the_pending_edit() {
        let mut clock = SimulationClock::new(1.0);
        clock.seek(0.25);
        assert!(clock.advance(0.25, true).start);
        clock.mark_edit();
        assert!(clock.advance(f64::NAN, true).steps.is_empty());
        assert_eq!(clock.advance(0.25 - 1e-8, true).steps, [16]);
        assert_eq!(clock.advance(16.0 / 60.0, true).steps, [16]);
        assert_eq!(steps_per_loop(f64::MAX), MAX_STEPS_PER_LOOP);
    }
}
