//! Port of `demo/shaders/lib/emitter.js`: the lightweight event emitter
//! ProgramState extends.
//!
//! Listeners are identified by their `Rc`. Each emission snapshots the
//! current handlers in subscription order and visits the ones still present
//! in the same set. A one-time handler removes itself before it calls the
//! original callback, and unsubscribing that callback also removes its
//! pending one-time handlers.
//!
//! Listeners receive the emitting context (`&mut C`, ProgramState for its
//! events) so that they can call back into it, as the reference's closures do.

use std::cell::RefCell;
use std::rc::{Rc, Weak};

use indexmap::IndexMap;

use super::console;
use crate::JsError;
use crate::value::Value;

/// An event handler: `(context, data) => void`, where returning `Err` is the
/// handler throwing.
pub type Listener<C> = Rc<dyn Fn(&mut C, &Value) -> Result<(), JsError>>;

/// Wrap a closure as a [`Listener`] (keep the returned `Rc` to `off` it later).
pub fn listener<C, F>(f: F) -> Listener<C>
where
    F: Fn(&mut C, &Value) -> Result<(), JsError> + 'static,
{
    Rc::new(f)
}

struct Subscription<C> {
    handler: Listener<C>,
    once_original: Option<Listener<C>>,
}

type ListenerMap<C> = IndexMap<String, Rc<RefCell<Vec<Subscription<C>>>>>;

/// The event emitter (`class Emitter` of the reference).
///
/// `C` is the context listeners receive; ProgramState uses itself. A standalone
/// emitter can use `()`.
pub struct Emitter<C> {
    listeners: Rc<RefCell<ListenerMap<C>>>,
}

impl<C> Default for Emitter<C> {
    fn default() -> Self {
        Emitter {
            listeners: Rc::new(RefCell::new(IndexMap::new())),
        }
    }
}

impl<C> std::fmt::Debug for Emitter<C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let map = self.listeners.borrow();
        f.debug_map()
            .entries(map.iter().map(|(k, s)| (k, s.borrow().len())))
            .finish()
    }
}

fn off_in<C>(map: &RefCell<ListenerMap<C>>, event: &str, callback: &Listener<C>) {
    let mut map = map.borrow_mut();
    if let Some(set) = map.get(event) {
        let mut subscriptions = set.borrow_mut();
        subscriptions.retain(|subscription| {
            !Rc::ptr_eq(&subscription.handler, callback)
                && !subscription
                    .once_original
                    .as_ref()
                    .is_some_and(|original| Rc::ptr_eq(original, callback))
        });
        if subscriptions.is_empty() {
            drop(subscriptions);
            map.shift_remove(event);
        }
    }
}

impl<C> Emitter<C> {
    /// `new Emitter()`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Another handle to the same listener table (used to dispatch while the
    /// owner of this emitter is borrowed as the listeners' context).
    pub(crate) fn share(&self) -> Self {
        Emitter {
            listeners: self.listeners.clone(),
        }
    }

    /// `on(event, callback)`: subscribe (a no-op when this `Rc` is already
    /// subscribed to `event`).
    pub fn on(&self, event: &str, callback: Listener<C>) {
        self.subscribe(event, callback, None);
    }

    fn subscribe(&self, event: &str, handler: Listener<C>, once_original: Option<Listener<C>>) {
        let set = self
            .listeners
            .borrow_mut()
            .entry(event.to_owned())
            .or_default()
            .clone();
        let mut subscriptions = set.borrow_mut();
        if !subscriptions
            .iter()
            .any(|subscription| Rc::ptr_eq(&subscription.handler, &handler))
        {
            subscriptions.push(Subscription {
                handler,
                once_original,
            });
        }
    }

    /// `off(event, callback)`: unsubscribe this `Rc`.
    pub fn off(&self, event: &str, callback: &Listener<C>) {
        off_in(&self.listeners, event, callback);
    }

    /// `removeAllListeners(event)`: drop one event's listeners, or every
    /// event's when `event` is `None`.
    pub fn remove_all_listeners(&self, event: Option<&str>) {
        let mut map = self.listeners.borrow_mut();
        match event {
            Some(e) => {
                map.shift_remove(e);
            }
            None => map.clear(),
        }
    }

    /// The number of listeners subscribed to `event`.
    pub fn listener_count(&self, event: &str) -> usize {
        self.listeners
            .borrow()
            .get(event)
            .map_or(0, |s| s.borrow().len())
    }

    /// `emit(event, data)`: call every listener of `event` with `data`, in
    /// subscription order. A listener's `Err` is reported to the console and
    /// does not stop the others.
    pub fn emit(&self, ctx: &mut C, event: &str, data: &Value) {
        let Some(set) = self.listeners.borrow().get(event).cloned() else {
            return;
        };
        let snapshot: Vec<_> = set
            .borrow()
            .iter()
            .map(|subscription| subscription.handler.clone())
            .collect();
        for handler in snapshot {
            let still_present = self.listeners.borrow().get(event).is_some_and(|current| {
                Rc::ptr_eq(current, &set)
                    && current
                        .borrow()
                        .iter()
                        .any(|subscription| Rc::ptr_eq(&subscription.handler, &handler))
            });
            if !still_present {
                continue;
            }
            if let Err(err) = handler(ctx, data) {
                console::error(&[
                    format!("[Emitter] Error in {event} handler:").into(),
                    err.into(),
                ]);
            }
        }
    }
}

impl<C: 'static> Emitter<C> {
    /// `once(event, callback)`: subscribe a wrapper that unsubscribes itself
    /// before calling `callback`. Returns the wrapper (which `off` accepts).
    pub fn once(&self, event: &str, callback: Listener<C>) -> Listener<C> {
        type Slot<C> = Rc<RefCell<Option<Weak<dyn Fn(&mut C, &Value) -> Result<(), JsError>>>>>;
        let map: Weak<RefCell<ListenerMap<C>>> = Rc::downgrade(&self.listeners);
        let me: Slot<C> = Rc::new(RefCell::new(None));
        let name = event.to_owned();
        let wrapper: Listener<C> = {
            let me = me.clone();
            let callback = callback.clone();
            Rc::new(move |ctx: &mut C, data: &Value| {
                let this = me.borrow().as_ref().and_then(Weak::upgrade);
                if let (Some(this), Some(map)) = (this, map.upgrade()) {
                    off_in(&map, &name, &this);
                }
                callback(ctx, data)
            })
        };
        *me.borrow_mut() = Some(Rc::downgrade(&wrapper));
        self.subscribe(event, wrapper.clone(), Some(callback));
        wrapper
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type Log = Rc<RefCell<Vec<String>>>;

    fn recorder(log: &Log, tag: &'static str) -> Listener<()> {
        let log = log.clone();
        listener(move |_: &mut (), data: &Value| {
            log.borrow_mut()
                .push(format!("{tag}:{}", data.to_json().unwrap_or_default()));
            Ok(())
        })
    }

    #[test]
    fn set_semantics_during_emit() {
        let log: Log = Rc::default();
        let e: Rc<Emitter<()>> = Rc::new(Emitter::new());
        let a = recorder(&log, "a");
        let b = recorder(&log, "b");
        let late = recorder(&log, "late");
        // `first` removes `b` before it runs and adds `late` for future emissions.
        let first: Listener<()> = {
            let (e, b, late, log) = (Rc::downgrade(&e), b.clone(), late.clone(), log.clone());
            listener(move |_, _| {
                log.borrow_mut().push("first".into());
                let e = e.upgrade().unwrap();
                e.off("x", &b);
                e.on("x", late.clone());
                Ok(())
            })
        };
        e.on("x", first.clone());
        e.on("x", a.clone());
        e.on("x", a.clone()); // duplicate: no-op
        e.on("x", b.clone());
        e.emit(&mut (), "x", &Value::from(1.0));
        assert_eq!(*log.borrow(), ["first", "a:1"]);
        assert_eq!(e.listener_count("x"), 3);
    }

    #[test]
    fn once_and_errors() {
        let log: Log = Rc::default();
        let e: Emitter<()> = Emitter::new();
        let cb = recorder(&log, "once");
        e.once("x", cb.clone());
        // Unsubscribing the original callback cancels the wrapper.
        e.off("x", &cb);
        e.on("x", listener(|_: &mut (), _| Err(JsError::error("boom"))));
        e.on("x", recorder(&log, "after"));
        e.emit(&mut (), "x", &Value::Null);
        e.emit(&mut (), "x", &Value::Null);
        assert_eq!(*log.borrow(), ["after:null", "after:null"]);
    }

    #[test]
    fn remove_all_during_emit_skips_old_set() {
        let log: Log = Rc::default();
        let e: Rc<Emitter<()>> = Rc::new(Emitter::new());
        let clear: Listener<()> = {
            let (e, log) = (Rc::downgrade(&e), log.clone());
            listener(move |_, _| {
                let e = e.upgrade().unwrap();
                e.remove_all_listeners(Some("x"));
                e.on("x", recorder(&log, "new"));
                Ok(())
            })
        };
        e.on("x", clear);
        e.on("x", recorder(&log, "old"));
        e.emit(&mut (), "x", &Value::Null);
        assert!(log.borrow().is_empty());
        e.emit(&mut (), "x", &Value::Null);
        assert_eq!(*log.borrow(), ["new:null"]);
    }

    /// A handler that unsubscribes itself mid-emit is already absent from the
    /// table when it runs, so it fires exactly once and its neighbours still
    /// see the emission.
    #[test]
    fn self_off_runs_once_and_keeps_neighbours() {
        let log: Log = Rc::default();
        let e: Rc<Emitter<()>> = Rc::new(Emitter::new());
        let slot: Rc<RefCell<Option<Listener<()>>>> = Rc::default();
        let suicide: Listener<()> = {
            let (e, slot, log) = (Rc::downgrade(&e), slot.clone(), log.clone());
            listener(move |_, _| {
                log.borrow_mut().push("suicide".into());
                let e = e.upgrade().unwrap();
                e.off("x", slot.borrow().as_ref().unwrap());
                Ok(())
            })
        };
        *slot.borrow_mut() = Some(suicide.clone());
        e.on("x", suicide);
        e.on("x", recorder(&log, "kept"));
        e.emit(&mut (), "x", &Value::Null);
        assert_eq!(*log.borrow(), ["suicide", "kept:null"]);
        assert_eq!(e.listener_count("x"), 1);
        e.emit(&mut (), "x", &Value::Null);
        assert_eq!(*log.borrow(), ["suicide", "kept:null", "kept:null"]);
    }

    /// Clearing an event from inside a handler cancels the rest of that
    /// emission — even when the handler immediately re-subscribes the *same*
    /// `Rc`: the snapshot's remaining entries are matched against the new set,
    /// so the stale ones never fire.
    #[test]
    fn clear_then_resubscribe_same_rc_still_skips() {
        let log: Log = Rc::default();
        let e: Rc<Emitter<()>> = Rc::new(Emitter::new());
        let later = recorder(&log, "later");
        let wiper: Listener<()> = {
            let (e, later, log) = (Rc::downgrade(&e), later.clone(), log.clone());
            listener(move |_, _| {
                let e = e.upgrade().unwrap();
                log.borrow_mut().push("wiper".into());
                e.remove_all_listeners(Some("x"));
                e.on("x", later.clone());
                e.on("x", recorder(&log, "reborn"));
                Ok(())
            })
        };
        e.on("x", wiper);
        e.on("x", later.clone());
        e.emit(&mut (), "x", &Value::Null);
        assert_eq!(*log.borrow(), ["wiper"]);
        assert_eq!(e.listener_count("x"), 2);
        e.emit(&mut (), "x", &Value::Null);
        assert_eq!(*log.borrow(), ["wiper", "later:null", "reborn:null"]);
    }

    /// `once` twice with the same callback installs two independent wrappers;
    /// `off` with the original callback cancels every pending wrapper of it.
    #[test]
    fn once_multiple_wrappers_share_one_original() {
        let log: Log = Rc::default();
        let e: Emitter<()> = Emitter::new();
        let cb = recorder(&log, "once");
        e.once("x", cb.clone());
        e.once("x", cb.clone());
        assert_eq!(e.listener_count("x"), 2);
        e.off("x", &cb);
        assert_eq!(e.listener_count("x"), 0);
        e.emit(&mut (), "x", &Value::Null);
        assert!(log.borrow().is_empty());

        // Unguarded: both wrappers fire once each, then the set is empty.
        e.once("y", cb.clone());
        e.once("y", cb.clone());
        e.emit(&mut (), "y", &Value::Null);
        e.emit(&mut (), "y", &Value::Null);
        assert_eq!(*log.borrow(), ["once:null", "once:null"]);
        assert_eq!(e.listener_count("y"), 0);
    }

    /// A `once` wrapper detaches itself *before* the callback body runs, and
    /// the wrapper handle `once` returns is itself a valid `off` argument.
    #[test]
    fn once_detaches_before_callback_and_off_by_wrapper() {
        let e: Rc<Emitter<()>> = Rc::new(Emitter::new());
        let seen = Rc::new(RefCell::new(Vec::new()));
        let probe: Listener<()> = {
            let (e, seen) = (Rc::downgrade(&e), seen.clone());
            listener(move |_, _| {
                seen.borrow_mut()
                    .push(e.upgrade().unwrap().listener_count("x"));
                Ok(())
            })
        };
        e.once("x", probe);
        e.emit(&mut (), "x", &Value::Null);
        assert_eq!(*seen.borrow(), [0]);

        let log: Log = Rc::default();
        let wrapper = e.once("y", recorder(&log, "never"));
        assert_eq!(e.listener_count("y"), 1);
        e.off("y", &wrapper);
        assert_eq!(e.listener_count("y"), 0);
        e.emit(&mut (), "y", &Value::Null);
        assert!(log.borrow().is_empty());
    }

    /// A re-entrant emission is an independent snapshot: the inner emit sees
    /// the live table, and removals it makes apply to the outer loop too.
    #[test]
    fn nested_emit_uses_live_table() {
        let log: Log = Rc::default();
        let e: Rc<Emitter<()>> = Rc::new(Emitter::new());
        let inner_hits = Rc::new(RefCell::new(0usize));
        e.on("inner", {
            let inner_hits = inner_hits.clone();
            listener(move |_, _| {
                *inner_hits.borrow_mut() += 1;
                Ok(())
            })
        });
        let tail = recorder(&log, "tail");
        let trigger: Listener<()> = {
            let (e, tail) = (Rc::downgrade(&e), tail.clone());
            listener(move |_, _| {
                let e = e.upgrade().unwrap();
                e.emit(&mut (), "inner", &Value::Null);
                e.off("outer", &tail);
                Ok(())
            })
        };
        e.on("outer", trigger);
        e.on("outer", tail);
        e.emit(&mut (), "outer", &Value::Null);
        assert_eq!(*inner_hits.borrow(), 1);
        assert!(
            log.borrow().is_empty(),
            "inner emit cancelled the outer tail"
        );
        assert_eq!(e.listener_count("outer"), 1);
    }

    /// Boundary cases: unknown events, an unknown `off`, the empty event name,
    /// and counts that never materialise an empty set.
    #[test]
    fn empty_and_unknown_events_are_inert() {
        let log: Log = Rc::default();
        let e: Emitter<()> = Emitter::new();
        let cb = recorder(&log, "cb");
        e.off("missing", &cb);
        e.remove_all_listeners(Some("missing"));
        e.emit(&mut (), "missing", &Value::Null);
        assert_eq!(e.listener_count("missing"), 0);
        assert!(log.borrow().is_empty());

        e.on("", cb.clone());
        assert_eq!(e.listener_count(""), 1);
        e.emit(&mut (), "", &Value::Null);
        assert_eq!(*log.borrow(), ["cb:null"]);

        e.remove_all_listeners(None);
        assert_eq!(e.listener_count(""), 0);
        assert_eq!(format!("{e:?}"), "{}");
    }

    /// State wiring: listeners receive the emitting `ProgramState` and can call
    /// back into it (the reason `emit` dispatches through `share()`), and
    /// subscriptions made from a handler land in the same table.
    #[test]
    fn program_state_listeners_reenter_the_state() {
        use crate::program_state::ProgramState;
        use crate::registry::Registry;

        type State = ProgramState<Box<dyn crate::program_state::ProgramHost>>;
        let mut state: State = ProgramState::new(Rc::new(Registry::new()));
        let log: Log = Rc::default();
        let outer = {
            let log = log.clone();
            listener(move |s: &mut State, data: &Value| {
                log.borrow_mut()
                    .push(format!("seen:{}", data.to_json().unwrap_or_default()));
                s.on("echo", listener(|_: &mut State, _| Ok(())));
                Ok(())
            })
        };
        state.on("x", outer.clone());
        assert_eq!(state.emitter().listener_count("x"), 1);
        state.emit("x", &Value::from(2.0));
        assert_eq!(*log.borrow(), ["seen:2"]);
        assert_eq!(state.emitter().listener_count("echo"), 1);
        state.off("x", &outer);
        assert_eq!(state.emitter().listener_count("x"), 0);
    }
}
