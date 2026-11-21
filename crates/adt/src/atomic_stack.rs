//! Lock-free MPSC/MPMC stack supporting concurrent `push` and atomic batch `take_all`.
//!
//! Because items are only removed by atomically detaching the entire list (`swap(null)`),
//! the structure is immune to the ABA problem without epoch reclamation or hazard pointers.

use std::ptr;
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};

struct Node<T> {
    value: T,
    next: *mut Node<T>,
}

/// Lock-free stack for concurrent producers and atomic batch draining.
pub struct AtomicStack<T> {
    head: AtomicPtr<Node<T>>,
    len: AtomicUsize,
}

impl<T> Default for AtomicStack<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> AtomicStack<T> {
    pub const fn new() -> Self {
        Self {
            head: AtomicPtr::new(ptr::null_mut()),
            len: AtomicUsize::new(0),
        }
    }

    /// Pushes `value` onto the stack without blocking.
    pub fn push(&self, value: T) {
        let node = Box::into_raw(Box::new(Node {
            value,
            next: ptr::null_mut(),
        }));
        let mut head = self.head.load(Ordering::Relaxed);
        loop {
            // SAFETY: `node` is exclusively owned until CAS succeeds.
            unsafe { (*node).next = head };
            match self.head.compare_exchange_weak(
                head,
                node,
                Ordering::Release,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    self.len.fetch_add(1, Ordering::Relaxed);
                    return;
                }
                Err(actual) => head = actual,
            }
        }
    }

    /// Atomically detaches and returns all currently pushed items in FIFO (push) order.
    pub fn take_all(&self) -> Vec<T> {
        let mut cur = self.head.swap(ptr::null_mut(), Ordering::AcqRel);
        if cur.is_null() {
            return Vec::new();
        }
        let mut out = Vec::new();
        while !cur.is_null() {
            // SAFETY: we own the detached list exclusively; every node came from `Box::into_raw`.
            let node = unsafe { Box::from_raw(cur) };
            cur = node.next;
            out.push(node.value);
        }
        self.len.fetch_sub(out.len(), Ordering::Relaxed);
        out.reverse();
        out
    }

    /// Approximate number of items currently in the stack.
    #[inline]
    pub fn len(&self) -> usize {
        self.len.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.head.load(Ordering::Acquire).is_null()
    }
}

impl<T> Drop for AtomicStack<T> {
    fn drop(&mut self) {
        let mut cur = *self.head.get_mut();
        while !cur.is_null() {
            // SAFETY: exclusive access in `Drop`; every node came from `Box::into_raw`.
            let node = unsafe { Box::from_raw(cur) };
            cur = node.next;
        }
    }
}

// SAFETY: `T: Send` is sufficient because nodes are transferred exclusively between threads.
unsafe impl<T: Send> Send for AtomicStack<T> {}
unsafe impl<T: Send> Sync for AtomicStack<T> {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;

    #[test]
    fn fifo_order_on_take_all() {
        let stack = AtomicStack::new();
        assert!(stack.is_empty());
        stack.push(1);
        stack.push(2);
        stack.push(3);
        assert_eq!(stack.len(), 3);
        assert_eq!(stack.take_all(), vec![1, 2, 3]);
        assert!(stack.is_empty());
        assert_eq!(stack.len(), 0);
    }

    #[test]
    fn concurrent_push_and_drain() {
        let stack = Arc::new(AtomicStack::new());
        let threads = 8;
        let per_thread = 1000;
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let stack = stack.clone();
                thread::spawn(move || {
                    for i in 0..per_thread {
                        stack.push(t * per_thread + i);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        let mut items = stack.take_all();
        items.sort_unstable();
        let expected: Vec<usize> = (0..threads * per_thread).collect();
        assert_eq!(items, expected);
        assert!(stack.is_empty());
    }
}
