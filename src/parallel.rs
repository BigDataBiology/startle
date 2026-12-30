//! Deterministic, zero-dependency parallel execution helpers.
//!
//! Uses `std::thread::scope` with an atomic work index (and optional
//! largest-first scheduling for skewed contig/genome sizes) while assembling
//! outputs in exact original index order. On `wasm32` or when `threads <= 1`,
//! falls back directly to serial execution.

#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicUsize, Ordering};

/// HPC scheduler environment variables that report the job's allocated CPUs
/// when the cluster does not bind `sched_getaffinity` or cgroup CPU quotas.
#[cfg(not(target_arch = "wasm32"))]
const SCHEDULER_CPU_VARS: &[&str] = &[
    "SLURM_CPUS_PER_TASK",
    "SLURM_CPUS_ON_NODE",
    "PBS_NP",
    "PBS_NUM_PPN",
    "NCPUS",
    "NSLOTS",
    "LSB_DJOB_NUMPROC",
    "OMP_NUM_THREADS",
];

/// Return the number of worker threads available to this process.
///
/// On Linux, `std::thread::available_parallelism` already respects both
/// `sched_getaffinity` (e.g. `taskset`, Slurm CPU binding) and cgroup v1/v2
/// CPU quotas (Docker/Kubernetes/Slurm cgroups). As an extra safeguard on HPC
/// clusters without cgroup enforcement, this also caps by common scheduler
/// allocation environment variables (`SLURM_CPUS_PER_TASK`, `PBS_NP`, `NCPUS`,
/// `NSLOTS`, `LSB_DJOB_NUMPROC`) when set.
pub fn available_threads() -> usize {
    #[cfg(target_arch = "wasm32")]
    {
        1
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let os_avail = std::thread::available_parallelism().map(std::num::NonZeroUsize::get).unwrap_or(1);
        cap_by_scheduler_env(os_avail, |k| std::env::var(k).ok())
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn cap_by_scheduler_env<F>(os_avail: usize, get_env: F) -> usize
where
    F: Fn(&str) -> Option<String>,
{
    let mut limit = os_avail.max(1);
    for &var in SCHEDULER_CPU_VARS {
        if let Some(val) = get_env(var)
            && let Ok(n) = val.trim().parse::<usize>()
            && n >= 1
        {
            limit = limit.min(n);
        }
    }
    limit
}

/// Parse a CLI thread specification: a positive integer (`1`, `4`, ...),
/// `auto`, or `0` (both resolved via [`available_threads`]).
pub fn parse_threads_arg(s: &str) -> Result<usize, String> {
    if s.eq_ignore_ascii_case("auto") {
        return Ok(0);
    }
    s.parse::<usize>().map_err(|_| format!("expected a thread count or `auto`, not {s:?}"))
}

/// Resolve a CLI thread count (`0` = [`available_threads`], otherwise `n.max(1)`).
pub fn resolve_threads(requested: usize) -> usize {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = requested;
        1
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        if requested == 0 { available_threads() } else { requested }
    }
}

/// Partition a thread budget of `threads` across `weights.len()` batch items
/// without oversubscription. Returns `(outer_workers, inner_threads_per_item)`.
///
/// When there are at least as many items as threads, runs `threads` items in
/// parallel with 1 inner thread each. When there are fewer items than threads,
/// runs all items concurrently and allocates the remaining `threads - n`
/// workers greedily to the item with the largest current load
/// `weights[i] / inner[i]` (minimising parallel makespan).
pub fn distribute_threads(weights: &[usize], threads: usize) -> (usize, Vec<usize>) {
    let n = weights.len();
    let threads = threads.max(1);
    if n == 0 {
        return (1, Vec::new());
    }
    if n >= threads || threads == 1 {
        return (threads.min(n), vec![1; n]);
    }
    if weights.iter().all(|&w| w == 0) {
        let base = threads / n;
        let rem = threads % n;
        let mut inner = vec![base; n];
        for slot in inner.iter_mut().take(rem) {
            *slot += 1;
        }
        return (n, inner);
    }
    let mut inner = vec![1usize; n];
    for _ in 0..(threads - n) {
        // Pick the item maximizing `weights[i] / inner[i]` using exact u128
        // cross-multiplication, breaking ties by larger weight then smaller index.
        let best = (0..n)
            .max_by(|&a, &b| {
                let lhs = (weights[a] as u128) * (inner[b] as u128);
                let rhs = (weights[b] as u128) * (inner[a] as u128);
                lhs.cmp(&rhs)
                    .then_with(|| weights[a].cmp(&weights[b]))
                    .then_with(|| b.cmp(&a))
            })
            .expect("non-empty weights");
        inner[best] += 1;
    }
    (n, inner)
}

/// Evaluate `f(i)` for `i in 0..n` using up to `threads` workers, returning
/// results in exact index order `0..n`.
pub fn map_indexed<T, F>(n: usize, threads: usize, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Sync,
{
    #[cfg(target_arch = "wasm32")]
    {
        let _ = threads;
        (0..n).map(f).collect()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        if n <= 1 || threads <= 1 {
            return (0..n).map(f).collect();
        }
        let workers = threads.min(n);
        let next = AtomicUsize::new(0);
        let batches: Vec<Vec<(usize, T)>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for _ in 0..workers {
                handles.push(scope.spawn(|| {
                    let mut local = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            break;
                        }
                        local.push((i, f(i)));
                    }
                    local
                }));
            }
            handles.into_iter().map(|h| h.join().expect("worker thread panicked")).collect()
        });
        reassemble(n, batches)
    }
}

/// Evaluate `f(i)` for `i in 0..weights.len()` using up to `threads` workers,
/// dispatching largest-weight items first to minimise straggler tail latency
/// while still returning results in exact original index order.
pub fn map_weighted<T, F>(weights: &[usize], threads: usize, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Sync,
{
    map_weighted_with_init(weights, threads, || (), |_, i| f(i))
}

/// As [`map_weighted`], but each worker thread calls `init()` once to create
/// reusable scratch state passed as `&mut S` to `f(&mut state, i)`.
pub fn map_weighted_with_init<S, T, Init, F>(weights: &[usize], threads: usize, init: Init, f: F) -> Vec<T>
where
    T: Send,
    Init: Fn() -> S + Sync,
    F: Fn(&mut S, usize) -> T + Sync,
{
    let n = weights.len();
    #[cfg(target_arch = "wasm32")]
    {
        let _ = threads;
        let mut state = init();
        (0..n).map(|i| f(&mut state, i)).collect()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        if n <= 1 || threads <= 1 {
            let mut state = init();
            return (0..n).map(|i| f(&mut state, i)).collect();
        }
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_unstable_by(|&a, &b| weights[b].cmp(&weights[a]).then_with(|| a.cmp(&b)));
        let order = &order;
        let workers = threads.min(n);
        let next = AtomicUsize::new(0);
        let batches: Vec<Vec<(usize, T)>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for _ in 0..workers {
                handles.push(scope.spawn(|| {
                    let mut state = init();
                    let mut local = Vec::new();
                    loop {
                        let pos = next.fetch_add(1, Ordering::Relaxed);
                        if pos >= n {
                            break;
                        }
                        let idx = order[pos];
                        local.push((idx, f(&mut state, idx)));
                    }
                    local
                }));
            }
            handles.into_iter().map(|h| h.join().expect("worker thread panicked")).collect()
        });
        reassemble(n, batches)
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn reassemble<T>(n: usize, batches: Vec<Vec<(usize, T)>>) -> Vec<T> {
    let mut slots: Vec<Option<T>> = (0..n).map(|_| None).collect();
    for batch in batches {
        for (i, val) in batch {
            slots[i] = Some(val);
        }
    }
    slots.into_iter().map(|o| o.expect("every index computed")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn map_indexed_and_weighted_preserve_order() {
        let weights = [5, 100, 1, 50, 20, 100, 3, 42];
        let expected: Vec<usize> = (0..weights.len()).map(|i| i * 31 + weights[i]).collect();
        for t in [1, 2, 4, 16] {
            assert_eq!(map_indexed(weights.len(), t, |i| i * 31 + weights[i]), expected);
            assert_eq!(map_weighted(&weights, t, |i| i * 31 + weights[i]), expected);
        }
        assert!(map_indexed(0, 4, |i| i).is_empty());
        assert!(map_weighted(&[], 4, |i| i).is_empty());
    }

    #[test]
    fn scheduler_env_caps_available_parallelism() {
        assert_eq!(cap_by_scheduler_env(64, |_| None), 64);
        assert_eq!(
            cap_by_scheduler_env(64, |k| (k == "SLURM_CPUS_PER_TASK").then(|| "8".to_string())),
            8
        );
        // Never exceeds OS/cgroup limit even if env var is larger.
        assert_eq!(
            cap_by_scheduler_env(4, |k| (k == "SLURM_CPUS_PER_TASK").then(|| "16".to_string())),
            4
        );
        // Ignores empty / invalid / zero env values.
        assert_eq!(
            cap_by_scheduler_env(16, |k| (k == "NCPUS").then(|| "0".to_string())),
            16
        );
        assert_eq!(
            cap_by_scheduler_env(16, |k| (k == "PBS_NP").then(|| "bad".to_string())),
            16
        );
        assert_eq!(parse_threads_arg("auto"), Ok(0));
        assert_eq!(parse_threads_arg("AUTO"), Ok(0));
        assert_eq!(parse_threads_arg("0"), Ok(0));
        assert_eq!(parse_threads_arg("4"), Ok(4));
        assert!(parse_threads_arg("abc").is_err());
    }

    #[test]
    fn distribute_threads_never_oversubscribes_and_balances_load() {
        assert_eq!(distribute_threads(&[], 8), (1, vec![]));
        assert_eq!(distribute_threads(&[100], 8), (1, vec![8]));
        // Exact proportional makespan balance: [10, 50, 20] on 16 -> [2, 10, 4] (load 5.0 each).
        assert_eq!(distribute_threads(&[10, 50, 20], 16), (3, vec![2, 10, 4]));
        // [8, 6, 4] on 12 -> [5, 4, 3]; on 16 -> [7, 5, 4].
        assert_eq!(distribute_threads(&[8, 6, 4], 12), (3, vec![5, 4, 3]));
        assert_eq!(distribute_threads(&[8, 6, 4], 16), (3, vec![7, 5, 4]));
        // Skewed [100, 1] on 8 -> [7, 1].
        assert_eq!(distribute_threads(&[100, 1], 8), (2, vec![7, 1]));
        // All-zero weights fall back to even split.
        assert_eq!(distribute_threads(&[0, 0, 0], 8), (3, vec![3, 3, 2]));
        assert_eq!(distribute_threads(&[10, 50, 20, 5, 1], 4), (4, vec![1, 1, 1, 1, 1]));
        assert_eq!(distribute_threads(&[10, 50, 20], 1), (1, vec![1, 1, 1]));
    }
}
