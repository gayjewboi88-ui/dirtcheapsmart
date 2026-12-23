//! Restrict newly created inference workers to one hardware thread per
//! physical core. Always start from the CPU set allowed by Linux.
use anyhow::{Result, ensure};
use std::{collections::HashSet, fs, io, mem::size_of};

fn first_per_core(cpus: impl IntoIterator<Item = (usize, String)>) -> Vec<usize> {
    let mut seen = HashSet::new();
    cpus.into_iter()
        .filter_map(|(id, siblings)| seen.insert(siblings).then_some(id))
        .collect()
}

fn set(mask: &libc::cpu_set_t) -> io::Result<()> {
    // SAFETY: pid 0 selects only the calling thread. The pointer and size
    // describe a live cpu_set_t, borrowed for the duration of the call.
    let result = unsafe { libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), mask) };
    if result != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

pub struct Cores {
    original: libc::cpu_set_t,
    single: libc::cpu_set_t,
    pub count: i32,
    pub has_siblings: bool,
}

impl Cores {
    pub fn detect() -> Result<Self> {
        // SAFETY: cpu_set_t is a plain bit set. Linux fills at most its
        // declared size. CPU_ISSET and CPU_SET use only in-range indices.
        let mut original: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        if unsafe { libc::sched_getaffinity(0, size_of::<libc::cpu_set_t>(), &mut original) } != 0 {
            return Err(io::Error::last_os_error().into());
        }
        let mut allowed = Vec::new();
        for id in 0..libc::CPU_SETSIZE as usize {
            if unsafe { libc::CPU_ISSET(id, &original) } {
                let siblings = fs::read_to_string(format!(
                    "/sys/devices/system/cpu/cpu{id}/topology/thread_siblings_list"
                ))?;
                ensure!(!siblings.trim().is_empty(), "Missing CPU topology");
                allowed.push((id, siblings));
            }
        }
        let logical = allowed.len();
        let ids = first_per_core(allowed);
        ensure!(!ids.is_empty(), "No available CPU cores");
        let mut single = unsafe { std::mem::zeroed() };
        for &id in &ids {
            unsafe { libc::CPU_SET(id, &mut single) };
        }
        Ok(Self {
            original,
            single,
            count: ids.len() as i32,
            has_siblings: logical > ids.len(),
        })
    }

    pub fn run<T>(&self, f: impl FnOnce() -> Result<T>) -> Result<T> {
        set(&self.single)?;
        let result = f();
        set(&self.original)?;
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handles_restricted_and_non_adjacent_siblings() {
        let ids = [
            (0, "0,4"),
            (2, "2,6"),
            (4, "0,4"),
            (5, "1,5"),
            (6, "2,6"),
            (7, "3,7"),
        ];
        assert_eq!(
            first_per_core(ids.map(|(id, s)| (id, s.into()))),
            vec![0, 2, 5, 7]
        );
    }
}
