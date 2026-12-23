//! Tune one stream on the actual laptop. Device rates cannot be added.
use anyhow::{Result, ensure};
use std::{
    collections::hash_map::DefaultHasher,
    env, fs,
    hash::{Hash, Hasher},
    path::{Path, PathBuf},
};

pub const HYBRID: u32 = 6;
pub const FULL: u32 = 99;
pub const STEPS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub threads: i32,
    pub physical: bool,
    // 0 = CPU, 3..25 = partial offload on this 24-block model, 99 = full.
    pub layers: u32,
}

impl Plan {
    pub fn hybrid(self) -> bool {
        (3..=25).contains(&self.layers)
    }

    pub fn flags(self) -> String {
        let device = match self.layers {
            0 => "cpu".to_owned(),
            FULL => "gpu".to_owned(),
            n if self.hybrid() => format!("hybrid --gpu-layers {n}"),
            n => format!("gpu --gpu-layers {n}"),
        };
        let affinity = if self.physical {
            " --physical-cores"
        } else {
            ""
        };
        format!("--device {device} --threads {}{affinity}", self.threads)
    }
}

fn cpu_threads(available: i32) -> Vec<i32> {
    let mut counts: Vec<_> = [1, 2, 3, 4, 6, 8]
        .into_iter()
        .filter(|&t| t <= available)
        .collect();
    if available <= 8 && !counts.contains(&available) {
        counts.push(available);
    }
    counts
}

pub struct Results {
    pub winner: (Plan, f64),
    pub hybrid: Option<(Plan, f64)>,
}

pub fn search(
    available: i32,
    gpu: bool,
    physical: Option<i32>,
    mut measure: impl FnMut(Plan, usize) -> Result<f64>,
) -> Result<Results> {
    let mut trials = Vec::new();
    eprintln!("Screening thread counts and layer splits (20 steps each)");
    for threads in cpu_threads(available) {
        let plan = Plan {
            threads,
            layers: 0,
            physical: false,
        };
        trials.push((plan, measure(plan, 20)?));
    }
    if let Some(cores) = physical {
        let cores = cores.min(available).min(8);
        for threads in [cores, cores - 1].into_iter().filter(|&t| t > 0) {
            let plan = Plan {
                threads,
                layers: 0,
                physical: true,
            };
            match measure(plan, 20) {
                Ok(rate) => trials.push((plan, rate)),
                Err(e) => eprintln!("Skipping {} ({e:#})", plan.flags()),
            }
        }
    }
    trials.sort_by(|a, b| b.1.total_cmp(&a.1));
    let cpu = trials[0].0;
    if gpu {
        // One output, one unused next-token prediction block, then decoder
        // blocks counted from the end. Test small, medium and large splits.
        for layers in [3, 4, HYBRID, 10, 14, 22, FULL] {
            let plan = Plan { layers, ..cpu };
            match measure(plan, 20) {
                Ok(rate) => trials.push((plan, rate)),
                Err(err) => eprintln!("Skipping {} ({err:#})", plan.flags()),
            }
        }
    }

    // Retest both leaders, the best hybrid and a CPU reference.
    trials.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut finalists: Vec<_> = trials.iter().take(2).map(|t| t.0).collect();
    if !finalists.contains(&cpu) {
        finalists.push(cpu);
    }
    if let Some((split, _)) = trials.iter().find(|(p, _)| p.hybrid())
        && !finalists.contains(split)
    {
        finalists.push(*split);
    }
    eprintln!("Final comparison ({STEPS} steps each)");
    let mut results = Vec::new();
    for plan in finalists {
        match measure(plan, STEPS) {
            Ok(rate) => results.push((plan, rate)),
            Err(err) => eprintln!("Skipping {} ({err:#})", plan.flags()),
        }
    }
    results.sort_by(|a, b| b.1.total_cmp(&a.1));
    ensure!(
        !results.is_empty(),
        "No settings passed the final benchmark"
    );
    Ok(Results {
        winner: results[0],
        hybrid: results.into_iter().find(|(p, _)| p.hybrid()),
    })
}

// Cache only numeric settings. A different model, GPU, context or CPU count
// must be tuned separately. Never load a prompt or model path from the cache.
pub fn cache_path(model: &Path, gpu: Option<&str>, threads: i32, context: u32) -> Option<PathBuf> {
    let base = env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| env::var_os("HOME").map(|p| PathBuf::from(p).join(".cache")))?;
    let mut hash = DefaultHasher::new();
    let meta = model.metadata().ok()?;
    (
        env!("CARGO_PKG_VERSION"),
        model.canonicalize().ok()?,
        meta.len(),
        meta.modified().ok()?,
        gpu,
        threads,
        context,
    )
        .hash(&mut hash);
    Some(
        base.join("dirtcheapsmart")
            .join(format!("{:016x}.plan", hash.finish())),
    )
}

fn parse_plan(text: &str, available: i32, gpu: bool) -> Option<Plan> {
    let (fields, flag) = text.trim().rsplit_once(' ')?;
    let physical = flag.parse().ok()?;
    let (a, b) = fields.split_once(' ')?;
    let threads = a.parse().ok()?;
    let layers = b.parse().ok()?;
    if !(1..=available.min(8)).contains(&threads)
        || (layers != 0 && (!gpu || !matches!(layers, 3..=25 | FULL)))
    {
        return None;
    }
    Some(Plan {
        threads,
        layers,
        physical,
    })
}

pub fn read(path: &Path, available: i32, gpu: bool) -> Option<Plan> {
    parse_plan(&fs::read_to_string(path).ok()?, available, gpu)
}

pub fn save(path: &Path, plan: Plan) -> Result<()> {
    ensure!(path.is_absolute(), "Cache path must be absolute");
    fs::create_dir_all(path.parent().unwrap())?;
    let temp = path.with_extension(format!("{}.tmp", std::process::id()));
    fs::write(
        &temp,
        format!("{} {} {}\n", plan.threads, plan.layers, plan.physical),
    )?;
    fs::rename(temp, path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_sustained_speed_over_a_short_spike() {
        let (best, rate) = search(4, true, None, |p, steps| {
            Ok(match p.layers {
                0 => 20.0 + p.threads as f64,
                6 => 31.0,
                14 if steps == 20 => 39.0,
                _ => 14.5,
            })
        })
        .unwrap()
        .winner;
        assert_eq!(
            best,
            Plan {
                physical: false,
                threads: 4,
                layers: 6
            }
        );
        assert_eq!(rate, 31.0);
    }

    #[test]
    fn tunes_smt_and_keeps_best_hybrid_even_when_cpu_wins() {
        let mut splits = std::collections::BTreeSet::new();
        let result = search(8, true, Some(4), |plan, _| {
            if plan.layers == 0 {
                return Ok(if plan.physical && plan.threads == 4 {
                    26.0
                } else {
                    24.2
                });
            }
            assert!(plan.physical);
            assert_eq!(plan.threads, 4);
            splits.insert(plan.layers);
            Ok(if plan.layers == 4 { 22.0 } else { 14.5 })
        })
        .unwrap();
        assert_eq!(result.winner.0.layers, 0);
        assert_eq!(result.hybrid.unwrap().0.layers, 4);
        assert_eq!(splits, [3, 4, HYBRID, 10, 14, 22, FULL].into());
    }

    #[test]
    fn handles_failed_gpu_and_one_cpu() {
        let (best, _) = search(1, true, None, |p, _| {
            ensure!(p.layers == 0, "unavailable");
            Ok(12.0)
        })
        .unwrap()
        .winner;
        assert_eq!(
            best,
            Plan {
                physical: false,
                threads: 1,
                layers: 0
            }
        );
    }

    #[test]
    fn ignores_invalid_cache() {
        for bad in [
            "",
            "1",
            "4 6 extra",
            "0 6 true",
            "5 6 false",
            "2 27 true",
            "2 -1 false",
        ] {
            assert!(parse_plan(bad, 4, true).is_none());
        }
        assert!(parse_plan("4 6 false", 4, false).is_none());
        assert_eq!(
            parse_plan("4 6 false\n", 4, true),
            Some(Plan {
                physical: false,
                threads: 4,
                layers: 6
            })
        );
    }
}
