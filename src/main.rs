#[cfg(target_os = "linux")]
mod affinity;
mod chat;
mod tune;
use tune::Plan;

use anyhow::{Context, Result, bail, ensure};
use clap::Parser;
use llama_cpp_2::{
    LlamaBackendDevice as Device, LlamaBackendDeviceType as Kind,
    context::params::LlamaContextParams,
    list_llama_ggml_backend_devices,
    llama_backend::LlamaBackend,
    model::{LlamaModel, params::LlamaModelParams},
};
use std::{
    env,
    path::{Path, PathBuf},
    thread,
};

const MODEL: &str = "Qwen3.5-0.8B-Q4_K_M.gguf";

#[derive(Parser)]
#[command(
    version,
    about = "Run Qwen3.5-0.8B locally. Omit the prompt for interactive chat."
)]
struct Args {
    /// One prompt, in quotes
    prompt: Option<String>,

    /// GGUF file (defaults to the bundled model beside the executable)
    #[arg(short, long)]
    model: Option<PathBuf>,

    /// auto uses tuned settings when available. Also accepts hybrid, cpu, gpu, or Vulkan0
    #[arg(long, default_value = "auto")]
    device: String,

    /// Show available devices and exit
    #[arg(long)]
    list_devices: bool,

    /// Measure warm decode speed. Auto compares CPU, hybrid and GPU
    #[arg(long, conflicts_with = "prompt")]
    bench: bool,

    /// Find and remember the fastest thread count and CPU/GPU split
    #[arg(long, conflicts_with_all = ["prompt", "bench", "gpu_layers", "threads", "list_devices"])]
    tune: bool,

    /// Pick the highest-scoring token directly instead of random sampling
    #[arg(long)]
    greedy: bool,

    /// Verify up to seven copied tokens per step for repetitive text (implies greedy)
    #[arg(long, conflicts_with_all = ["tune", "bench"])]
    lookahead: bool,

    /// Show time to first token and actual streamed output rate
    #[arg(long)]
    stats: bool,

    /// Maximum new tokens per reply
    #[arg(short = 'n', long, default_value_t = 256, value_parser = clap::value_parser!(u32).range(1..=32768))]
    tokens: u32,

    /// Total tokens retained for the conversation
    #[arg(long, default_value_t = 2048, value_parser = clap::value_parser!(u32).range(256..=32768))]
    context: u32,

    /// GPU layer budget (hybrid defaults to 6, GPU defaults to full)
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=99))]
    gpu_layers: Option<u32>,

    /// Let workers use only one logical CPU per physical core (Linux)
    #[arg(long, conflicts_with = "tune")]
    physical_cores: bool,

    /// CPU threads (defaults to at most four)
    #[arg(long, value_parser = clap::value_parser!(i32).range(1..=256))]
    threads: Option<i32>,

    /// Include llama.cpp diagnostics and layer placement
    #[arg(short, long)]
    verbose: bool,
}

fn model_path() -> Result<PathBuf> {
    let path = env::current_exe()?.with_file_name(MODEL);
    Ok(if path.is_file() { path } else { MODEL.into() })
}

fn select_gpu<'a>(devices: &'a [Device], requested: &str) -> Result<Option<&'a Device>> {
    if requested == "cpu" {
        return Ok(None);
    }
    let automatic = matches!(requested, "auto" | "gpu" | "hybrid");
    let gpu = devices
        .iter()
        .filter(|d| matches!(d.device_type, Kind::Gpu | Kind::IntegratedGpu))
        .filter(|d| {
            let desc = d.description.to_ascii_lowercase();
            if automatic {
                !["llvmpipe", "lavapipe", "swiftshader"]
                    .iter()
                    .any(|s| desc.contains(s))
            } else {
                d.name.eq_ignore_ascii_case(requested)
            }
        })
        .max_by_key(|d| {
            let name = d.description.to_ascii_lowercase();
            let radeon = name.contains("radeon") || name.contains("amd");
            (matches!(d.device_type, Kind::IntegratedGpu), radeon)
        });
    if gpu.is_none() && requested != "auto" {
        bail!(
            "No matching GPU for '{requested}'. Check --list-devices and your Vulkan driver, or try --device cpu."
        );
    }
    Ok(gpu)
}

struct Runner<'a> {
    backend: &'a LlamaBackend,
    args: &'a Args,
    path: &'a Path,
    gpu: Option<&'a Device>,
}

impl Runner<'_> {
    fn load(&self, layers: u32) -> Result<LlamaModel> {
        let params = LlamaModelParams::default();
        let params = if layers > 0 {
            let device = self
                .gpu
                .context("No hardware GPU for this split. Check --list-devices.")?;
            params
                .with_devices(&[device.index])?
                .with_n_gpu_layers(layers)
        } else {
            params.with_devices(&[])?.with_n_gpu_layers(0)
        };
        let model =
            LlamaModel::load_from_file(self.backend, self.path, &params).with_context(|| {
                format!(
                    "Could not load {}. Check the GGUF checksum or try --device cpu",
                    self.path.display()
                )
            })?;
        ensure!(
            model.meta_val_str("general.architecture")? == "qwen35",
            "Expected a Qwen3.5 GGUF model"
        );
        Ok(model)
    }

    fn session<'m>(&self, model: &'m LlamaModel, plan: Plan) -> Result<chat::Session<'m>> {
        let params = LlamaContextParams::default()
            .with_n_ctx(std::num::NonZeroU32::new(self.args.context))
            .with_n_rs_seq(if self.args.lookahead {
                chat::DRAFT as u32
            } else {
                0
            })
            .with_n_batch(128)
            .with_n_ubatch(128)
            .with_n_threads(plan.threads)
            .with_n_threads_batch(plan.threads)
            .with_offload_kqv(plan.layers > 0)
            // Keep CPU blocks together. Auto-moving individual operations
            // across the split can cause hundreds of Vulkan transfers.
            .with_op_offload(plan.layers >= 26);
        let ctx = model.new_context(self.backend, params).context(
            "Could not allocate the context. Try --context 1024, fewer --gpu-layers or --device cpu",
        )?;
        Ok(chat::Session::new(ctx, model.vocab(), self.args.lookahead))
    }

    fn with_affinity<T>(&self, plan: Plan, f: impl FnOnce() -> Result<T>) -> Result<T> {
        if !plan.physical {
            return f();
        }
        #[cfg(target_os = "linux")]
        {
            let cores = affinity::Cores::detect().context("Cannot read Linux CPU topology")?;
            ensure!(
                plan.threads <= cores.count,
                "Requested more workers than physical cores"
            );
            cores.run(f)
        }
        #[cfg(not(target_os = "linux"))]
        bail!("--physical-cores requires Linux")
    }

    fn bench(&self, model: &LlamaModel, plan: Plan, steps: usize) -> Result<f64> {
        let rate = self.with_affinity(plan, || self.session(model, plan)?.benchmark(steps))?;
        eprintln!("{rate:5.1} tokens/s  {}", plan.flags());
        Ok(rate)
    }

    fn run(&self, request: &str) -> Result<()> {
        let args = self.args;
        let available = thread::available_parallelism().map_or(1, |n| n.get() as i32);
        let physical = args.physical_cores;
        #[cfg(target_os = "linux")]
        let topology = affinity::Cores::detect().ok();
        #[cfg(target_os = "linux")]
        let physical_count = topology.as_ref().map(|c| c.count);
        #[cfg(not(target_os = "linux"))]
        let physical_count: Option<i32> = None;
        let default_threads = if physical {
            physical_count.unwrap_or(available).min(available)
        } else {
            available
        };
        let threads = args.threads.unwrap_or(default_threads.min(4));
        let cache = tune::cache_path(
            self.path,
            self.gpu.map(|d| d.description.as_str()),
            available,
            args.context,
        );
        if let Some(gpu) = self.gpu {
            eprintln!("Available GPU · {} · {}", gpu.name, gpu.description);
        }
        if args.tune {
            ensure!(
                request == "auto",
                "Run --tune with automatic device selection"
            );
            // Keep the weights resident when trying another thread count.
            // Drop the previous allocation before changing device placement.
            let mut loaded = None;
            #[cfg(target_os = "linux")]
            let smt = topology.filter(|c| c.has_siblings).map(|c| c.count);
            #[cfg(not(target_os = "linux"))]
            let smt = None;
            let result = tune::search(available, self.gpu.is_some(), smt, |p, steps| {
                if !matches!(loaded, Some((n, _)) if n == p.layers) {
                    drop(loaded.take());
                    loaded = Some((p.layers, self.load(p.layers)?));
                }
                self.bench(&loaded.as_ref().unwrap().1, p, steps)
            })?;
            let (plan, rate) = result.winner;
            eprintln!(
                "Fastest measured setting · {rate:.1} tokens/s · {}",
                plan.flags()
            );
            match cache {
                Some(path) => {
                    if let Some((split, rate)) = result.hybrid {
                        eprintln!("Best hybrid · {rate:.1} tokens/s · {}", split.flags());
                        if let Err(e) = tune::save(&path.with_extension("hybrid"), split) {
                            eprintln!("Could not cache hybrid settings ({e}).");
                        }
                    }
                    match tune::save(&path, plan) {
                        Ok(()) => eprintln!("Saved for automatic use in {}", path.display()),
                        Err(e) => eprintln!("Could not cache settings ({e}). Use the flags above."),
                    }
                }
                None => eprintln!("Cache unavailable. Use the flags above."),
            }
            return Ok(());
        }
        if args.bench && request == "auto" && args.gpu_layers.is_none() {
            self.bench(
                &self.load(0)?,
                Plan {
                    threads,
                    layers: 0,
                    physical,
                },
                tune::STEPS,
            )?;
            if self.gpu.is_some() {
                for layers in [tune::HYBRID, tune::FULL] {
                    self.bench(
                        &self.load(layers)?,
                        Plan {
                            threads,
                            layers,
                            physical,
                        },
                        tune::STEPS,
                    )?;
                }
            }
            return Ok(());
        }
        let layers = match request {
            "cpu" => {
                ensure!(
                    args.gpu_layers.is_none(),
                    "--device cpu cannot use --gpu-layers"
                );
                0
            }
            "hybrid" => {
                let n = args.gpu_layers.unwrap_or(tune::HYBRID);
                ensure!(
                    (3..=25).contains(&n),
                    "Use 3 to 25 GPU layers for hybrid Qwen3.5-0.8B"
                );
                n
            }
            _ if self.gpu.is_none() && args.gpu_layers.is_none() => 0,
            "auto" => args.gpu_layers.unwrap_or(tune::HYBRID),
            _ => args.gpu_layers.unwrap_or(tune::FULL),
        };
        let mut plan = Plan {
            threads,
            layers,
            physical,
        };
        let cache = cache.map(|path| {
            if request == "hybrid" {
                path.with_extension("hybrid")
            } else {
                path
            }
        });
        if matches!(request, "auto" | "hybrid")
            && !physical
            && args.threads.is_none()
            && args.gpu_layers.is_none()
            && let Some(cached) = cache.and_then(|p| tune::read(&p, available, self.gpu.is_some()))
            && (!cached.physical || physical_count.is_some_and(|n| n >= cached.threads))
            && (request != "hybrid" || cached.hybrid())
        {
            plan = cached;
            eprintln!("Loaded tuned settings");
        }
        let model = self.load(plan.layers)?;
        if args.bench {
            self.bench(&model, plan, tune::STEPS)?;
        } else {
            eprintln!("Using {}", plan.flags());
            self.with_affinity(plan, || {
                self.session(&model, plan)?.chat(
                    args.prompt.as_deref(),
                    args.tokens as usize,
                    args.greedy,
                    args.stats,
                )
            })?;
        }
        Ok(())
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    let mut backend = LlamaBackend::init()?;
    if !args.verbose {
        backend.void_logs();
    }
    let devices = list_llama_ggml_backend_devices();
    if args.list_devices {
        for d in devices {
            println!("{}  {:?}  {}", d.name, d.device_type, d.description);
        }
        return Ok(());
    }
    let path = match &args.model {
        Some(p) => p.clone(),
        None => model_path()?,
    };
    ensure!(
        path.is_file(),
        "Missing {}. Extract the full release or pass --model <file.gguf>.",
        path.display()
    );
    let requested = args.device.to_ascii_lowercase();
    let gpu = select_gpu(&devices, &requested)?;
    if requested == "auto" && gpu.is_none() {
        eprintln!("No hardware GPU detected. Check your Vulkan driver for Radeon acceleration.");
    }
    Runner {
        backend: &backend,
        args: &args,
        path: &path,
        gpu,
    }
    .run(&requested)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn device(name: &str, description: &str, device_type: Kind) -> Device {
        Device {
            name: name.into(),
            description: description.into(),
            device_type,
            index: 0,
            backend: "Vulkan".into(),
            memory_total: 0,
            memory_free: 0,
        }
    }

    #[test]
    fn prefers_integrated_radeon_and_respects_overrides() {
        let devices = [
            device("Vulkan0", "Radeon discrete", Kind::Gpu),
            device("Vulkan1", "AMD Radeon Graphics", Kind::IntegratedGpu),
            device("Vulkan2", "Other", Kind::IntegratedGpu),
        ];
        assert_eq!(
            select_gpu(&devices, "auto").unwrap().unwrap().name,
            "Vulkan1"
        );
        assert_eq!(
            select_gpu(&devices, "vulkan0").unwrap().unwrap().name,
            "Vulkan0"
        );
        assert_eq!(
            select_gpu(&devices, "hybrid").unwrap().unwrap().name,
            "Vulkan1"
        );
        assert!(select_gpu(&devices, "cpu").unwrap().is_none());
    }

    #[test]
    fn avoids_software_vulkan_and_fails_on_missing_explicit_gpu() {
        let devices = [device("Vulkan0", "llvmpipe", Kind::Gpu)];
        assert!(select_gpu(&devices, "auto").unwrap().is_none());
        assert!(select_gpu(&devices, "gpu").is_err());
        assert!(select_gpu(&devices, "hybrid").is_err());
        assert!(select_gpu(&devices, "vulkan3").is_err());
    }
}
