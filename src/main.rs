mod chat;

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

    /// auto prefers integrated Radeon. Use cpu, gpu, or a name like Vulkan0
    #[arg(long, default_value = "auto")]
    device: String,

    /// Show available devices and exit
    #[arg(long)]
    list_devices: bool,

    /// Measure warm generation speed. In auto mode compare GPU and CPU
    #[arg(long, conflicts_with = "prompt")]
    bench: bool,

    /// Maximum new tokens per reply
    #[arg(short = 'n', long, default_value_t = 256, value_parser = clap::value_parser!(u32).range(1..=32768))]
    tokens: u32,

    /// Total tokens retained for the conversation
    #[arg(long, default_value_t = 2048, value_parser = clap::value_parser!(u32).range(256..=32768))]
    context: u32,

    /// Maximum layers on the GPU. Reduce if device memory is limited
    #[arg(long, default_value_t = 99, value_parser = clap::value_parser!(u32).range(1..=99))]
    gpu_layers: u32,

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
    let automatic = matches!(requested, "auto" | "gpu");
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

fn run(backend: &LlamaBackend, args: &Args, path: &Path, gpu: Option<&Device>) -> Result<()> {
    let threads = args
        .threads
        .unwrap_or_else(|| thread::available_parallelism().map_or(1, |n| n.get().min(4) as i32));
    let params = LlamaModelParams::default();
    let params = if let Some(device) = gpu {
        eprintln!("Using {} · {}", device.name, device.description);
        params
            .with_devices(&[device.index])?
            .with_n_gpu_layers(args.gpu_layers)
    } else {
        eprintln!("Using CPU · {threads} threads");
        params.with_devices(&[])?.with_n_gpu_layers(0)
    };
    let model = LlamaModel::load_from_file(backend, path, &params).with_context(|| {
        format!(
            "Could not load {}. Check the GGUF checksum or try --device cpu",
            path.display()
        )
    })?;
    ensure!(
        model.meta_val_str("general.architecture")? == "qwen35",
        "Expected a Qwen3.5 GGUF model"
    );
    let params = LlamaContextParams::default()
        .with_n_ctx(std::num::NonZeroU32::new(args.context))
        .with_n_batch(256)
        .with_n_ubatch(256)
        .with_n_threads(threads)
        .with_n_threads_batch(threads)
        .with_offload_kqv(gpu.is_some())
        .with_op_offload(gpu.is_some());
    let ctx = model.new_context(backend, params).context(
        "Could not allocate the context. Try --context 1024, fewer --gpu-layers or --device cpu",
    )?;
    let mut session = chat::Session::new(ctx, model.vocab());
    if args.bench {
        session.benchmark()
    } else {
        session.chat(args.prompt.as_deref(), args.tokens as usize)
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
    run(&backend, &args, &path, gpu)?;
    if args.bench && requested == "auto" && gpu.is_some() {
        run(&backend, &args, &path, None)?;
    }
    Ok(())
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
        assert!(select_gpu(&devices, "cpu").unwrap().is_none());
    }

    #[test]
    fn avoids_software_vulkan_and_fails_on_missing_explicit_gpu() {
        let devices = [device("Vulkan0", "llvmpipe", Kind::Gpu)];
        assert!(select_gpu(&devices, "auto").unwrap().is_none());
        assert!(select_gpu(&devices, "gpu").is_err());
        assert!(select_gpu(&devices, "vulkan3").is_err());
    }
}
