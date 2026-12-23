# DirtCheapSmart

Run Qwen3.5-0.8B locally on Linux with a Ryzen processor. This Rust terminal app uses
[llama.cpp](https://github.com/ggml-org/llama.cpp) through
[llama-cpp-2](https://github.com/utilityai/llama-cpp-rs). It streams text,
keeps the model loaded between messages, and reuses the conversation cache.
No API key, server, or Python installation is needed to chat.

## Linux quick start

**Already have v0.1.0?** The same GGUF works. Download just the
[new binary](https://github.com/gayjewboi88-ui/dirtcheapsmart/releases/download/v0.2.0/dirtcheapsmart)
and its [checksum](https://github.com/gayjewboi88-ui/dirtcheapsmart/releases/download/v0.2.0/dirtcheapsmart.sha256)
beside your model. Verify with `sha256sum -c dirtcheapsmart.sha256`, then run
`chmod +x dirtcheapsmart` and `./dirtcheapsmart --tune`.

**First install**

[Download the Linux x86-64 archive](https://github.com/gayjewboi88-ui/dirtcheapsmart/releases/download/v0.2.0/dirtcheapsmart-0.2.0-linux-x86_64.tar.gz)
and its [SHA-256 checksum](https://github.com/gayjewboi88-ui/dirtcheapsmart/releases/download/v0.2.0/dirtcheapsmart-0.2.0-linux-x86_64.tar.gz.sha256).
The archive includes the executable and model. Run these commands in the download directory.

```sh
sha256sum -c dirtcheapsmart-0.2.0-linux-x86_64.tar.gz.sha256 &&
tar -xzf dirtcheapsmart-0.2.0-linux-x86_64.tar.gz &&
cd dirtcheapsmart-0.2.0-linux-x86_64 &&
./dirtcheapsmart --list-devices &&
./dirtcheapsmart --tune &&
./dirtcheapsmart --stats
```

Check the startup line for your Radeon. Enter a message and press Enter.
Use `/reset` to clear the conversation or `/quit` to leave. Prompts and replies
stay on your machine. Keep the GGUF beside the executable.

### Linux requirements

The prebuilt runner needs an AVX2 processor, glibc 2.38 or newer, a recent
libstdc++ (GLIBCXX_3.4.30), and the Vulkan loader. For Radeon acceleration
install Mesa's RADV driver. If Vulkan is missing, install these packages for
your distribution.

| Distribution | Command |
| --- | --- |
| Ubuntu 24.04+ or Debian 13+ | `sudo apt install libvulkan1 mesa-vulkan-drivers` |
| Fedora | `sudo dnf install vulkan-loader mesa-vulkan-drivers` |
| Arch Linux | `sudo pacman -S --needed vulkan-icd-loader vulkan-radeon` |

If your distribution ships an older glibc, build from source below.
The bundled binary needs the Vulkan loader even in CPU mode.

## Find the fastest setting

Run `./dirtcheapsmart --tune` once on your computer, then choose how to chat.

| Command | What runs |
| --- | --- |
| `./dirtcheapsmart --stats` | Fastest saved configuration, including CPU-only if it won |
| `./dirtcheapsmart --device hybrid --stats` | Fastest saved split using **both** the CPU and Radeon |
| `./dirtcheapsmart --device cpu --threads 4 --physical-cores` | CPU workers restricted to one logical CPU per physical core |
| `./dirtcheapsmart --device gpu` | Requests full GPU offload |
| `./dirtcheapsmart --bench` | Fixed 64-step comparisons on CPU, a six-layer split and GPU, where available |

The tuner screens thread counts and six GPU layer budgets (3, 4, 6, 10, 14 and
22) plus full offload. It starts with 20 warm decode steps per setting, then
rechecks the two leaders, best CPU and best hybrid with 64 steps each.
On a Ryzen 3 7320C with all four cores and eight threads visible, it also tries
restricting workers to one logical CPU per core. This affects only the runner.
If Linux hides the topology, normal scheduling still works.

The benchmark replays identical tokens and selects the highest score each step.
It excludes startup, prompt processing and printing. The tuner remembers the
winners under `$XDG_CACHE_HOME/dirtcheapsmart` (normally `~/.cache/dirtcheapsmart`).
Rerun it after changing your power settings, drivers or cooling. Explicit
`--threads` or `--gpu-layers` overrides the saved plan.

### What hybrid mode does

The CPU evaluates the first blocks and Vulkan evaluates the last blocks of **one
model for one conversation**. A split keeps most operations on the device holding
the corresponding weights. Before tuning, automatic mode prefers a Radeon and
uses a GPU layer budget of 6, or uses CPU if no hardware GPU is available.
This checkpoint counts the output and an unused prediction block in that budget,
leaving four active decoder blocks on Vulkan and twenty on the CPU. The driver
can keep unsupported tensors on the CPU. To inspect placement, run
`./dirtcheapsmart --device hybrid --verbose`. To pick a specific card, use
`--device Vulkan0 --gpu-layers 6` with the name from `--list-devices`.

Each block needs the output of the preceding one, and integrated graphics share
RAM bandwidth with the CPU. The separate rates do not add. Use `--stats` to
see time to first token after loading and the rate for subsequent reply tokens.
50 tokens/s requires an average of 20 ms per output token.

### Faster decoding options

- `--greedy` takes the highest score directly, skipping random sampling and the
  large candidate buffer. This can produce more repetitive answers.
- `--lookahead` uses greedy decoding and checks up to seven predicted tokens in a
  batch. It finds repeated text in the current prompt and answer, verifies each
  prediction with Qwen, and rolls back mismatches. It works best for copying
  and repeated code. Free-form prose can be slower. It uses extra memory for
  rollback, and batch rounding can change answers. Use it with `--stats` to
  see the number of accepted draft tokens.
- If GPU allocation fails, try `--device hybrid --gpu-layers 3 --context 1024`
  or `--device cpu`. If Vulkan drivers are unavailable, use a CPU-only build.
- Use `--tokens 512` for longer answers (default 256). The default 2048-token
  context covers the whole conversation. Use `/reset` when it fills or raise
  `--context` at the cost of extra memory.
- Run `--help` for all options.

## Build from source

Install stable Rust, a C++17 toolchain, CMake, libclang, and the Vulkan SDK
(including glslc and SPIR-V headers). On Debian 13 the native build packages are
`build-essential cmake libclang-dev libvulkan-dev glslc spirv-headers`.

```sh
cargo build --release --locked
cargo test --release --locked
cargo run --release --locked -- --model /path/to/Qwen3.5-0.8B-Q4_K_M.gguf --bench
```

If Vulkan isn't installed, build with `cargo build --release --locked --no-default-features`.
To run the model-backed tests, place the GGUF in the project root or set
`DCS_TEST_MODEL` to its path and run `cargo test --release --locked -- --ignored`.

## Model provenance

The bundle contains a **text-only Q4_K_M** conversion of the
[original checkpoint](https://github.com/gayjewboi88-ui/dirtcheapsmart/releases/tag/qwen-2fc06364715b967f1860aea9cf38778875588b17)
from [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)
under Apache 2.0. The smaller weights reduce memory traffic. Quantization can
affect accuracy. The app uses the checkpoint's non-thinking chat format.
The original Safetensors archive cannot be used directly as a GGUF.

To reproduce the conversion on Linux, download the original checkpoint's tar
and SHA256SUMS. Use [llama.cpp b11429](https://github.com/ggml-org/llama.cpp/releases/tag/b11429)
with its Python conversion dependencies and `llama-quantize` on PATH.

```sh
sha256sum -c SHA256SUMS && tar -xf Qwen3.5-0.8B.tar
python /path/to/llama.cpp/convert_hf_to_gguf.py model --outtype f16 --outfile qwen-f16.gguf
llama-quantize qwen-f16.gguf Qwen3.5-0.8B-Q4_K_M.gguf Q4_K_M 4
```

To mirror a new upstream revision, use **Actions → Import Qwen3.5-0.8B →
Run workflow** on main. Each upstream revision gets a separate original
checkpoint release. The import records the commit in `model/REVISION`.
It does not regenerate the bundled GGUF.
