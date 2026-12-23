# DirtCheapSmart

Run Qwen3.5-0.8B locally on Linux with a Ryzen processor. This Rust terminal app uses
[llama.cpp](https://github.com/ggml-org/llama.cpp) through
[llama-cpp-2](https://github.com/utilityai/llama-cpp-rs). It streams text,
keeps the model loaded between messages, and reuses the conversation cache.
No API key, server, or Python installation is needed to chat.

## Linux quick start

[Download the Linux x86-64 archive](https://github.com/gayjewboi88-ui/dirtcheapsmart/releases/download/v0.1.0/dirtcheapsmart-0.1.0-linux-x86_64.tar.gz)
and its [SHA-256 checksum](https://github.com/gayjewboi88-ui/dirtcheapsmart/releases/download/v0.1.0/dirtcheapsmart-0.1.0-linux-x86_64.tar.gz.sha256).
The archive includes the executable and model. Run these commands in the download directory.

```sh
sha256sum -c dirtcheapsmart-0.1.0-linux-x86_64.tar.gz.sha256 &&
tar -xzf dirtcheapsmart-0.1.0-linux-x86_64.tar.gz &&
cd dirtcheapsmart-0.1.0-linux-x86_64 &&
./dirtcheapsmart --list-devices &&
./dirtcheapsmart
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

Run these commands from the extracted directory.

```sh
./dirtcheapsmart --bench
./dirtcheapsmart --device gpu "Explain why the sky looks blue."
./dirtcheapsmart --device cpu --threads 4
```

The default prefers an integrated Radeon and requests all layers on the selected
GPU. If no hardware GPU is available it uses the CPU. To require a particular
device, pass its listed name, e.g. `--device Vulkan0`. Use `--verbose` to check
the number of layers offloaded.

Ryzen integrated graphics share system memory with the CPU. Either device can
win. Compare the **tokens/s** printed by `--bench` and use the faster device.
It replays the same prompt and continuation on the selected GPU and then the CPU.
It times 64 single-token decode steps with greedy sampling after a warm-up,
excluding model loading, prompt processing and screen output. Chat uses top-k
and top-p sampling, so actual speeds will vary.

- If GPU allocation fails, try `--gpu-layers 12 --context 1024` or `--device cpu`.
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
To run the model-backed test, place the GGUF in the project root or set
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
