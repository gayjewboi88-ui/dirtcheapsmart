# DirtCheapSmart

Run Qwen3.5-0.8B locally on a Ryzen laptop. This Rust terminal app uses
[llama.cpp](https://github.com/ggml-org/llama.cpp) through
[llama-cpp-2](https://github.com/utilityai/llama-cpp-rs). It streams text,
keeps the model loaded between messages, and reuses the conversation cache.
No API key, server, or Python installation is needed to chat.

## Quick start

[Download the x64 bundle for Windows and Linux](https://github.com/gayjewboi88-ui/dirtcheapsmart/releases/download/v0.1.0/dirtcheapsmart-0.1.0-x64.zip)
and **extract the entire ZIP**. Keep the GGUF next to the executable.

- **Windows 10 or 11** — Install a current AMD Radeon graphics driver, then open
  `dirtcheapsmart.exe`. If Windows reports a missing MSVC runtime, install the
  [Microsoft Visual C++ x64 redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe).
- **Linux x86-64** — Install the Vulkan loader and a Radeon Vulkan driver
  (on Debian, `libvulkan1 mesa-vulkan-drivers`). In the extracted directory run
  `chmod +x dirtcheapsmart` and then `./dirtcheapsmart`.

The binaries target AVX2-capable processors such as AMD Ryzen. The Vulkan loader
must be installed even to run the bundled build in CPU mode. A CPU-only source
build is available below.

Check the startup line for your Radeon, then type a message and press Enter.
Use `/reset` to clear the conversation or `/quit` to leave. Prompts and replies
stay on your machine.

## Find the fastest setting

In PowerShell, run these commands in the extracted folder. On Linux replace
`.\dirtcheapsmart.exe` with `./dirtcheapsmart`.

```powershell
.\dirtcheapsmart.exe --list-devices
.\dirtcheapsmart.exe --bench
.\dirtcheapsmart.exe --device gpu "Explain why the sky looks blue."
.\dirtcheapsmart.exe --device cpu --threads 4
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
(including glslc and SPIR-V headers). For Windows use MSVC x64, LLVM and the
[LunarG SDK](https://vulkan.lunarg.com/). The manual Windows build workflow
shows the tested SDK version. On Debian 13 the native build packages are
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
