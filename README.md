# llama.cpp-RDNA3

This fork makes llama.cpp faster on AMD RDNA3 GPUs (gfx1100, Radeon RX 7900 series). The main target is the ROCm/HIP backend; Vulkan comes second. Every change is meant to stay upstream-compatible and upstreamable: isolated, written to the ggml backend conventions, gated to RDNA3 (`GGML_CUDA_CC_IS_RDNA3*`) where it is architecture-specific, with a kill switch or opt-in where it changes behaviour, and without public API breaks. The fork regularly merges ggml-org/llama.cpp master (last merge in master: [#138](https://github.com/rafasmour/llama.cpp-RDNA3/pull/138), ggml-org `e5cd6e34c`).

## What it adds compared with upstream

Merged fork PRs that are still in the tree. Earlier fork changes that upstream later replaced with its own version are not listed.

**FlashAttention on RDNA3**
- q8_0/q4_0 K/V read directly in the tile kernel: [#6](https://github.com/rafasmour/llama.cpp-RDNA3/pull/6)
- Head size 256 MMA kernel tuned for prompt batches (port of upstream PR 31746): [#61](https://github.com/rafasmour/llama.cpp-RDNA3/pull/61)
- Larger K/V staging for the head size 256 two-column tile kernel (port of upstream PR 31761): [#75](https://github.com/rafasmour/llama.cpp-RDNA3/pull/75)
- Results no longer depend on the data of masked KV rows: [#77](https://github.com/rafasmour/llama.cpp-RDNA3/pull/77)
- WMMA kernel for head size 512: [#81](https://github.com/rafasmour/llama.cpp-RDNA3/pull/81)
- Attention over a K/V row list (kv_rows) on RDNA3: [#104](https://github.com/rafasmour/llama.cpp-RDNA3/pull/104)
- Indexed bias in the MMA kernel (Inkling 2 prompts): [#143](https://github.com/rafasmour/llama.cpp-RDNA3/pull/143)
- Stream-k for long-KV MMA attention: [#156](https://github.com/rafasmour/llama.cpp-RDNA3/pull/156)

**MoE and I-quant mat-vec**
- Gate/up/GLU and bias fused in mmvq for 2-8 columns: [#7](https://github.com/rafasmour/llama.cpp-RDNA3/pull/7)
- q8_1 activation quantization shared between mat-vec and MUL_MAT_ID calls: [#11](https://github.com/rafasmour/llama.cpp-RDNA3/pull/11), [#18](https://github.com/rafasmour/llama.cpp-RDNA3/pull/18)
- mmvq warp counts retuned for the RX 7900 XT; wider steps for Q4_K/Q5_K/Q6_K/Q4_0/Q8_0: [#14](https://github.com/rafasmour/llama.cpp-RDNA3/pull/14), [#83](https://github.com/rafasmour/llama.cpp-RDNA3/pull/83)
- No per-row activation sums in the K-quant mat-vec kernels: [#32](https://github.com/rafasmour/llama.cpp-RDNA3/pull/32)
- Shorter sign application for IQ2/IQ3: [#94](https://github.com/rafasmour/llama.cpp-RDNA3/pull/94)
- MoE mat-vec kernel for up to 8 tokens: [#85](https://github.com/rafasmour/llama.cpp-RDNA3/pull/85)
- Shared expert: sigmoid-gated tail fused, gate computed in the tail kernel, Q8_0 shared expert in the I-quant expert launch: [#17](https://github.com/rafasmour/llama.cpp-RDNA3/pull/17), [#96](https://github.com/rafasmour/llama.cpp-RDNA3/pull/96), [#100](https://github.com/rafasmour/llama.cpp-RDNA3/pull/100)
- Compact expert ids made once per MoE layer; expert down activation scale in one kernel: [#123](https://github.com/rafasmour/llama.cpp-RDNA3/pull/123), [#129](https://github.com/rafasmour/llama.cpp-RDNA3/pull/129)
- One warp per row in the float mat-vec for short rows of tall matrices: [#148](https://github.com/rafasmour/llama.cpp-RDNA3/pull/148)

**Matrix multiplication (prompt and speculative verify batches)**
- q8_0 MMA k loop kept rolled at J == 32 (port of upstream PR 31751): [#57](https://github.com/rafasmour/llama.cpp-RDNA3/pull/57)
- MMQ or dequantized gemm chosen by matrix size: [#59](https://github.com/rafasmour/llama.cpp-RDNA3/pull/59)
- MMQ tile prefetch and split WMMA, ported from RDNA3.5 to RDNA3 (upstream PR 28714): [#91](https://github.com/rafasmour/llama.cpp-RDNA3/pull/91)
- Few-row WMMA MMQ for Q8_0 from 9 columns (speculative verify widths): [#106](https://github.com/rafasmour/llama.cpp-RDNA3/pull/106)
- F16 copy of a gemm input made once for the mat-muls that share it: [#127](https://github.com/rafasmour/llama.cpp-RDNA3/pull/127)
- Small F32 products without rocBLAS; faster NVFP4 MMQ: [#141](https://github.com/rafasmour/llama.cpp-RDNA3/pull/141), [#147](https://github.com/rafasmour/llama.cpp-RDNA3/pull/147)

**Fusions (fewer launches per token)**
- q8_1 copy written by the producing kernel (rms_norm, unary + mul, padded rows, FA combine, row product): [#49](https://github.com/rafasmour/llama.cpp-RDNA3/pull/49), [#51](https://github.com/rafasmour/llama.cpp-RDNA3/pull/51), [#108](https://github.com/rafasmour/llama.cpp-RDNA3/pull/108), [#110](https://github.com/rafasmour/llama.cpp-RDNA3/pull/110), [#125](https://github.com/rafasmour/llama.cpp-RDNA3/pull/125)
- Two RMS norms in a row in one kernel (RMS_NORM2); layer output scale in rms_norm: [#150](https://github.com/rafasmour/llama.cpp-RDNA3/pull/150), [#155](https://github.com/rafasmour/llama.cpp-RDNA3/pull/155), [#113](https://github.com/rafasmour/llama.cpp-RDNA3/pull/113)
- K/V stored in the cache by the kernel that makes the rows (rotated q8_0/q4_0 cache, V norm): [#152](https://github.com/rafasmour/llama.cpp-RDNA3/pull/152)
- Conv state store and conv-input product in the concat kernel; gate product in ssm_conv: [#73](https://github.com/rafasmour/llama.cpp-RDNA3/pull/73), [#117](https://github.com/rafasmour/llama.cpp-RDNA3/pull/117), [#115](https://github.com/rafasmour/llama.cpp-RDNA3/pull/115)
- Gated delta net: gate activations fused into the mat-vec, both gates in one launch, q/k l2 norm as one op: [#24](https://github.com/rafasmour/llama.cpp-RDNA3/pull/24), [#47](https://github.com/rafasmour/llama.cpp-RDNA3/pull/47), [#98](https://github.com/rafasmour/llama.cpp-RDNA3/pull/98), [#12](https://github.com/rafasmour/llama.cpp-RDNA3/pull/12)
- Attention gate read from the Q projection rows without a copy: [#119](https://github.com/rafasmour/llama.cpp-RDNA3/pull/119)
- Fewer launches around the Gemma 4 per-layer input gate: [#89](https://github.com/rafasmour/llama.cpp-RDNA3/pull/89)

**Speculative decoding (MTP, DFlash, DSpark)**
- Equal draft lengths when several slots draft together: [#41](https://github.com/rafasmour/llama.cpp-RDNA3/pull/41)
- DFlash features of all sequences in the same draft decodes; target features skipped for prompt rows outside the drafter window; logits of the drafted rows only (part of upstream PR 33537): [#65](https://github.com/rafasmour/llama.cpp-RDNA3/pull/65), [#149](https://github.com/rafasmour/llama.cpp-RDNA3/pull/149), [#153](https://github.com/rafasmour/llama.cpp-RDNA3/pull/153)
- Cheaper verify: one preselected candidate for greedy sampling, no full sort in the rejection verify, sampler clone only when a checkpoint may be restored: [#145](https://github.com/rafasmour/llama.cpp-RDNA3/pull/145), [#146](https://github.com/rafasmour/llama.cpp-RDNA3/pull/146), [#29](https://github.com/rafasmour/llama.cpp-RDNA3/pull/29)

**Model-specific work** (Qwen4 and Inkling 2 support itself comes from upstream)
- Inkling 2: relative positions on the device, in-place short conv, depth mix without copies, fused loop controller for prompt batches: [#139](https://github.com/rafasmour/llama.cpp-RDNA3/pull/139), [#140](https://github.com/rafasmour/llama.cpp-RDNA3/pull/140), [#142](https://github.com/rafasmour/llama.cpp-RDNA3/pull/142), [#144](https://github.com/rafasmour/llama.cpp-RDNA3/pull/144)
- Gemma 4: no prune get_rows when every token is an output: [#151](https://github.com/rafasmour/llama.cpp-RDNA3/pull/151)
- LFM2: conv state read in place: [#121](https://github.com/rafasmour/llama.cpp-RDNA3/pull/121)

**MoE cache, KV cache, scheduler, server**
- MoE cache: empty slots filled from large batches: [#154](https://github.com/rafasmour/llama.cpp-RDNA3/pull/154)
- Optional scheduler per small batch size, `LLAMA_SCHED_PER_SIZE` (approach of upstream PR 31156): [#40](https://github.com/rafasmour/llama.cpp-RDNA3/pull/40)
- Optional cap on prompt tokens per step while other slots generate, `LLAMA_SERVER_BUSY_PROMPT_TOKENS`: [#69](https://github.com/rafasmour/llama.cpp-RDNA3/pull/69)
- KV cache: mask from positions for single-sequence streams, graph reuse with a unified mask, evenly spaced sequences share a ubatch: [#38](https://github.com/rafasmour/llama.cpp-RDNA3/pull/38), [#63](https://github.com/rafasmour/llama.cpp-RDNA3/pull/63), [#79](https://github.com/rafasmour/llama.cpp-RDNA3/pull/79)
- Recurrent state: rollback slot order built once per graph; state cleared with a fill (upstream PR 31913): [#8](https://github.com/rafasmour/llama.cpp-RDNA3/pull/8), [#43](https://github.com/rafasmour/llama.cpp-RDNA3/pull/43)
- Sampling: penalties visit only penalized tokens, top-k candidates from the largest logits, logits scanned on worker threads; checkpoint storage reused: [#21](https://github.com/rafasmour/llama.cpp-RDNA3/pull/21), [#28](https://github.com/rafasmour/llama.cpp-RDNA3/pull/28), [#67](https://github.com/rafasmour/llama.cpp-RDNA3/pull/67), [#35](https://github.com/rafasmour/llama.cpp-RDNA3/pull/35)
- HIP: registered host buffers for batched tensor reads and writes, hipCUB argsort, two-launch top-k for long rows, concat for short rows: [#34](https://github.com/rafasmour/llama.cpp-RDNA3/pull/34), [#36](https://github.com/rafasmour/llama.cpp-RDNA3/pull/36), [#23](https://github.com/rafasmour/llama.cpp-RDNA3/pull/23), [#55](https://github.com/rafasmour/llama.cpp-RDNA3/pull/55), [#45](https://github.com/rafasmour/llama.cpp-RDNA3/pull/45)
- Tests: decode and verify shapes for FA, MUL_MAT and MUL_MAT_ID in test-backend-ops: [#5](https://github.com/rafasmour/llama.cpp-RDNA3/pull/5)

**Vulkan**
- Subgroup POOL_1D shader (upstream #33221), MoE activation scale in one shader, RMS_NORM + SCALE and MUL_MAT + RESHAPE + ADD fusions (upstream PRs 33287, 33288), one row per workgroup for the K-quant mat-vec on RDNA3: [#157](https://github.com/rafasmour/llama.cpp-RDNA3/pull/157), [#158](https://github.com/rafasmour/llama.cpp-RDNA3/pull/158), [#159](https://github.com/rafasmour/llama.cpp-RDNA3/pull/159), [#160](https://github.com/rafasmour/llama.cpp-RDNA3/pull/160)

**In review** (open, not in master yet)
- Merge of ggml-org master `8b8de44c2`: [#179](https://github.com/rafasmour/llama.cpp-RDNA3/pull/179)
<!-- IN-REVIEW-LIST: update when the open [ovn] PRs land -->

## Vulkan status

The Vulkan backend builds from this tree, and the Vulkan PRs above are merged. RDNA3 work so far is HIP-first. No Vulkan benchmark numbers are published here yet.

## Build for gfx1100 (ROCm)

Tested with ROCm 10.1.0.

```sh
HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
cmake -S . -B build -G Ninja \
    -DGGML_HIP=ON -DGGML_HIP_GRAPHS=ON -DAMDGPU_TARGETS=gfx1100 \
    -DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;q8_0-q4_0" \
    -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j 16 --target llama-server llama-bench
```

Vulkan: configure with `-DGGML_VULKAN=ON` instead of the HIP options. See [docs/build.md](docs/build.md) for details and other backends.

## Benchmarks (our measurements)

Only numbers measured on this fork. Hardware: AMD Radeon RX 7900 XT 20 GB, ROCm 10.1.0, 16-core CPU, 15 GB RAM.

**Qwen4-35B-A3B UD-IQ4_XS**, fork master `928d72141`, measured 2026-12-04 through llama-server, one session. Prompts are real text and code (not random tokens). Settings: ubatch 512, batch 1024, 8 threads, `LLAMA_SCHED_PER_SIZE=1`, `LLAMA_SERVER_BUSY_PROMPT_TOKENS=64`, sampling temperature 1.0, top-p 0.95, top-k 20; tokenizer pre-type overridden to `qwen35` (this tree predates upstream's `qwen4` pre-tokenizer). tg and pp in tokens/s.

| Config | Offload | Drafting | tg short | tg 2k | tg 25k | tg 92k | pp 2k | pp 25k | pp 92k | Host |
|---|---|---|---|---|---|---|---|---|---|---|
| 96k ctx, f16 KV | experts of layers 0-8 on CPU, 256 MiB expert cache | MTP, 1 draft token (68-86% accepted) | 54.2 / 59.2 | 58.6 | 46.3 | 49.0 | 987 | 987 | 733 | quiet |
| 96k ctx, f16 KV | experts of layers 0-8 on CPU, 832 MiB expert cache | none | 57.2 / 51.5 | 55.9 | 51.7 | not run | 1138 | 1068 | not run | quiet |
| 8k ctx, f16 KV | all layers and experts on GPU | none | 66.5 | 65.0 | - | - | 1862 | - | - | other builds running |

"tg short" is a 48-token and a 4-token prompt with 600 generated tokens (reasoning on); the long prompts are text or code with a question about a line hidden in the middle (25.3k and 91.7k tokens), 300-400 generated tokens. With experts on the CPU, decode speed depends on host load; the first two rows were measured on a quiet host (load average about 3.5, no builds running). Peak VRAM of the first row was 19.53 GiB during the 92k prompt.

**Other models** (TODO: fill from the GPU test phase; same rules: fork build commit, date, context, KV type, offload, drafting)

| Model | Config | Offload | Drafting | tg short | tg 32k | tg near-full | pp | Build / date |
|---|---|---|---|---|---|---|---|---|
| TODO | | | | | | | | |

## Credits

- [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) and all its contributors. This fork is built on their work.
- Authors of the upstream PRs ported here (PR numbers refer to ggml-org/llama.cpp):
  - ravel7524: [31746](https://github.com/ggml-org/llama.cpp/pull/31746), [31751](https://github.com/ggml-org/llama.cpp/pull/31751), [31761](https://github.com/ggml-org/llama.cpp/pull/31761)
  - liangliangchang: [28714](https://github.com/ggml-org/llama.cpp/pull/28714)
  - am17an: [31156](https://github.com/ggml-org/llama.cpp/pull/31156)
  - mahounairo: [31913](https://github.com/ggml-org/llama.cpp/pull/31913)
  - LLLeix: [33537](https://github.com/ggml-org/llama.cpp/pull/33537)
  - Rootodus: [33221](https://github.com/ggml-org/llama.cpp/pull/33221)
  - jeffbolznv: [33287](https://github.com/ggml-org/llama.cpp/pull/33287), [33288](https://github.com/ggml-org/llama.cpp/pull/33288)
<!-- CREDITS-FORKS: add other RDNA forks (with link and license) only when a merged or open fork PR uses their code or tests -->

The patches in this fork are written with AI assistance (the commit trailers say so) and tested on the hardware above before they are merged. Anyone who proposes one of them upstream must follow upstream's [contribution guidelines](CONTRIBUTING.md), including its rules on AI-assisted contributions.

---

# Upstream llama.cpp README

# llama.cpp

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani%20OR%20author%3Aanujj)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [google/wuffs](https://github.com/google/wuffs) - Single-file image format decoder, used by multimodal subsystem - Apache 2.0 or MIT license
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
