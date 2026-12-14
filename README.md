<p align="center">
  <img src="assets/mavera-banner.png" alt="Mavera" width="720">
</p>

<h1 align="center">Mavera-9B-VLM</h1>

<p align="center">
  Open-weight Turkish-first vision-language research preview built on Bilge-9B-base and SigLIP 2
</p>

<p align="center">
  <a href="https://huggingface.co/oguzhanercan/Mavera-9B-VLM">Model Weights</a> ·
  <a href="https://github.com/Oguzhanercan/Mavera-9B-VLM">GitHub</a> ·
  <a href="https://oguzhanercan.github.io/">Research Article</a> ·
  <a href="https://oguzhanercan.github.io/">Author Website</a>
</p>

<p align="center">
  <a href="https://bilge.gov.tr/license">Built with Bilge</a> ·
  derived from <a href="https://huggingface.co/BILGEM-AI/Bilge-9B-base">Bilge-9B-base</a> by TÜBİTAK BİLGEM
</p>

Mavera-9B-VLM is an independent project. It is not an official Bilge release and is not endorsed by TÜBİTAK or
TÜBİTAK BİLGEM.

Mavera-9B-VLM is a **research preview** of a Turkish-first vision-language model. It adds a visual interface to
Bilge-9B-base with a frozen [SigLIP 2](https://arxiv.org/abs/2502.14786) Base encoder, a learned projector and a
QLoRA adapter. It answers short visual questions and produces Turkish image descriptions, but its open-ended
descriptions are often unreliable. It is not a production-ready general-purpose VLM.

This repository contains the inference code, a CLI, a local Gradio demo, evaluation manifests, raw predictions and
the scoring code for the reported results. Model weights are on Hugging Face:
[`oguzhanercan/Mavera-9B-VLM`](https://huggingface.co/oguzhanercan/Mavera-9B-VLM).

## Architecture

| Component | Release configuration |
| --- | --- |
| Language backbone | `BILGEM-AI/Bilge-9B-base` @ `80a1afcddd45b33cebad7924d3233316d33dde88`, 4-bit NF4 (double quantization, bf16 compute) |
| Adapter | LoRA r=16, α=32, dropout 0, on q/k/v/o/gate/up/down projections of all 36 decoder layers (47,185,920 parameters) |
| Vision encoder | `google/siglip2-base-patch16-256` @ `3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab`, frozen; 256×256 input, 16×16 patches, final-layer patch states |
| Visual tokens | 16×16 patch grid average-pooled to 8×8 = 64 tokens, row-major |
| Projector | learned additive row + column embeddings → Linear(768→4096) → GELU → Linear(4096→4096) → LayerNorm with a fixed gain (19,943,424 trainable parameters) |
| Scale | the fixed LayerNorm gain sets the per-token L2 norm of visual tokens to 1.830, the mean L2 norm of Bilge input-embedding rows |
| Sequence | `<|im_start|>system …<|im_end|>\n<|im_start|>user\n` + 64 visual embeddings + question + `<|im_end|>\n<|im_start|>assistant\n`; no special image token |
| Decoding | greedy, left padding, explicit position IDs, full re-encoding each step (no KV cache) |

The visual prefix follows the LLaVA design ([Liu et al., 2023](https://arxiv.org/abs/2304.08485)). The projector was
initialized following PORTAL ([Gröger et al., 2026](https://arxiv.org/abs/2610.18598)) and its output scale is matched
to the backbone's embedding norm, motivated by [Li et al., 2025](https://arxiv.org/abs/2512.08374). Adaptation uses
[LoRA](https://arxiv.org/abs/2106.09685) on a [QLoRA](https://arxiv.org/abs/2305.14314)-quantized backbone.

## Installation

Requirements: Linux, Python 3.10+, one CUDA GPU with at least 10 GB of memory (bitsandbytes NF4). The measured peak
reservation for single-image inference on an RTX 3090 (24 GB) was 7.0 GiB.

```bash
git clone https://github.com/Oguzhanercan/Mavera-9B-VLM.git
cd Mavera-9B-VLM
pip install -e ".[demo]"
```

Bilge-9B-base is a gated model. Accept its license on Hugging Face and log in (`hf auth login`) before first use.
The code downloads Bilge-9B-base and SigLIP 2 at their pinned revisions; the Mavera repository contains only the
adapter, the projector and configuration.

## Usage

```python
from mavera_vlm import MaveraVLM
from mavera_vlm.inference import load_image

model = MaveraVLM("oguzhanercan/Mavera-9B-VLM")
image = load_image("photo.jpg")
print(model.answer(["Görselde hangi hayvan var? Yalnızca kısa yanıtı yaz."], images=[image], max_new_tokens=12)[0])
# {'text': ..., 'eos': True, 'new_tokens': ...}
```

Command line and demo:

```bash
mavera-vlm --image photo.jpg --question "Görseli Türkçe tek bir cümleyle betimle."
mavera-vlm-demo --port 7860      # local Gradio UI on 127.0.0.1
```

`--base /path/to/Bilge-9B-base` uses a local copy of the backbone; its `config.json` must match the pinned revision.
The model is not registered with `transformers` Auto classes and does not use `trust_remote_code`.

## Results

All numbers are percentages from the released predictions (`benchmarks/results/predictions`) and can be recomputed
with `python -m benchmarks.score`. Baseline: Qwen3.5-9B with matched 256×256 input, NF4, thinking disabled, greedy,
12 new tokens. See [EVALUATION.md](EVALUATION.md) for scopes and protocol and
[`benchmarks/results/ledger.json`](benchmarks/results/ledger.json) for the machine-readable ledger.

| Evaluation | Scope | Mavera-9B-VLM | Qwen3.5-9B |
| --- | ---: | ---: | ---: |
| CV-Bench, official source-weighted accuracy | 2,638 (full) | 48.86 | 78.67† |
| POPE accuracy, exposure-screened | 8,388 of 9,000 | 79.26 | 86.50 |
| POPE F1, exposure-screened | 8,388 of 9,000 | 75.44 | 85.21 |
| VQAv2-TR strict exact match, screened (custom Turkish subset) | 2,196 | 62.16 | 80.92 |
| VQAv2-TR ten-reference consensus, screened | 2,196 | 66.53 | 85.94 |
| GQA strict exact match (balanced-val subset) | 1,500 | 36.53 | 65.00 |
| Natural spatial pairs, both correct | 388 pairs | 52.32 | 57.22 |
| COCO dominant-object recognition‡ | 1,000 | 65.20 | 49.30 |
| Useful and reliable captions, sealed audit | 40 images | 25.0 (10/40) | 77.5 (31/40) |

† After replaying the 636 Qwen outputs that hit the 12-token limit without an answer (490 recovered; 146 still
invalid, so this is a lower bound). Uncorrected: 65.84. ‡ Not a fair comparison: Mavera was trained with the same
Turkish COCO label vocabulary; Qwen synonyms count as errors.

Qwen3.5-9B is clearly stronger on general visual QA, hallucination probing, compositional reasoning and captions.

## Limitations

See [LIMITATIONS.md](LIMITATIONS.md). In short: open-ended descriptions frequently contain material errors
(25/40 captions in the sealed audit), compositional and spatial reasoning are weak, the evaluation subsets are small
or custom, and the model inherits the limitations of Bilge-9B-base and SigLIP 2.

## Mavera model family

| Model | Role |
| --- | --- |
| Mavera-9B-VLM (this repository) | multimodal research preview: image and text input, text output |
| [Mavera-FLASH-9B](https://github.com/Oguzhanercan/Mavera-FLASH-9B) | EAGLE-3-style speculative-decoding drafter that accelerates text generation of Bilge-9B-base |

The two are separate research artifacts built on the same backbone. Mavera-9B-VLM does not use the FLASH
drafter, and there is no combined accelerated multimodal model.

## References

- Liu et al. [Visual Instruction Tuning](https://arxiv.org/abs/2304.08485). NeurIPS 2023.
- Tschannen et al. [SigLIP 2](https://arxiv.org/abs/2502.14786). 2025.
- Gröger et al. [Rethinking Projector Training in Multimodal LLMs](https://arxiv.org/abs/2610.18598). 2026.
- Li et al. [The Unseen Bias: How Norm Discrepancy in Pre-Norm MLLMs Leads to Visual Information Loss](https://arxiv.org/abs/2512.08374). 2025.
- Hu et al. [LoRA](https://arxiv.org/abs/2106.09685). 2021. Dettmers et al. [QLoRA](https://arxiv.org/abs/2305.14314). 2023.
- Benchmarks: [CV-Bench](https://huggingface.co/datasets/nyu-visionx/CV-Bench), [POPE](https://arxiv.org/abs/2305.10355),
  [VQAv2](https://arxiv.org/abs/1612.00837), [GQA](https://arxiv.org/abs/1902.09506), [Crossmodal-3600](https://arxiv.org/abs/2205.12522).

## License

Code in this repository: Apache-2.0 ([LICENSE](LICENSE)). Model weights: TÜBİTAK Bilge Community License
(`bilge-community-1.0`), see the Hugging Face repository. Third-party notices: [NOTICE](NOTICE).
