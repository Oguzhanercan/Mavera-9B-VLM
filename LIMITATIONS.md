# Limitations

Mavera-9B-VLM is a research preview. Do not use it where accurate visual descriptions matter.

- **Unreliable open-ended descriptions.** In the sealed 40-image audit, 25 captions contained a material error
  (invented objects, wrong vehicle or animal type, unsupported locations or named places) and only 10 were judged
  useful and reliable. The model sometimes falls back to listing objects ("Görselde insan ve yatak var.") that are not
  present.
- **Grounding is not reliability.** The model is measurably sensitive to the correct image under teacher forcing,
  but this did not translate into comparably reliable free-running descriptions.
- **Weak compositional and spatial reasoning.** GQA subset 36.5% and natural spatial pairs 52.3% both-correct,
  below Qwen3.5-9B on the same inputs. 57 CV-Bench answers were free-text directions instead of option letters.
- **Narrow strengths.** The recognition advantage over Qwen3.5-9B is specific to a Turkish COCO label vocabulary the
  model was trained on and to strict exact-match scoring; it does not indicate better visual understanding.
- **Low resolution.** 256×256 input and 64 visual tokens. Small objects, text (OCR), counting and fine attributes
  are poorly supported.
- **Evaluation scope.** Several suites are custom or subsampled; the caption audit uses one model-assisted reviewer
  per caption without independent human verification. Some POPE and VQAv2-TR images appear as training images;
  screened results are reported. Upstream pretraining data is not fully known.
- **Language.** Prompts and training targets are mainly Turkish with some English. Behavior in other languages is
  untested.
- **Inherited limitations.** Biases and failure modes of Bilge-9B-base and SigLIP 2 apply. Text-only capability was
  checked only on a 450-question TurkishMMLU subset (36.2%).
- **Inference.** Requires a CUDA GPU and bitsandbytes. Decoding re-encodes the full sequence every step (no KV cache),
  so long generations are slow. Results were produced with the pinned package versions in `requirements.txt`.
- **Safety.** No safety tuning or red-teaming was performed. Outputs are machine-generated and must be disclosed as
  such where required (TÜBİTAK Bilge Community License, Section 7). Use must follow the license's acceptable-use terms.
