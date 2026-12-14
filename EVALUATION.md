# Evaluation

## Common protocol

| Setting | Mavera-9B-VLM | Qwen3.5-9B (matched) |
| --- | --- | --- |
| Weights | release projector `494b1d7c…`, adapter `a51a2d95…` | `Qwen/Qwen3.5-9B` @ `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |
| Precision | NF4 language model, bf16 SigLIP 2 | NF4 language model, bf16 vision tower and LM head |
| Image | EXIF-corrected RGB, SigLIP 2 processor resize to 256×256 (bilinear, aspect ratio not kept) | EXIF-corrected RGB, `PIL.resize((256, 256))` (bicubic, aspect ratio not kept), then the Qwen processor |
| Prompt | fixed Turkish system prompt, ChatML template | default chat template, `enable_thinking=False` |
| Question | identical text and suffix for both models | identical |
| Decoding | greedy, 12 new tokens, batch 8, left padding | greedy, 12 new tokens, batch 8, left padding |

Suffixes: POPE ` Answer yes or no.`; CV-Bench ` Answer with the option letter.`; GQA ` Give a short answer.`;
VQAv2-TR and recognition ` Yalnızca kısa yanıtı yaz.`; natural spatial and TurkishMMLU none (options are inline).

The interpolation filters differ between the two pipelines; both models see a 256×256 image. Each model runs with
its own native template, so the system prompts differ.

## Suites

| Suite | Source | Scope | Metric |
| --- | --- | --- | --- |
| CV-Bench | `nyu-visionx/CV-Bench` @ `bc284db5` | all 2,638 test questions | `((ADE20K + COCO)/2 + Omni3D)/2` on the leading option letter |
| POPE | `AoiDragon/POPE` @ `08d957b9`, COCO val2014 | all 9,000 questions (random, popular, adversarial) | accuracy, precision, recall, F1 with the official POPE label rule |
| VQAv2-TR | VQAv2 val2014, translated to Turkish with fixed templates | 2,400 questions in six answer categories | strict normalized exact match; consensus over ten translated references |
| GQA | GQA 1.2 balanced validation (English) | 1,500 stratified questions | strict normalized exact match |
| Natural spatial | COCO instance annotations | 388 distinct-image pairs with opposite answers | both answers of a pair correct |
| Recognition | COCO val2017 instance annotations | 1,000 stratified images | strict exact match with one Turkish category label |
| TurkishMMLU-sub | TurkishMMLU | 450 stratified text-only questions | leading option letter |
| Caption audit | Crossmodal-3600 | 40 images held out until the checkpoint was fixed | useful-and-reliable rate and material errors |

VQAv2-TR, natural spatial and recognition are custom fixtures, not official benchmarks. GQA and recognition are
subsets. None of these results is a leaderboard submission.

Normalization: Unicode NFC, case folding (including Turkish dotted İ), word characters only, number words mapped
to digits for VQAv2-TR. Invalid outputs (no option letter, empty text) count as wrong. POPE maps any answer whose
first sentence contains "no"/"not" to "no" and everything else to "yes", as in the official evaluation.

## Exposure screening

Some POPE and VQAv2-TR images (COCO val2014) are also COCO train2017 images. 28 POPE images (504 questions) and
139 VQAv2-TR images (148 questions) occur as caption or VQA training images in the Mavera training data (images only;
the benchmark questions and labels were not used for training). The screened rosters remove these and every other
image matched to any earlier project training data by image identity, exact bytes, decoded pixels including
horizontal mirrors, or perceptual hashing: POPE 8,388/9,000 and VQAv2-TR 2,196/2,400 remain. CV-Bench has no
confirmed overlap; 9 rows with possible perceptual matches are removed in its screened roster.

The pretraining data of Bilge-9B-base and SigLIP 2 is not fully known, so contamination-free evaluation cannot be
guaranteed.

## CV-Bench output-length correction

With a 12-token limit, Qwen3.5-9B answered 636 CV-Bench questions with an unfinished explanation instead of a
letter. Mavera had no such rows; its 57 invalid answers are complete free-text answers (`left`, `right`, `2`).

The correction policy was fixed before any replay output existed:

1. Trigger: the original output has no leading option letter and stopped at 12 tokens without EOS. This selects
   636 Qwen rows and 0 Mavera rows.
2. Replay those rows with 192 new tokens and otherwise identical inputs, weights, template, greedy decoding and batch
   size 8.
3. Accept the leading option letter, or an explicit option letter on the final line of a completed (EOS) answer.
   Free text is never mapped to an option.
4. Keep the original invalid result when the replay's first 12 decoded tokens differ from the archived output
   (35 rows), when the replay has no EOS (113 rows), or when no explicit letter is found.

Result: 490 of 636 rows recovered; the corrected Qwen score is 78.67 (full) and 78.73 (screened), versus 65.84 and
65.85 uncorrected. The 146 rows that remain invalid make this a lower bound for Qwen. Output length and parser
failures are formatting behavior, not evidence about visual understanding. Replay outputs are in
`benchmarks/results/predictions/cvbench-qwen3.5-9b-matched-cap-retry-192.jsonl`.

## Caption audit

Each model generated one Turkish sentence (64 new tokens) per image for 40 Crossmodal-3600 photographs that were
sealed until the checkpoint was fixed. Captions were shuffled and judged blind to their source by a model-assisted
reviewer inspecting the photograph, with a rubric for supported claims, salient entities, attribute binding, spatial
claims, fluency, material errors and overall usefulness. There was one reviewer per caption, no independent human
verification and no agreement estimate; treat these counts as indicative.

| Metric | Mavera-9B-VLM | Qwen3.5-9B matched |
| --- | ---: | ---: |
| Useful and reliable | 10/40 | 31/40 |
| Captions with material errors | 25/40 | 8/40 |
| Supported factual claims | 95/136 | 212/240 |
| Salient entities recalled | 64/134 | 125/134 |

With shuffled images, Mavera produced 0/40 useful captions. A teacher-forced diagnostic on the same 40 images gave a
mean reference log-likelihood gain of +1.851 nats per token for the correct image over a shuffled image (95% cluster
bootstrap 1.389–2.344). This measures sensitivity to the image under teacher forcing; it does not measure whether
generated captions are correct.

## Reproducing the scores

```bash
python -m benchmarks.score
python -m benchmarks.score --gqa-questions /path/to/val_balanced_questions.json   # adds GQA
```

Manifests reference images by dataset-relative path; images are not redistributed. TurkishMMLU texts and answers
are not redistributed, so that suite is not re-scored by this command.

Regenerating predictions requires the images at the manifest locators and one GPU; Mavera predictions use
`MaveraVLM.answer(..., max_new_tokens=12)` in batches of eight.
