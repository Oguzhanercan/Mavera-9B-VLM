"""Mavera-9B-VLM inference API and command-line interface."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageOps
from safetensors.torch import load_file
import torch

from .model import VisionEncoder, encode, generate, load_backbone
from .projector import SpatialProjector

REPO = "oguzhanercan/Mavera-9B-VLM"
DEFAULT_QUESTION = "Görseli Türkçe tek bir cümleyle betimle."


def resolve(checkpoint, revision=None):
    path = Path(checkpoint)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(checkpoint, revision=revision))


def load_image(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


class MaveraVLM:
    """Bilge-9B-base (NF4) + LoRA adapter + spatial visual prefix from frozen SigLIP2."""

    def __init__(self, checkpoint=REPO, revision=None, base=None, vision=True):
        self.checkpoint = resolve(checkpoint, revision)
        self.config = cfg = json.loads((self.checkpoint / "config.json").read_text())
        backbone = cfg["backbone"]
        self.model, self.tokenizer = load_backbone(
            self.checkpoint / "adapter", base or backbone["model"], backbone["revision"],
            backbone["config_sha256"])
        proj = cfg["projector"]
        self.projector = SpatialProjector(proj["in_features"], proj["hidden_size"], proj["grid_side"]).cuda().eval()
        self.projector.load_state_dict(load_file(self.checkpoint / "projector.safetensors", device="cuda"))
        self.vision = VisionEncoder(proj["grid_side"], cfg["vision_encoder"]) if vision else None

    @torch.inference_mode()
    def answer(self, questions, images=None, max_new_tokens=64):
        """Answer a batch of questions, each optionally paired with one PIL image."""
        visual = None
        if images is not None:
            if self.vision is None:
                raise ValueError("Load with vision=True to answer image questions")
            if len(images) != len(questions):
                raise ValueError("Provide one image per question")
            features = self.vision.encode([ImageOps.exif_transpose(image).convert("RGB") for image in images])
            visual = self.projector(features)
        prompts = [encode(self.tokenizer, question) for question in questions]
        if any(len(item.prefix) > 1024 for item in prompts):
            raise ValueError("Restrict the input to 1024 text tokens")
        return generate(self.model, self.tokenizer, prompts, visual=visual, budget=max_new_tokens)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=REPO, help="Hugging Face repo ID or local directory")
    parser.add_argument("--revision", help="Model repository revision")
    parser.add_argument("--base", help="Optional local copy of Bilge-9B-base at the pinned revision")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--question", default=DEFAULT_QUESTION)
    parser.add_argument("--max-new-tokens", type=int, choices=range(1, 257), default=64, metavar="1-256")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    model = MaveraVLM(args.checkpoint, args.revision, args.base, vision=args.image is not None)
    images = [load_image(args.image)] if args.image else None
    result = model.answer([args.question], images=images, max_new_tokens=args.max_new_tokens)[0]
    print(json.dumps(result, ensure_ascii=False) if args.json else result["text"])


if __name__ == "__main__":
    main()
