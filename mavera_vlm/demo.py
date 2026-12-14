"""Local Gradio demo for Mavera 9B VLM."""
import argparse

import gradio as gr

from .inference import DEFAULT_QUESTION, REPO, MaveraVLM

NOTICE = ("Research preview. Outputs may contain errors, especially in open-ended descriptions. "
          "Built with Bilge — [bilge.gov.tr/license](https://bilge.gov.tr/license)")


def create_demo(model):
    def answer(image, question, budget):
        question = question.strip() or DEFAULT_QUESTION
        images = [image] if image is not None else None
        return model.answer([question], images=images, max_new_tokens=int(budget))[0]["text"]

    return gr.Interface(
        fn=answer,
        inputs=[gr.Image(type="pil", label="Image"), gr.Textbox(value=DEFAULT_QUESTION, label="Question"),
                gr.Slider(1, 256, value=64, step=1, label="Max new tokens")],
        outputs=gr.Textbox(label="Answer"),
        title="Mavera 9B VLM",
        description=NOTICE,
        api_name="answer",
    ).queue(default_concurrency_limit=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=REPO)
    parser.add_argument("--revision")
    parser.add_argument("--base")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    create_demo(MaveraVLM(args.checkpoint, args.revision, args.base)).launch(
        server_name="127.0.0.1", server_port=args.port, share=False)


if __name__ == "__main__":
    main()
