"""Minimal image-and-question example."""
import sys

from mavera_vlm import MaveraVLM
from mavera_vlm.inference import load_image

image_path = sys.argv[1]
question = sys.argv[2] if len(sys.argv) > 2 else "Görselde hangi hayvan var? Yalnızca kısa yanıtı yaz."

model = MaveraVLM("oguzhanercan/Mavera-9B-VLM")
result = model.answer([question], images=[load_image(image_path)], max_new_tokens=12)[0]
print(result["text"])
