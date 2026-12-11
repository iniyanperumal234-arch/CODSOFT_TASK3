import argparse
from pathlib import Path

def caption_image(path):
    try:
        from PIL import Image
        from transformers import BlipProcessor, BlipForConditionalGeneration
    except ImportError as exc:
        raise SystemExit("Install dependencies: pip install -r requirements.txt") from exc

    image_path = Path(path)
    if not image_path.is_file():
        raise SystemExit(f"Image not found: {image_path}")

    model_name = "Salesforce/blip-image-captioning-base"
    print("Loading BLIP model. The first run downloads model files...")
    processor = BlipProcessor.from_pretrained(model_name)
    model = BlipForConditionalGeneration.from_pretrained(model_name)
    image = Image.open(image_path).convert("RGB")
    inputs = processor(image, return_tensors="pt")
    output = model.generate(**inputs, max_new_tokens=40)
    return processor.decode(output[0], skip_special_tokens=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a caption for an image.")
    parser.add_argument("image", help="Path to a JPG or PNG image")
    args = parser.parse_args()
    print("\nGenerated caption:", caption_image(args.image))
