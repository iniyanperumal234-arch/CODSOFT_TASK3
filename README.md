# Task 3 – Image Captioning

Generates a short description of an image using the pre-trained BLIP image-captioning model.

## Install
Python 3.9+ and internet access are recommended.

```bash
pip install -r requirements.txt
```

## Run
```bash
python main.py photo.jpg
```

The first run downloads the BLIP model and may take a few minutes.

## How it works
1. Pillow loads the image.
2. BLIP's processor prepares the image.
3. The pre-trained model generates text.
4. The program prints the caption.

Model: `Salesforce/blip-image-captioning-base`.
