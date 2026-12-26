# Medium-Specific Image Generation with GANs

Does the artistic medium of the training images affect the quality of
what a GAN generates? This final-year research project compares models
trained on photographs and on watercolours of apples.

## Data
| Medium     | Images | Source |
|------------|--------|--------|
| Photograph | 204    | Hugging Face: `Tom-nerd/apple-images` |
| Watercolour| 3,715  | [USDA source and link] |

All images are padded and resized to 512x512.

## Method
- GAN built in TensorFlow/Keras with a 100-dimensional noise input
- Batch size 4, 20,000 training iterations per run
- Evaluation: FID, SSIM and LPIPS

## Limitations
- The datasets differ greatly in size (204 vs 3,715), so differences
  in quality can't be attributed to medium alone.
- [Anything else, such as training instability or limited compute]

## Files
- `Main.ipynb`: data preparation and training
- `photo_gan_script.py`: photograph model training and evaluation
- `*.h5`: saved generator and discriminator checkpoints
