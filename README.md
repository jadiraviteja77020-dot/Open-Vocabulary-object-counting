# Open-Vocabulary Object Counting Using Vision-Language Models

A proof-of-concept object counting framework using pretrained vision-language models and a trainable counting head. The project evaluates counting across three visual domains: general objects, aerial vehicle images, and biological cell images.

## Datasets

- **FSC-147** — general object counting (https://www.kaggle.com/datasets/xuncngng/fsc147-0?resource=download)
- **CARPK** — vehicle counting in aerial images (https://huggingface.co/datasets/ShantyCam/carpk)
- **Dublin Cell Counting (DCC)** — biological cell counting (https://drive.google.com/drive/folders/1L5JHUr-Au3x9EaEGLOvxvZnHviG0TWaZ?usp=sharing)

## Methodology

The implemented pipeline combines:

1. **CLIP** for image-text semantic similarity.
2. **Grounding DINO** for text-guided object localisation.
3. **Overlapping image tiling** to improve detection of small and dense objects.
4. **Non-Maximum Suppression (NMS)** to reduce duplicate detections.
5. A custom **Counting Head** trained on extracted visual and detection features to estimate the final object count.

The Counting Head uses eight features:

- Number of detections
- Mean detection confidence
- Maximum detection confidence
- Confidence standard deviation
- CLIP image-text similarity
- Detection density
- Mean normalised bounding-box area
- Standard deviation of normalised bounding-box area

## Experimental Setup

A balanced development sample of 300 images was used:

| Dataset | Training | Validation |
|---|---:|---:|
| FSC-147 | 100 | 20 |
| CARPK | 100 | 20 |
| DCC | 100 | 20 |

A separate unseen test sample of 150 images was used for final evaluation, with 50 images from each dataset.

The evaluation used:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)

## Final Test Results

| Dataset | Baseline MAE | Proposed MAE | Baseline RMSE | Proposed RMSE |
|---|---:|---:|---:|---:|
| FSC-147 | 62.580 | **50.564** | 113.438 | **99.579** |
| CARPK | **8.180** | 15.148 | **11.642** | 18.964 |
| DCC | **13.720** | 15.512 | 19.439 | **19.237** |
| **Overall** | 28.160 | **27.075** | 66.787 | **59.570** |

The proposed approach reduced overall MAE by approximately 3.85% and RMSE by approximately 10.81% compared with the Grounding DINO baseline.

## Technologies

- Python
- Google Colab
- PyTorch
- Hugging Face Transformers
- CLIP
- Grounding DINO
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

