---
title: Natty Or Not
emoji: 👁
colorFrom: blue
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
short_description: fun proj to detect a person is natural not enhanced
---

# Natty or Not? 🤨

## Try It

**[Live Demo on Hugging Face](https://huggingface.co/spaces/Aditya16/natty-or-not)** — no installation needed.

![demo](demo.gif)

A fun ML project that guesses if someone is natural or "enhanced" — upload a physique pic, watch The Rock judge you, and get the verdict with confetti or syringes.

**This is a hobby project for entertainment. Not medical or scientific advice.**

## Data Pipeline

Scraped ~3,500 images → removed duplicates via perceptual hashing → manual spot-check cleaning → final 2,800 split 80/10/10 train/val/test

## Tech Stack

- **Model:** ResNet-50 (transfer learning — frozen backbone, trained FC head only)
- **Dataset:** ~2,800 web-scraped images (natty vs not natty), cleaned and deduplicated
- **Training:** PyTorch, 20 epochs, Adam optimizer, lr=1e-4
- **Backend:** FastAPI
- **Frontend:** Vanilla HTML/CSS/JS

## Results

**Test set: 283 images | Accuracy: 78%**

|  | Precision | Recall | F1 |
|--|-----------|--------|----|
| Natty | 0.76 | 0.74 | 0.75 |
| Not Natty | 0.79 | 0.81 | 0.80 |

### Confusion Matrix

|  | Pred Natty | Pred Not Natty |
|--|-----------|---------------|
| **Actual Natty** | 94 | 33 |
| **Actual Not Natty** | 29 | 127 |

## What I Learned

- How to apply **transfer learning** with a frozen backbone (ResNet-50) on a custom binary classification task
- End-to-end ML pipeline: data scraping → cleaning/deduplication → training → deployment
- Why class imbalance matters — my initial dataset skewed "not natty" and hurt early recall
- Dockerizing a FastAPI + frontend app and deploying to Hugging Face Spaces

## Limitations

- 78% accuracy sounds decent but the dataset is noisy by nature — ground truth labels are ambiguous
- Model likely picks up on confounding signals (lighting, pose, image quality) rather than true physique cues
- ~2,800 images is small; more data and augmentation would help generalization
- This is for fun — don't use it for anything serious

## Run Locally

```bash
pip install -r requirements.txt
python app.py
# open http://localhost:8000
```
