# Fruit Freshness Detection

A web app that looks at a photo of a fruit and predicts two things: which fruit it is, and whether it is fresh or rotten. It uses a multi-task ResNet18 model built with PyTorch and served with Flask.

![Prediction result](screenshots/prediction-result.png)

## Features

- Recognises apples, bananas and strawberries
- Classifies each fruit as fresh or rotten
- Shows a confidence score for both predictions
- Includes the trained weights, so you can run it without training

## How it works

One ResNet18 backbone extracts the image features. Two separate output layers share those features: one predicts the fruit, the other predicts freshness.

```mermaid
flowchart LR
  A[Photo, 224 x 224] --> B[ResNet18 backbone]
  B --> C[Fruit: apple, banana, strawberry]
  B --> D[Freshness: fresh, rotten]
```

## Tech stack

Python, PyTorch, torchvision, Flask, HTML

## Getting started

```bash
git clone https://github.com/Tohusss/fruit-freshness-detection.git
cd fruit-freshness-detection
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000 and upload a photo.

![Upload screen](screenshots/app-interface.png)

## Tests

```bash
python -m unittest
```

## Project structure

| Path | Purpose |
| --- | --- |
| `app.py` | Flask app |
| `src/model.py` | Multi-task ResNet18 model |
| `src/train.py` | Training script |
| `src/predict.py` | Prediction on a single image |
| `models/` | Trained weights |
| `data/` | Sample images |
| `web/` | Page template and static files |

## Limitations

The model only knows three fruits, so a photo of anything else still gets one of those labels. The full training dataset is not included in this repository.

## Next steps

- Support more fruits
- Add real-time camera prediction
- Deploy the app online

## Author

**Tauhidul Islam** · [@Tohusss](https://github.com/Tohusss)
