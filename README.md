# StyleSense

Cloud-based visual search & complete-the-look for fashion e-commerce.
Full documentation: [docs/README.md](docs/README.md) · Report: [docs/report.md](docs/report.md) · Viva notes: [docs/VIVA_NOTES.md](docs/VIVA_NOTES.md)

## Quick start
```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
curl -L -o stylesense_artifacts.zip https://github.com/shambhavii05/stylesense/releases/download/v1.0/stylesense_artifacts.zip   # trained model + 5k gallery (GitHub Release v1.0)
unzip stylesense_artifacts.zip -d artifacts/
python app/app.py                                # prints a local URL and a public gradio.live link
```
To retrain, run `notebooks/train_colab.ipynb` (Google Colab) or `notebooks/train_kaggle.ipynb` (Kaggle) on a T4 GPU.
