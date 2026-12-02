"""All file locations in one place. Override the artifacts folder with STYLESENSE_ARTIFACTS."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = Path(os.environ.get("STYLESENSE_ARTIFACTS", ROOT / "artifacts"))


def find_out_dir(base: Path = ARTIFACTS) -> Path:
    """Return the folder that holds model/ and gallery/ (handles the zip being extracted one level deep)."""
    for cand in [base, base / "stylesense_out", *[p for p in base.glob("*") if p.is_dir()]]:
        if (cand / "model" / "labels.json").exists():
            return cand
    raise FileNotFoundError(
        f"No trained artifacts found in {base}. Download stylesense_artifacts.zip (GitHub Release v1.0 or your Colab run) "
        "into the artifacts/ folder (see README)."
    )

# Pre-trained clothing-segmentation model (downloaded from Hugging Face, see README).
SEGMENTER_DIR = ARTIFACTS / "segformer_clothes"
