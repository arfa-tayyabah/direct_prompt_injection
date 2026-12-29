"""
Makes colab_upload.zip with ONLY what Colab needs to train DistilBERT:
    src/                        (our code)
    datasets/processed/train.csv, val.csv

It leaves out .venv, models, test.csv and heldout.csv (not needed for training).
Run from the project root:   python make_colab_zip.py
"""
import zipfile
from pathlib import Path

OUTPUT = Path("colab_upload.zip")
FILES = [p for p in Path("src").rglob("*") if p.is_file() and "__pycache__" not in p.parts]
FILES += [Path("datasets/processed/train.csv"), Path("datasets/processed/val.csv")]

missing = [str(p) for p in FILES if not p.exists()]
if missing:
    raise SystemExit(f"Missing files: {missing}\nRun 'python -m src.preprocessing.clean_data' first.")

with zipfile.ZipFile(OUTPUT, "w", zipfile.ZIP_DEFLATED) as zf:
    for path in FILES:
        zf.write(path, path.as_posix())          # forward slashes, so it also unzips on Linux
print(f"Created {OUTPUT} with {len(FILES)} files ({OUTPUT.stat().st_size / 1024:.0f} KB)")
