from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data"
DATA_RAW = DATA / "raw"
DATA_INTERMEDIATE = DATA / "intermediate"
DATA_PROCESSED = DATA / "processed"
