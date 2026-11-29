"""Repository-relative paths. Override with environment variables if your files live elsewhere."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get('BCI_RTT_FILE', ROOT / 'data' / 'mc_rtt-05ms-val.h5'))
SARSOP = Path(os.environ.get('SARSOP_BIN', ROOT / 'third_party' / 'sarsop' / 'src' / 'pomdpsol'))
RESULTS = ROOT / 'results'
FIGURES = ROOT / 'figures'
RESULTS.mkdir(exist_ok=True); FIGURES.mkdir(exist_ok=True)
