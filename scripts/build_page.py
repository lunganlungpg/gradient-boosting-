"""Put the credit-example counts into docs/index.html."""

import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
a = np.load(ROOT / "results/credit_costs.npz")
p, y, cuts = a["p"], a["y"], np.arange(1, 61) / 100
data = {"n": len(y), "P": int(y.sum()), "tp": [int(((p > c) & (y == 1)).sum()) for c in cuts],
        "fp": [int(((p > c) & (y == 0)).sum()) for c in cuts]}
page = ROOT / "docs/index.html"
block = f"/*DATA*/{json.dumps(data, separators=(',', ':'))}/*END*/"
html = re.sub(r"/\*DATA\*/\{.*?/\*END\*/", block, page.read_text(encoding="utf-8"),
              count=1, flags=re.S)
page.write_text(html, encoding="utf-8")
