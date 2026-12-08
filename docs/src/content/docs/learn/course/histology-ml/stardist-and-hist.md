---
title: "Histology & ML model plugins"
description: "Install and discover lucem[hist] and lucem[ml] (StarDist, SAM, InstanSeg) via uv extras."
editUrl: https://github.com/neuro-kitchen/lucem/edit/main/playground/06_histology_and_ml/01_stardist_and_hist.py
sidebar:
  order: 1
---

Histology is an extra of the `lucem` wheel; the model plugins are programs, installed by the
command line:

```sh
uv add "lucem[hist]"
lucem plugins install stardist     # or instanseg, sam, all
```

**Discover installed model plugins and check `lucem.hist`**

```python
import lucem

for p in lucem.ml.plugins():
    print(f"{p['name']} {p['version']} ({p['program']})")
    for m in p["models"]:
        print(f"  - {m['id']}: {m['name']}")
```

The whole script is [`playground/06_histology_and_ml/01_stardist_and_hist.py`](https://github.com/neuro-kitchen/lucem/blob/main/playground/06_histology_and_ml/01_stardist_and_hist.py). Run it with `uv run python playground/06_histology_and_ml/01_stardist_and_hist.py`.
