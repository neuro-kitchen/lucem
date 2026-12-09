# %% [markdown]
# # Histology and ML Model Plugins (`lucem[hist]`, `lucem[ml]`)
#
# Heavy optional parts come separately:
#
# - `uv add "lucem[hist]"`: stain deconvolution (H&E, H-DAB), tissue masks, cell measurement
# - the model plugins (StarDist, SAM, InstanSeg) are programs on GitHub Releases:
#   `lucem plugins install all` (lucem's command line)
# - `uv add "lucem[web]"` / `"lucem[app]"`: the browser viewer or the desktop app

# %%
import lucem

print("lucem version:", lucem.__version__)
print("ML plugin search dirs:", [str(d) for d in lucem.ml.plugin_dirs()])

plugins = lucem.ml.plugins()
if not plugins:
    print("No model plugins found yet. Install them with: lucem plugins install all")
else:
    for p in plugins:
        print(f"Plugin: {p['name']} {p['version']} ({p['program']})")
        for m in p["models"]:
            state = "installed" if m.get("installed") else "downloads on first use"
            print(f"  - {m['id']}: {m['name']} [{state}]")

# %% [markdown]
# ## Optional histology module (`lucem[hist]`)

# %%
try:
    hist = lucem.hist
    print("lucem.hist is available:", dir(hist)[:8])
except ImportError:
    print('lucem.hist not installed. Install with: uv add "lucem[hist]"')
