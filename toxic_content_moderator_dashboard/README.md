# Toxic Content Moderator

## Run

1. Copy these files into your `toxic_demo` folder, keeping your checkpoint
   (`best_hatebert_bilstm.pt.zip`) and `hatebert_local` there. Back up the old files first.
2. `pip install -r requirements.txt`
3. Once, with internet, if `hatebert_local` does not exist: `python prepare_offline.py`
4. `python app.py`, then open http://127.0.0.1:5000

`MOCK=1` shows made-up scores for testing the interface.
`LIME_SAMPLES=100` makes explanations faster but noisier (the notebook uses 100 to fasten up but 300 is good).

## Files

| Path | Purpose |
|---|---|
| `app.py` | Model loading, thresholds, `/api/analyze`, LIME |
| `research.py` | Reads saved results for `/api/research` |
| `templates/`, `static/` | Interface |
| `results/` | Saved metrics and plots from your experiments |
| `calibrated_thresholds.json` | Per-label thresholds |

To update results, replace files in `results/` and reload the page.
Adding `ablation_progress.json` fills the ablation table.

Methodology tables, dataset roles and the cautions shown beside results are written
into `templates/index.html` from the notebook code. Update them if you change training.

## API

`POST /api/analyze` takes `{"text": "...", "explain": false}`. The optional `label`
chooses which output LIME explains; without it, the highest-scoring one is used.
