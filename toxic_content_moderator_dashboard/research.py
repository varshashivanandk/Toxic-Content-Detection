"""Reads saved experiment outputs from ./results. Nothing here computes new predictions
or invents numbers: a missing file is reported as missing."""
import glob, json, math, os, re

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
PROPOSED = "HateBERT+BiLSTM (Proposed Model)"

JSON_FILES = {
    "seeds": "seed_results_raw",
    "generalisation": "generalisation_results",
    "test": "test_results",
    "ablation": "ablation_progress",
}

FIGURES = {
    "training_curves": "Training curves of the main model",
    "per_label_metrics_bar": "Precision, recall and F1 per explicit label (threshold 0.5)",
    "explicit_confusion_matrices": "Confusion matrix per explicit label (threshold 0.5)",
    "implicit_confusion_matrix": "Implicit hate confusion matrix (threshold 0.5)",
    "roc_curves": "ROC curves, explicit labels",
    "pr_curves": "Precision-recall curves, explicit labels",
    "confusion_matrices": "Cross-dataset confusion matrices, six models by three datasets",
    "generalisation_comparison": "Saved cross-dataset comparison plot (its legend shows only three models)",
    "domain_shift_heatmap": "Saved cross-dataset F1 heatmap (see the notes on its title)",
    "seed_variance_boxplot": "Explicit macro-F1 across seeds",
    "dataset_composition": "Dataset sizes",
}


def find(stem, ext):
    """Accepts 'name.ext' and download copies such as 'name (2).ext'."""
    pattern = re.compile(re.escape(stem) + r"( ?\(\d+\))?\." + ext + "$")
    hits = [p for p in glob.glob(os.path.join(glob.escape(RESULTS), "*." + ext))
            if pattern.match(os.path.basename(p))]
    exact = os.path.join(RESULTS, f"{stem}.{ext}")
    return exact if exact in hits else (sorted(hits)[-1] if hits else None)


def _clean(value):
    """NaN and infinity are not valid JSON for the browser."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    return value


def summarise(runs_by_model):
    """Mean and population standard deviation per metric, as in the notebook (np.std)."""
    out = []
    for model, runs in runs_by_model.items():
        if not runs:
            continue
        metrics = {}
        for key in runs[0]:
            if key in ("model_name", "seed"):
                continue
            vals = [r[key] for r in runs if isinstance(r.get(key), (int, float))]
            if not vals:
                continue
            mean = sum(vals) / len(vals)
            std = math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals))
            metrics[key] = {"mean": mean, "std": std, "n": len(vals)}
        out.append({"model": model, "seeds": [r.get("seed") for r in runs], "metrics": metrics})
    return out


def load():
    data, files, errors = {}, {}, {}
    for key, stem in JSON_FILES.items():
        path = find(stem, "json")
        data[key] = None
        if not path:
            continue
        try:
            with open(path, encoding="utf-8") as f:
                raw = _clean(json.load(f))
            if key in ("seeds", "ablation"):
                data[key] = summarise(raw)
            elif key == "generalisation":
                data[key] = {k: v for k, v in raw.items() if k != "significance"}
                data["significance"] = raw.get("significance")
            else:
                data[key] = raw
            files[key] = os.path.basename(path)
        except Exception as e:  # a damaged file must not take down the page
            errors[key] = f"{os.path.basename(path)} could not be read: {e}"
    figures = {}
    for name, caption in FIGURES.items():
        path = find(name, "png")
        if path:
            figures[name] = {"file": os.path.basename(path), "caption": caption}
    return {**data, "figures": figures, "files": files, "errors": errors, "proposed": PROPOSED}
