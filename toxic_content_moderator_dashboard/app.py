import glob, json, os, re, threading
import numpy as np
from flask import Flask, abort, jsonify, render_template, request, send_from_directory
from werkzeug.exceptions import HTTPException

import research

_here = os.path.dirname(os.path.abspath(__file__))

def find_ckpt():
    if os.environ.get("MOCK") == "1":
        return ""
    if os.environ.get("CKPT"):
        return os.environ["CKPT"]
    import tempfile, zipfile
    for d in (_here, os.path.dirname(_here), os.path.join(os.path.expanduser("~"), "Downloads")):
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            p, low = os.path.join(d, f), f.lower()
            if os.path.isfile(p) and low.endswith((".pt", ".pth", ".zip")) and ("hatebert_bilstm" in low or low == "best_model.pt"):
                return p
            for root in (p, os.path.join(p, f)):  # unzipped checkpoint folder (maybe nested)
                if os.path.isdir(root) and os.path.exists(os.path.join(root, "data.pkl")):
                    out = os.path.join(tempfile.gettempdir(), f + ".pt")
                    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
                        for r, _, files in os.walk(root):
                            for n in files:
                                full = os.path.join(r, n)
                                z.write(full, f + "/" + os.path.relpath(full, root).replace(os.sep, "/"))
                    return out
    raise FileNotFoundError("Checkpoint not found. Put best_hatebert_bilstm_pt.zip in the same folder as app.py.")

CKPT = find_ckpt()
print("Using checkpoint:", CKPT)
MOCK = os.environ.get("MOCK") == "1"
HF_NAME = "GroNLP/hateBERT"
LOCAL_HF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hatebert_local")
MAX_LEN = 128
BATCH = 32                                                  # keeps LIME's memory use low
LIME_SAMPLES = int(os.environ.get("LIME_SAMPLES", 100))     # interactive default; use 300 for fuller offline explanations
LIME_FEATURES = 10                                          
LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate", "implicit_hate"]
DEFAULT_THRESHOLDS = {"toxic": 0.5, "severe_toxic": 0.4, "obscene": 0.5, "threat": 0.35,
                      "insult": 0.5, "identity_hate": 0.35, "implicit_hate": 0.40}
THRESHOLDS = dict(DEFAULT_THRESHOLDS)

def load_thresholds():
    found = sorted(glob.glob(os.path.join(glob.escape(_here), "cali*thresholds*.json")))
    if not found:
        print("WARNING: no calibrated thresholds file next to app.py. Using default thresholds.")
        return
    with open(found[0], encoding="utf-8") as f:
        saved = json.load(f)
    used = {l: float(saved[l]) for l in LABELS if l in saved}
    if not used:
        raise ValueError(f"No known labels in {found[0]}")
    THRESHOLDS.update(used)
    print("Thresholds loaded from:", found[0])
    left = [l for l in LABELS if l not in used]
    if left:
        print("Using default threshold for:", ", ".join(left))

load_thresholds()

app = Flask(__name__)
model = tokenizer = None

MODEL_LOCK = threading.Lock()
_ticket_lock = threading.Lock()
_latest_ticket = 0

class Cancelled(Exception):
    """Raised inside a LIME run when a newer request has arrived."""

def new_ticket():
    global _latest_ticket
    with _ticket_lock:
        _latest_ticket += 1
        return _latest_ticket

def is_stale(ticket):
    return ticket != _latest_ticket

def load_model():
    global model, tokenizer
    import torch, torch.nn as nn, torch.nn.functional as F
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    src = LOCAL_HF if os.path.isdir(LOCAL_HF) else HF_NAME
    tokenizer = AutoTokenizer.from_pretrained(src)

    class AttentionPool(nn.Module):
        def __init__(self, d):
            super().__init__(); self.attn = nn.Linear(d, 1)
        def forward(self, x):
            w = F.softmax(self.attn(x).squeeze(-1), dim=-1)
            return (x * w.unsqueeze(-1)).sum(dim=1)

    class HateBertBiLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.bert = AutoModel.from_config(AutoConfig.from_pretrained(src))  # weights come from the .pt
            self.bilstm = nn.LSTM(768, 256, num_layers=2, batch_first=True, bidirectional=True, dropout=0.3)
            self.attn_pool = AttentionPool(512)
            self.shared_proj = nn.Sequential(nn.Linear(512, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.3))
            self.explicit_head = nn.Sequential(nn.Linear(512, 256), nn.GELU(), nn.Dropout(0.3), nn.Linear(256, 6))
            self.implicit_head = nn.Sequential(nn.Linear(512, 128), nn.GELU(), nn.Dropout(0.3), nn.Linear(128, 1))
        def forward(self, input_ids, attention_mask, **kw):
            h = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            s = self.shared_proj(self.attn_pool(self.bilstm(h)[0]))
            return self.explicit_head(s), self.implicit_head(s).squeeze(-1)

    m = HateBertBiLSTM()
    sd = torch.load(CKPT, map_location="cpu")
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    res = m.load_state_dict(sd, strict=False)
    missing = [k for k in res.missing_keys if "position_ids" not in k]
    if missing:
        raise RuntimeError(f"Checkpoint does not match the model. Missing keys: {missing[:5]}")
    model = m.eval()

def probs_batch(texts, ticket=None):
    """Returns array (n, 7): 6 explicit + implicit probabilities.
    If a ticket is given and a newer request arrives, raises Cancelled before the next batch."""
    if MOCK:
        out = []
        for t in texts:
            bad = len(re.findall(r"stupid|idiot|hate|kill|fail|worthless|trash", t.lower()))
            p = min(0.95, 0.05 + 0.3 * bad)
            out.append([p, p * 0.3, p * 0.6, p * 0.4, p, p * 0.5, 0.1 + p * 0.3])
        if ticket is not None and is_stale(ticket):
            raise Cancelled()
        return np.array(out)
    import torch
    out = []
    for start in range(0, len(texts), BATCH):
        if ticket is not None and is_stale(ticket):
            raise Cancelled()
        
        enc = tokenizer(texts[start:start + BATCH], max_length=MAX_LEN, padding="max_length",
                        truncation=True, return_tensors="pt")
        with MODEL_LOCK, torch.inference_mode():   # lock is held for one batch only
            e, i = model(enc["input_ids"], enc["attention_mask"])
        out.append(np.concatenate([torch.sigmoid(e).numpy(), torch.sigmoid(i).numpy()[:, None]], axis=1))
    return np.concatenate(out)

def pick_label(p, flagged):
    """Choose the primary explanation for backward-compatible clients."""
    pool = [LABELS.index(l) for l in flagged] or range(len(LABELS))
    return max(pool, key=lambda i: p[i])


def explain_all_labels(text, ticket, base_probs=None):
    """Explain all seven independent sigmoid outputs using one shared LIME run.

    LIME creates one perturbation neighbourhood and calls predict_all once per
    batch. Each perturbed text is evaluated by the model once, producing all
    seven probabilities. LIME then fits one local surrogate per output.
    """
    from lime.lime_text import LimeTextExplainer

    cache = {}
    if base_probs is not None:
        # Reuse the original comment prediction already computed by /api/analyze.
        cache[text] = np.asarray(base_probs, dtype=float)

    def predict_all(texts):
        texts = list(texts)
        unique = list(dict.fromkeys(t for t in texts if t not in cache))
        if unique:
            rows = probs_batch(unique, ticket)
            for perturbed_text, row in zip(unique, rows):
                cache[perturbed_text] = row
        return np.asarray([cache[t] for t in texts], dtype=float)

    explainer = LimeTextExplainer(class_names=LABELS)
    explanation = explainer.explain_instance(
        text,
        predict_all,
        labels=tuple(range(len(LABELS))),
        num_features=LIME_FEATURES,
        num_samples=LIME_SAMPLES,
    )

    return {
        label: [
            {"word": word, "weight": float(weight)}
            for word, weight in explanation.as_list(label=index)
        ]
        for index, label in enumerate(LABELS)
    }

def severity(flagged):
    if not flagged: return "CLEAN"
    if "threat" in flagged or "severe_toxic" in flagged: return "CRITICAL"
    mx = max(flagged.values())
    return "HIGH" if mx >= 0.75 else "MEDIUM" if mx >= 0.5 else "LOW"

@app.errorhandler(Exception)
def on_error(e):
    if isinstance(e, HTTPException):
        return jsonify(error=e.description), e.code
    app.logger.exception(e)
    return jsonify(error=f"{type(e).__name__}: {e}"), 500

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/info")
def info():
    # A label is "calibrated" when the JSON next to app.py supplied its value.
    saved = glob.glob(os.path.join(glob.escape(_here), "cali*thresholds*.json"))
    keys = set()
    if saved:
        with open(sorted(saved)[0], encoding="utf-8") as f:
            keys = set(json.load(f))
    return jsonify(mock=MOCK, order=LABELS, thresholds=THRESHOLDS,
                   threshold_source={l: "calibrated" if l in keys else "default" for l in LABELS},
                   default_thresholds=DEFAULT_THRESHOLDS, max_len=MAX_LEN,
                   lime={"num_samples": LIME_SAMPLES, "num_features": LIME_FEATURES,
                         "outputs": LABELS, "shared_perturbations": True})

@app.route("/api/research")
def research_data():
    return jsonify(research.load())

@app.route("/results/<name>")
def result_figure(name):
    if name not in {f["file"] for f in research.load()["figures"].values()}:
        abort(404)
    return send_from_directory(research.RESULTS, name)

@app.route("/api/analyze", methods=["POST"])
def analyze():
    ticket = new_ticket()          
    data = request.get_json(force=True, silent=True) or {}
    text = str(data.get("text") or "").strip()
    if not text:
        return jsonify(error="Enter some text first."), 400
    wanted = data.get("label")
    if wanted and wanted not in LABELS:
        return jsonify(error=f"Unknown label: {wanted}"), 400
    try:
        p = probs_batch([text], ticket)[0]
    except Cancelled:
        return jsonify(cancelled=True), 409
    probs = {l: float(v) for l, v in zip(LABELS, p)}
    flagged = {l: v for l, v in probs.items() if v >= THRESHOLDS[l]}
    res = {"probs": probs, "order": LABELS, "thresholds": THRESHOLDS, "flagged": list(flagged),
           "is_toxic": bool(flagged), "severity": severity(flagged)}
    if data.get("explain"):
        try:
            all_explanations = explain_all_labels(text, ticket, base_probs=p)
            primary_index = LABELS.index(wanted) if wanted else pick_label(p, flagged)
            primary_label = LABELS[primary_index]

            res["lime_by_label"] = all_explanations
            res["lime_label"] = primary_label
            res["lime"] = all_explanations[primary_label]
            res["lime_samples"] = LIME_SAMPLES
            res["lime_shared_perturbations"] = True
        except Cancelled:
            return jsonify(cancelled=True), 409
        except ImportError:
            res["lime_error"] = "LIME is not installed. Run: pip install lime"
        except Exception as e:
            res["lime_error"] = f"Explanation failed: {e}"
    return jsonify(res)

if __name__ == "__main__":
    if not MOCK:
        load_model()
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
