"""Builds notebooks/finetune_colab.ipynb from the cells below (run: python notebooks/make_notebook.py).
Keeping the cells here lets the same code be smoke-tested locally with a tiny model."""
import json, os

MD_INTRO = """# Fine-tuning encoders for maintenance-log normalisation

Reads breakdown records (fault, cause, fix) and trains encoders for five tasks:

| Task | Input | Predicts | Split |
|---|---|---|---|
| `mode` | fault + cause + fix | failure mode | stratified 70/30, seed 13 |
| `cause` | fault + cause + fix | cause | stratified 70/30, seed 13 |
| `cause_known` | full text, or fault only | cause, records with a fault field and a stated cause | `cause` split |
| `component` | full text, or fault only | component, records with a fault field | stratified 70/30, seed 13 |
| `downtime` | fault only | repair time: <1h, 1-3h, >3h (all 11.5k events) | by date: train before Feb 2026, test after |

Variants: `ft` fine-tune on full text; `silver+ft` first train on keyword-rule labels; `dapt+ft` first continue
masked-language-model pre-training on the unlabelled log texts; `fault_only` fine-tune on the fault field alone
(what a technician knows when the machine stops). A `+cw` suffix (e.g. `ft+cw`, `fault_only+cw`) weights the loss by
balanced class weights, as the TF-IDF baseline does, so rare classes are not ignored.

The splits and text match the local benchmark, so `pipeline/07_compare.py` puts these runs next to the CPU baselines.

**Before you start**
1. *Runtime → Change runtime type → T4 GPU* (free tier is enough).
2. On your laptop run `python pipeline/06_export_colab.py`; it writes `data/colab_bundle.csv`
   (anonymised text only: no dates, machine numbers or names).
3. *Runtime → Run all*, and pick `colab_bundle.csv` when the upload button appears.

The default plan in cell 3 takes about 40 minutes; keep the tab open so the session doesn't idle out.
Results are saved after every run. At the end two files download: `finetune_results_<RUN_NAME>.csv`
and `finetune_predictions_<RUN_NAME>.csv`. Put them in `polo/results/`."""

CELL_SETUP = """# 1. GPU check and install
import torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available()
      else "NONE - set Runtime > Change runtime type > T4 GPU, then run again")
!pip -q install -U "transformers>=4.40" sentencepiece protobuf   # some tokenizers need both"""

CELL_DATA = """# 2. Upload the bundle
import os
import pandas as pd
if not os.path.exists("colab_bundle.csv"):
    from google.colab import files
    files.upload()   # choose data/colab_bundle.csv from the polo folder
B = pd.read_csv("colab_bundle.csv")
G = B[B["set"] == "gold"].copy()
S = B[B["set"] == "silver"].copy()
DT = B[B["set"] == "downtime"].copy()
G["no_fault"] = G["no_fault"].astype(str).str.lower().eq("true")
G["has_fault"] = G["text_fault"].notna()
print(f"{len(G)} labelled records, {len(S)} silver texts, {len(DT)} downtime events")
print("mode split:", G["split_mode"].value_counts().to_dict(), "| downtime split:", DT["split_time"].value_counts().to_dict())"""

CELL_CONFIG = """# 3. Settings and run plan
RUN_NAME = "taxv1_cw"                       # names the two output files
SEEDS = [13, 14, 15]                        # report mean and spread over seeds
EPOCHS, BS, MAXLEN = 6, 16, 96              # median record is 42 tokens; 11% exceed 64
SILVER_EPOCHS = 2                           # keyword-rule pre-training epochs
DAPT_EPOCHS = 3                             # masked-LM epochs on unlabelled log text
DOWNTIME_EPOCHS = 3                         # 8.7k training events, so fewer passes

# (model id, learning rate, fp16 mixed precision, task, variants)
# 14 Dec, taxonomy v1: 3 new causes and 7 new components, and cause/component now share the
# failure-mode test set. Failure-mode and repair-time results are unchanged (same split, same labels),
# so the taxv1 run redid only the cause and component tasks (results/finetune_*_extended.csv has the rest).
# 15 Dec: without class weights the encoder missed rare components (0.665 vs TF-IDF 0.848 macro-F1) and,
# from the fault field alone, collapsed to the commonest causes. This run repeats those with balanced
# class weights (+cw); the unweighted runs are in results/finetune_*_taxv1.csv.
# A run that fails is logged and skipped, so one bad model does not stop the plan.
PLAN = [
    ("Davlan/afro-xlmr-small",      5e-5, True,  "cause",       ["ft+cw"]),
    ("Davlan/afro-xlmr-small",      5e-5, True,  "cause_known", ["ft+cw", "fault_only+cw"]),
    ("Davlan/afro-xlmr-small",      5e-5, True,  "component",   ["ft+cw", "fault_only+cw"]),
    # repair time: the 15 Dec data repair added 1,560 March/April 2025 events to training, so rerun it
    ("Davlan/afro-xlmr-small",      5e-5, True,  "downtime",    ["fault_only", "fault_only+cw"]),
]
CLIP = {}                                   # max gradient norm per model id; models not listed train unclipped"""

CELL_FUNCS = """# 4. Data and training helpers
import time
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification, AutoModelForMaskedLM,
                          DataCollatorForLanguageModeling, get_linear_schedule_with_warmup)
from sklearn.metrics import accuracy_score, f1_score

dev = "cuda" if torch.cuda.is_available() else "cpu"
on_gpu = dev == "cuda"

NO_REASON = ["NOT_STATED", "UNKNOWN_REFERRED", "PART_FAULT"]   # cause_known: a cause that gives a reason
def task_data(task):
    # returns (train rows, test rows, label column)
    if task == "downtime":
        df, split, label = DT, "split_time", "downtime"
    elif task == "mode":
        df, split, label = G, "split_mode", "mode"
    elif task == "cause":
        df, split, label = G, "split_cause", "cause"
    elif task == "cause_known":   # a stated cause and a fault field, so fault-only input is meaningful
        df, split, label = G[G["has_fault"] & ~G["cause"].isin(NO_REASON)], "split_cause", "cause"
    elif task == "component":
        df, split, label = G[G["has_fault"] & G["component"].notna()], "split_component", "component"
    else:
        raise ValueError(task)
    return df[df[split] == "train"], df[df[split] == "test"], label

def encode(tok, texts):
    e = tok(list(texts), truncation=True, max_length=MAXLEN, padding="max_length", return_tensors="pt")
    return e["input_ids"], e["attention_mask"]

def run_epochs(model, dl, epochs, lr, fp16, step_fn, clip=None):
    use_amp = fp16 and on_gpu
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * len(dl)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler(dev, enabled=use_amp)
    model.train()
    for ep in range(epochs):
        t0, tot = time.time(), 0.0
        for i, batch in enumerate(dl):
            with torch.autocast(device_type=dev, dtype=torch.float16, enabled=use_amp):
                loss = step_fn(batch)
            if not torch.isfinite(loss):
                raise RuntimeError(f"loss is NaN/inf at epoch {ep + 1}, step {i + 1}"
                                   + (" (first step: the model weights loaded badly)" if ep == 0 and i == 0 else
                                      " (training diverged: lower the learning rate)"))
            opt.zero_grad()
            scaler.scale(loss).backward()
            if clip:
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(opt); scaler.update(); sch.step()
            tot += loss.item()
        print(f"    epoch {ep + 1}/{epochs}  loss {tot / len(dl):.3f}  ({time.time() - t0:.0f}s)")

def train(model, tok, texts, labels, epochs, lr, seed, fp16, clip=None, class_weights=False):
    ids, am = encode(tok, texts)
    dl = DataLoader(TensorDataset(ids, am, torch.tensor(labels)), batch_size=BS, shuffle=True,
                    generator=torch.Generator().manual_seed(seed))
    loss_fn = None
    if class_weights:  # balanced: n / (k * count), as sklearn's class_weight="balanced"
        k = model.config.num_labels
        cnt = np.bincount(np.asarray(labels), minlength=k).astype(float)
        w = np.where(cnt > 0, len(labels) / (k * np.maximum(cnt, 1)), 0.0)
        loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=dev))
    def step(b):
        a, m, y = (t.to(dev) for t in b)
        if loss_fn is None:
            return model(input_ids=a, attention_mask=m, labels=y).loss
        return loss_fn(model(input_ids=a, attention_mask=m).logits.float(), y)
    run_epochs(model, dl, epochs, lr, fp16, step, clip)

def check_weights(model, model_id):
    bad = [n for n, p in model.named_parameters() if not torch.isfinite(p).all()]
    if bad:
        raise RuntimeError(f"{model_id} loaded with non-finite weights in {bad[:5]}: "
                           "try pinning transformers<5 in cell 1")

@torch.no_grad()
def predict(model, tok, texts, fp16):
    use_amp = fp16 and on_gpu
    model.eval()
    ids, am = encode(tok, texts)
    out = []
    for s in range(0, len(ids), 64):
        with torch.autocast(device_type=dev, dtype=torch.float16, enabled=use_amp):
            out.append(model(input_ids=ids[s:s + 64].to(dev), attention_mask=am[s:s + 64].to(dev)).logits.argmax(-1).cpu())
    return torch.cat(out).numpy()

def dapt(model_id, lr, fp16):
    # continue masked-LM pre-training on unlabelled log text; every gold test text is held out
    out_dir = "dapt_" + model_id.split("/")[-1]
    if os.path.exists(out_dir):
        return out_dir
    test_texts = set(G.loc[(G[["split_mode", "split_cause", "split_component"]] == "test").any(axis=1), "text"])
    texts = sorted((set(S["text"]) | set(G["text"])) - test_texts)
    print(f"  domain pre-training {model_id} on {len(texts)} texts")
    tok = AutoTokenizer.from_pretrained(model_id)
    mlm = AutoModelForMaskedLM.from_pretrained(model_id).to(dev)
    enc = tok(texts, truncation=True, max_length=MAXLEN)
    feats = [{"input_ids": i, "attention_mask": m} for i, m in zip(enc["input_ids"], enc["attention_mask"])]
    coll = DataCollatorForLanguageModeling(tok, mlm_probability=0.15)
    torch.manual_seed(13)
    dl = DataLoader(feats, batch_size=32, shuffle=True, collate_fn=coll, generator=torch.Generator().manual_seed(13))
    def step(b):
        return mlm(**{k: v.to(dev) for k, v in b.items()}).loss
    run_epochs(mlm, dl, DAPT_EPOCHS, lr, fp16, step)
    mlm.save_pretrained(out_dir); tok.save_pretrained(out_dir)
    del mlm
    if on_gpu: torch.cuda.empty_cache()
    return out_dir"""

CELL_RUN = """# 5. Run the plan (results are saved after every run)
rows, preds, failures = [], {}, []
def save():
    pd.DataFrame(rows).to_csv(f"finetune_results_{RUN_NAME}.csv", index=False)
    pd.DataFrame(preds).rename_axis("item").to_csv(f"finetune_predictions_{RUN_NAME}.csv")

for model_id, lr, fp16, task, variants in PLAN:
    tok = AutoTokenizer.from_pretrained(model_id)
    tr, te, label = task_data(task)
    classes = sorted(tr[label].unique())
    idx = {c: i for i, c in enumerate(classes)}
    for var in variants:
        cw = var.endswith("+cw")                       # balanced class weights in the task loss
        base_var = var[:-3] if cw else var
        col = "text_fault" if base_var == "fault_only" or task == "downtime" else "text"
        try:
            init = dapt(model_id, lr, fp16) if base_var == "dapt+ft" else model_id
        except RuntimeError as e:
            print("    FAILED domain pre-training:", e)
            failures.append(dict(run=f"{model_id}|dapt", error=str(e)))
            continue
        epochs = DOWNTIME_EPOCHS if task == "downtime" else EPOCHS
        clip = CLIP.get(model_id)
        for seed in SEEDS:
            name = f"{model_id.split('/')[-1]}|{task}|{var}|{seed}"
            print(f"{name}   (train {len(tr)}, test {len(te)})")
            torch.manual_seed(seed)
            model = AutoModelForSequenceClassification.from_pretrained(init, num_labels=len(classes)).to(dev)
            t0 = time.time()
            try:
                check_weights(model, model_id)
                if base_var == "silver+ft":
                    s = S[S["mode"].isin(classes)]
                    train(model, tok, s["text"], [idx[v] for v in s["mode"]], SILVER_EPOCHS, lr, seed, fp16, clip)
                train(model, tok, tr[col], [idx[v] for v in tr[label]], epochs, lr, seed, fp16, clip, class_weights=cw)
            except RuntimeError as e:
                print("    FAILED:", e)
                failures.append(dict(run=name, error=str(e)))
                del model
                if on_gpu: torch.cuda.empty_cache()
                continue
            p = np.array(classes)[predict(model, tok, te[col], fp16)]
            y = te[label].values
            nf = te["no_fault"].values.astype(bool) if task in ("mode", "cause") else np.zeros(len(te), bool)
            rows.append(dict(model=model_id.split("/")[-1], task=task, variant=var, seed=seed, n=len(te),
                             acc=accuracy_score(y, p),
                             macro_f1=f1_score(y, p, average="macro", zero_division=0),
                             no_fault_acc=accuracy_score(y[nf], p[nf]) if nf.sum() else np.nan,
                             no_fault_n=int(nf.sum()), minutes=(time.time() - t0) / 60))
            preds[name] = pd.Series(p, index=te["item"].values)
            print("    ->", {k: round(rows[-1][k], 3) for k in ("acc", "macro_f1", "no_fault_acc")})
            save()
            del model
            if on_gpu: torch.cuda.empty_cache()
R = pd.DataFrame(rows)
if failures:
    print("\\nFailed runs (paste these to Claude):"); print(pd.DataFrame(failures).to_string(index=False))"""

CELL_SAVE = """# 6. Summary and download
summary = R.groupby(["model", "task", "variant"])[["macro_f1", "acc", "no_fault_acc", "minutes"]].agg(["mean", "std"]).round(3)
print(summary.to_string())
save()
res_f, pred_f = f"finetune_results_{RUN_NAME}.csv", f"finetune_predictions_{RUN_NAME}.csv"
try:
    from google.colab import files
    files.download(res_f); files.download(pred_f)
except ImportError:
    print("saved", res_f, "and", pred_f)"""

MD_END = """Done. Copy the two downloaded CSVs into `polo/results/`, then run `python pipeline/07_compare.py`.

If the session disconnects part-way, the files saved so far are in the Files pane on the left; download them,
remove the finished lines from `PLAN` and run again with a new `RUN_NAME`.

When human labels replace the LLM labels, re-export with
`python pipeline/06_export_colab.py --labels labeling/labels.csv`, add the AfroXLMR lines back to `PLAN`,
set `RUN_NAME = "human"`, and run this notebook again."""

CELLS = [("md", MD_INTRO), ("code", CELL_SETUP), ("code", CELL_DATA), ("code", CELL_CONFIG),
         ("code", CELL_FUNCS), ("code", CELL_RUN), ("code", CELL_SAVE), ("md", MD_END)]

def build(path):
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                       "kernelspec": {"name": "python3", "display_name": "Python 3"},
                       "language_info": {"name": "python"}},
          "cells": []}
    for i, (kind, src) in enumerate(CELLS):
        lines = [l + "\n" for l in src.split("\n")]; lines[-1] = lines[-1].rstrip("\n")
        c = {"cell_type": "markdown" if kind == "md" else "code", "id": f"c{i}", "metadata": {}, "source": lines}
        if kind == "code": c.update(execution_count=None, outputs=[])
        nb["cells"].append(c)
    json.dump(nb, open(path, "w", encoding="utf-8"), indent=1)

if __name__ == "__main__":
    build(os.path.join(os.path.dirname(os.path.abspath(__file__)), "finetune_colab.ipynb"))
    print("wrote notebooks/finetune_colab.ipynb")
