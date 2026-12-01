"""Generates train_colab.ipynb (keeps the notebook diffable as code)."""
import json
from pathlib import Path

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n")})


md("""
# Test-Theater Detector: fine-tune, evaluate, export GGUF, publish

Runs on a free Colab **T4** (Runtime → Change runtime type → T4 GPU). About 45–60 minutes end to end for Qwen3-0.6B.

1. Zero-shot baseline (untuned base model)
2. LoRA fine-tune on mutation-labeled tests
3. Evaluate on held-out functions **and** held-out theater families
4. Merge → push model + GGUF + dataset to the Hugging Face Hub

Add your Hugging Face **write** token as a Colab secret named `HF_TOKEN` (key icon in the left bar).
""")

code("""
#@title Config
HF_USER = "ashishjsharda"            #@param {type:"string"}
BASE_MODEL = "unsloth/Qwen3-0.6B"    #@param ["unsloth/Qwen3-0.6B", "unsloth/Qwen3-1.7B"]
REPO_URL = "https://github.com/ashishjsharda/test-theater"  #@param {type:"string"}
EPOCHS = 2                           #@param {type:"number"}
MAX_TRAIN = 6000                     #@param {type:"number"}
PUSH = True                          #@param {type:"boolean"}

size = BASE_MODEL.split("-")[-1].lower()
MODEL_REPO = f"{HF_USER}/test-theater-qwen3-{size}"
GGUF_REPO = f"{HF_USER}/test-theater-qwen3-{size}-GGUF"
DATA_REPO = f"{HF_USER}/test-theater-mutation-labeled"
print(MODEL_REPO, GGUF_REPO, DATA_REPO)
""")

code("""
%%capture
!pip install -q unsloth
!pip install -q scikit-learn
""")

code("""
import os, sys, json, subprocess
if not os.path.exists("test-theater"):
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, "test-theater"], check=True)
os.chdir("test-theater")
sys.path.insert(0, os.getcwd())
from testtheater.prompt import SYSTEM, messages, parse
from google.colab import userdata
from huggingface_hub import login
login(token=userdata.get("HF_TOKEN"))

def load(split):
    return [json.loads(l) for l in open(f"data/{split}.jsonl")]
train, val, test = load("train"), load("val"), load("test")
print(len(train), len(val), len(test))
""")

md("## Shared helpers: prompt formatting, p(hollow) scoring, reason generation")

code("""
import torch, math, random
from unsloth import FastLanguageModel

MAX_SEQ = 1536

def prompt_text(tok, row):
    msgs = row["messages"][:2]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)

def first_token_ids(tok):
    h = tok.encode(" hollow", add_special_tokens=False)[0]
    m = tok.encode(" meaningful", add_special_tokens=False)[0]
    assert h != m
    return h, m

@torch.no_grad()
def predict(model, tok, rows, batch=16, gen_reason=True, max_new=48):
    FastLanguageModel.for_inference(model)
    tok.padding_side = "left"
    h_id, m_id = first_token_ids(tok)
    out = []
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        texts = [prompt_text(tok, r) + "verdict:" for r in chunk]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True,
                  max_length=MAX_SEQ).to("cuda")
        logits = model(**enc).logits[:, -1, :].float()
        pair = torch.stack([logits[:, h_id], logits[:, m_id]], dim=1).softmax(-1)[:, 0].tolist()
        reasons = [""] * len(chunk)
        if gen_reason:
            g = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                               pad_token_id=tok.pad_token_id)
            reasons = tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for p_h, rtext in zip(pair, reasons):
            _, reason = parse("verdict:" + rtext)
            out.append({"verdict": "hollow" if p_h >= 0.5 else "meaningful",
                        "p_hollow": p_h, "reason": reason, "raw": rtext.strip()[:300]})
        if i % (batch * 20) == 0:
            print(f"  {i}/{len(rows)}")
    return out

def save_preds(name, preds):
    os.makedirs("results/preds", exist_ok=True)
    with open(f"results/preds/{name}.jsonl", "w") as f:
        for p in preds:
            f.write(json.dumps(p) + "\\n")
""")

md("## 1. Zero-shot baseline: the same base model, no fine-tuning")

code("""
model, tok = FastLanguageModel.from_pretrained(BASE_MODEL, max_seq_length=MAX_SEQ,
                                               load_in_4bit=False, dtype=None)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
# the CLI builds its prompt by hand for llama.cpp; make sure it matches the tokenizer's template
from testtheater.cli import chatml_prompt
r0 = test[0]
u = r0["messages"][1]["content"]
fc = "\\n".join(l.split("| ", 1)[1] for l in u.split("```python\\n")[1].split("\\n```")[0].split("\\n"))
tc = u.split("Test:\\n```python\\n")[1].rsplit("\\n```", 1)[0]
assert chatml_prompt(fc, tc) == prompt_text(tok, r0) + "verdict:", "CLI prompt drifted from chat template"
print("CLI prompt matches the Qwen3 chat template")

zs = predict(model, tok, test, gen_reason=True)
save_preds(f"zeroshot_qwen3-{size}", zs)
print(sum(p["verdict"] == r["label"] for p, r in zip(zs, test)) / len(test))
del model; torch.cuda.empty_cache()
""")

md("## 2. LoRA fine-tune (loss on the answer only)")

code("""
from datasets import Dataset
from trl import SFTTrainer, SFTConfig
from unsloth.chat_templates import train_on_responses_only

model, tok = FastLanguageModel.from_pretrained(BASE_MODEL, max_seq_length=MAX_SEQ,
                                               load_in_4bit=False, dtype=None)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = FastLanguageModel.get_peft_model(
    model, r=16, lora_alpha=32, lora_dropout=0.0, bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth", random_state=0)

random.seed(0)
rows = train[:]
random.shuffle(rows)
rows = rows[:MAX_TRAIN]
def to_text(r):
    return prompt_text(tok, r) + r["messages"][2]["content"] + tok.eos_token
ds = Dataset.from_list([{"text": to_text(r)} for r in rows])
vds = Dataset.from_list([{"text": to_text(r)} for r in val[:400]])
print(ds[0]["text"][-400:])

trainer = SFTTrainer(
    model=model, tokenizer=tok, train_dataset=ds, eval_dataset=vds,
    args=SFTConfig(dataset_text_field="text", max_seq_length=MAX_SEQ,
                   per_device_train_batch_size=4, gradient_accumulation_steps=4,
                   num_train_epochs=EPOCHS, learning_rate=2e-4, lr_scheduler_type="cosine",
                   warmup_ratio=0.03, logging_steps=10, eval_strategy="steps", eval_steps=50,
                   per_device_eval_batch_size=8, optim="adamw_8bit", weight_decay=0.01,
                   seed=0, output_dir="outputs", report_to="none", save_strategy="no"))
trainer = train_on_responses_only(
    trainer, instruction_part="<|im_start|>user\\n",
    response_part="<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n")
stats = trainer.train()
print(stats)
""")

md("## 3. Evaluate the fine-tuned model and build the results table")

code("""
ft = predict(model, tok, test, gen_reason=True)
save_preds(f"finetuned_qwen3-{size}", ft)
!python -m theater_data.evaluate report results/preds/*.jsonl
""")

code("""
# a few examples to eyeball
for r, p in list(zip(test, ft))[:6]:
    print("-" * 80)
    print(r["messages"][1]["content"].split("Test:")[1][:400])
    print("LABEL:", r["label"], "| PRED:", p["verdict"], f"p={p['p_hollow']:.2f}", "|", p["reason"])
""")

md("## 4. Publish: merged model, GGUF, dataset")

code("""
from huggingface_hub import HfApi
api = HfApi()
card = open("MODEL_CARD.md").read().replace("{{HF_USER}}", HF_USER).replace("{{SIZE}}", size)
card = card.replace("{{RESULTS}}", open("results/RESULTS.md").read())
open("results/README_model.md", "w").write(card)

if PUSH:
    model.push_to_hub_merged(MODEL_REPO, tok, save_method="merged_16bit")
    api.upload_file(path_or_fileobj="results/README_model.md", path_in_repo="README.md",
                    repo_id=MODEL_REPO)
    api.upload_folder(folder_path="results", path_in_repo="results", repo_id=MODEL_REPO,
                      allow_patterns=["*.md", "*.json", "preds/*.jsonl"])
""")

code("""
if PUSH:
    model.push_to_hub_gguf(GGUF_REPO, tok, quantization_method=["q8_0", "q4_k_m"])
    api.upload_file(path_or_fileobj="results/README_model.md", path_in_repo="README.md",
                    repo_id=GGUF_REPO)
""")

code("""
if PUSH:
    from datasets import DatasetDict, load_dataset
    dd = load_dataset("json", data_files={s: f"data/{s}.jsonl" for s in ["train", "val", "test"]})
    dd.push_to_hub(DATA_REPO)
    api.upload_file(path_or_fileobj="data/labeled.jsonl", path_in_repo="raw/labeled.jsonl",
                    repo_id=DATA_REPO, repo_type="dataset")
    dcard = open("DATASET_CARD.md").read().replace("{{HF_USER}}", HF_USER)
    api.upload_file(path_or_fileobj=dcard.encode(), path_in_repo="README.md",
                    repo_id=DATA_REPO, repo_type="dataset")
    print("https://huggingface.co/" + MODEL_REPO)
    print("https://huggingface.co/" + GGUF_REPO)
    print("https://huggingface.co/datasets/" + DATA_REPO)
""")

md("""
Download `results/RESULTS.md` and `results/metrics.json` (Files panel) and commit them to the GitHub repo so the README numbers match the model card.
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"},
                                   "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
Path(__file__).with_name("train_colab.ipynb").write_text(json.dumps(nb, indent=1))
print("wrote train_colab.ipynb with", len(cells), "cells")
