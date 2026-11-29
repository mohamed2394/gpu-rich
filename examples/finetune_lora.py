# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch", "transformers>=4.44", "datasets>=2.20", "peft>=0.12",
#   "torchao>=0.16.0",  # Kaggle's image ships torchao 0.10, which its own peft refuses
# ]
#
# [tool.gpu-rich]
# gpu = "T4"
# max_hours = 0.5
# outputs = ["outputs"]
# ///
"""Fine-tune a small text classifier with LoRA. It fits a free 16 GB T4 with a lot of room.

    gpu-rich run examples/finetune_lora.py

The run brings back outputs/metrics.json and the LoRA adapter in outputs/adapter/.
Environment knobs: MODEL, N_TRAIN, N_EVAL, EPOCHS, BATCH.
"""
import json
import os
import time

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = os.environ.get("MODEL", "distilbert-base-uncased")
N_TRAIN = int(os.environ.get("N_TRAIN", "4000"))
N_EVAL = int(os.environ.get("N_EVAL", "872"))
EPOCHS = int(os.environ.get("EPOCHS", "1"))
BATCH = int(os.environ.get("BATCH", "32"))

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"device={device}", torch.cuda.get_device_name(0) if device == "cuda" else "", flush=True)

data = load_dataset("nyu-mll/glue", "sst2")
train = data["train"].shuffle(seed=0).select(range(min(N_TRAIN, len(data["train"]))))
evald = data["validation"].select(range(min(N_EVAL, len(data["validation"]))))

tok = AutoTokenizer.from_pretrained(MODEL)


def collate(rows):
    enc = tok([r["sentence"] for r in rows], truncation=True, max_length=64, padding=True, return_tensors="pt")
    enc["labels"] = torch.tensor([r["label"] for r in rows])
    return enc


train_dl = DataLoader(train, batch_size=BATCH, shuffle=True, collate_fn=collate)
eval_dl = DataLoader(evald, batch_size=64, collate_fn=collate)

model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2)
model = get_peft_model(model, LoraConfig(task_type="SEQ_CLS", r=8, lora_alpha=16, lora_dropout=0.05,
                                         target_modules=["q_lin", "v_lin"]))
model.print_trainable_parameters()
model.to(device)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-4)

start, step, total = time.time(), 0, EPOCHS * len(train_dl)
for epoch in range(EPOCHS):
    model.train()
    for batch in train_dl:
        batch = {k: v.to(device) for k, v in batch.items()}
        loss = model(**batch).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
        step += 1
        if step % 10 == 0 or step == total:
            print(f"step {step}/{total} loss={loss.item():.4f}", flush=True)

model.eval()
correct = seen = 0
with torch.no_grad():
    for batch in eval_dl:
        batch = {k: v.to(device) for k, v in batch.items()}
        pred = model(**batch).logits.argmax(-1)
        correct += (pred == batch["labels"]).sum().item()
        seen += len(pred)

metrics = {
    "model": MODEL, "accuracy": round(correct / seen, 4), "train_examples": len(train), "eval_examples": seen,
    "epochs": EPOCHS, "train_seconds": round(time.time() - start, 1), "device": device,
    "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device == "cuda" else None,
}
os.makedirs("outputs", exist_ok=True)
model.save_pretrained("outputs/adapter")
with open("outputs/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print("metrics", json.dumps(metrics), flush=True)
