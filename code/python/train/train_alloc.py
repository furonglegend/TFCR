"""Budget-matched LoRA training with update, preserve and allocation modules.

The objective is

    L = CE_all + lambda_u * CE_changed + lambda_p * CE_unchanged

where CE_changed sums only over trace rows that the solver certifies as
changed by the edit and CE_unchanged sums only over the aligned rows that
stay identical (plus optional invariant rows).  With both lambdas at zero
this is exactly the flat supervised baseline, so every arm is a strict
special case of the same code path.

Budgets are matched two ways: --budget-target-tokens sets the number of
supervised target tokens, otherwise the epoch count applies directly.  The
difficulty curriculum restricts, in epoch e of S stages, the roots whose
difficulty rank is below ceil(e/S) of the ranking.  """
import argparse
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, PeftModel, get_peft_model

BASE = "/home/fr/scaler-aij/research_next_20261201_staging/models/Qwen2.5-7B-Instruct"


def load_records(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


class AllocDataset(Dataset):
    def __init__(self, records, tokenizer, max_length, lam_u, lam_p):
        self.items = []
        self.lam_u, self.lam_p = lam_u, lam_p
        for rec in records:
            prompt = tokenizer.apply_chat_template(rec["messages"], tokenize=False,
                                                   add_generation_prompt=True)
            self.items.append((prompt, rec["target_text"],
                               set(rec.get("changed_state_mask") or []),
                               set(rec.get("invariant_rows") or []),
                               rec["view_type"], rec.get("difficulty", 0), rec["root_id"]))
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.items)

    def _spans(self, target, rows):
        spans, pos = [], 0
        work = json.loads(target)["work"]
        for i, row in enumerate(work):
            text = json.dumps(row, separators=(",", ":"))
            j = target.find(text, pos)
            if j < 0:
                continue
            spans.append((i, j, j + len(text)))
            pos = j + len(text)
        return [(a, b) for i, a, b in spans if i in rows]

    def __getitem__(self, i):
        prompt, target, changed, invariant, vtype, diff, root = self.items[i]
        p_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        enc = self.tokenizer(target, add_special_tokens=False, return_offsets_mapping=True)
        t_ids = enc["input_ids"] + [self.tokenizer.eos_token_id]
        weights = [1.0] * len(t_ids)
        work_rows = set(range(len(json.loads(target)["work"])))
        upd, pre = changed & work_rows, (work_rows - changed) | (invariant & work_rows)
        if self.lam_u:
            for a, b in self._spans(target, upd):
                for ti, (s, e) in enumerate(enc["offset_mapping"]):
                    if e > a and s < b:
                        weights[ti] += self.lam_u
        if self.lam_p:
            for a, b in self._spans(target, pre):
                for ti, (s, e) in enumerate(enc["offset_mapping"]):
                    if e > a and s < b:
                        weights[ti] += self.lam_p
        ids = (p_ids + t_ids)[:self.max_length]
        labels = ([-100] * len(p_ids) + t_ids)[:self.max_length]
        weights = ([0.0] * len(p_ids) + weights)[:self.max_length]
        ntok = min(len(t_ids), max(0, self.max_length - len(p_ids)))
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(labels),
                "weights": torch.tensor(weights), "ntok": torch.tensor(ntok),
                "attention_mask": torch.tensor([1] * len(ids))}


def collate(batch, pad_id):
    maxlen = max(len(x["input_ids"]) for x in batch)
    input_ids, labels, mask, weights, ntok = [], [], [], [], []
    for x in batch:
        n = len(x["input_ids"])
        input_ids.append(torch.cat([x["input_ids"], torch.full((maxlen - n,), pad_id, dtype=torch.long)]))
        labels.append(torch.cat([x["labels"], torch.full((maxlen - n,), -100, dtype=torch.long)]))
        mask.append(torch.cat([x["attention_mask"], torch.zeros(maxlen - n, dtype=torch.long)]))
        weights.append(torch.cat([x["weights"], torch.zeros(maxlen - n, dtype=torch.float32)]))
        ntok.append(x["ntok"])
    return {"input_ids": torch.stack(input_ids), "labels": torch.stack(labels),
            "attention_mask": torch.stack(mask), "weights": torch.stack(weights),
            "ntok": torch.stack(ntok)}


def weighted_loss(model, batch):
    out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    logits = out.logits[:, :-1].float()
    targets = batch["labels"][:, 1:]
    w = batch["weights"][:, 1:]
    valid = targets != -100
    ce = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none").reshape(targets.shape)
    w = w * valid
    return (ce * w).sum() / w.sum().clamp_min(1.0)


def build_curriculum(records, stages):
    diffs = sorted({r.get("difficulty", 0) for r in records})
    rank = {d: i for i, d in enumerate(diffs)}
    return diffs, rank


def subset_epoch(records, epoch, stages, diffs, rank):
    if stages <= 1:
        return records
    ceiling = math.ceil((epoch + 1) / stages * len(diffs))
    return [r for r in records if rank[r.get("difficulty", 0)] < ceiling]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="", help="empty starts a fresh LoRA")
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--max-length", type=int, default=1536)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--lambda-update", type=float, default=0.0)
    ap.add_argument("--lambda-preserve", type=float, default=0.0)
    ap.add_argument("--budget-target-tokens", type=int, default=0)
    ap.add_argument("--curriculum", choices=["none", "difficulty"], default="none")
    ap.add_argument("--curriculum-stages", type=int, default=3)
    ap.add_argument("--random-model", action="store_true", help="tiny random LM for smoke tests")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    tok_path = BASE if not args.random_model else os.path.join(args.out, "_tok")
    if args.random_model and not os.path.exists(tok_path):
        os.makedirs(tok_path, exist_ok=True)
        from tokenizers import Tokenizer, models, trainers, pre_tokenizers  # noqa
        tk = Tokenizer(models.BPE())
        tk.pre_tokenizer = pre_tokenizers.Whitespace()
        tk.train_from_iterator(["hello world example instance answer work"] * 8,
                               trainers.BpeTrainer(vocab_size=64, special_tokens=["<eos>"]))
        tk.save(os.path.join(tok_path, "tokenizer.json"))
    tokenizer = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if args.random_model:
        from transformers import GPT2Config  # noqa
        cfg = GPT2Config(vocab_size=len(tokenizer), n_layer=args.layers, n_embd=args.hidden,
                         n_head=2, n_positions=max(256, args.max_length))
        model = AutoModelForCausalLM.from_config(cfg)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            BASE, torch_dtype=torch.bfloat16, device_map="cuda:0",
            attn_implementation="sdpa", trust_remote_code=True)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=True)
    else:
        lcfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none",
                          task_type="CAUSAL_LM",
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                          "gate_proj", "up_proj", "down_proj"])
        model = get_peft_model(model, lcfg)
    if torch.cuda.is_available() and not args.random_model:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model.train()

    records = load_records(args.pool)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"pool={args.pool} records={len(records)} trainable={sum(p.numel() for p in trainable)}",
          flush=True)

    total_target_tokens = 0
    if args.budget_target_tokens:
        for r in records[: min(len(records), 400)]:
            total_target_tokens += len(tokenizer(r["target_text"], add_special_tokens=False)["input_ids"])
        total_target_tokens = int(total_target_tokens * len(records) / min(len(records), 400))
    ds_all = AllocDataset(records, tokenizer, args.max_length,
                          args.lambda_update, args.lambda_preserve)
    diffs, rank = build_curriculum(records, args.curriculum_stages)

    tag = args.tag or f"seed{args.seed}"
    out_dir = Path(args.out) / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    if total_target_tokens:
        per_epoch = 0
        for it in ds_all.items[: min(len(ds_all), 400)]:
            per_epoch += len(tokenizer(it[1], add_special_tokens=False)["input_ids"])
        per_epoch = per_epoch * len(ds_all) / min(len(ds_all), 400)
        args.epochs = max(0.2, args.budget_target_tokens / max(1.0, per_epoch))
    print(f"epochs={args.epochs:.3f} budget_tokens={total_target_tokens}", flush=True)

    hist = []
    tokens_seen = 0
    step, micro, t0 = 0, 0, time.time()
    n_epochs = (int(math.ceil(args.epochs)) + 3) if args.budget_target_tokens else max(1, math.ceil(args.epochs))
    opt = None
    sched = None
    for epoch in range(n_epochs):
        recs = subset_epoch(records, epoch, args.curriculum_stages if args.curriculum == "difficulty" else 1,
                            diffs, rank)
        random.Random(args.seed + epoch).shuffle(recs)
        ds = AllocDataset(recs, tokenizer, args.max_length, args.lambda_update, args.lambda_preserve)
        dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=0,
                        collate_fn=lambda b: collate(b, tokenizer.pad_token_id))
        steps_per_epoch = max(1, math.ceil(len(dl) / args.accum))
        if opt is None:
            if args.budget_target_tokens:
                avg = max(1.0, total_target_tokens / max(1, len(ds_all)))
                total_steps = max(1, int(args.budget_target_tokens / (avg * args.batch * args.accum)))
            else:
                total_steps = args.max_steps or int(steps_per_epoch * args.epochs)
            opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
            sched = get_cosine_schedule_with_warmup(opt, max(1, total_steps // 20), total_steps)
        hist.append({"epoch": epoch, "records": len(recs), "view_types": dict(Counter(r["view_type"] for r in recs)),
                     "difficulty_ceiling": max((r.get("difficulty", 0) for r in recs), default=0)})
        opt.zero_grad(set_to_none=True)
        stop = False
        for batch in dl:
            tokens_seen += int(batch["ntok"].sum().item())
            if args.budget_target_tokens and tokens_seen > args.budget_target_tokens and step > 0:
                stop = True
                break
            batch = {k: v.to(model.device) for k, v in batch.items() if k != "ntok"}
            loss = weighted_loss(model, batch) / args.accum
            loss.backward()
            micro += 1
            if micro % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 5 == 0:
                    print(f"step {step} loss {loss.item()*args.accum:.4f} elapsed {time.time()-t0:.0f}s",
                          flush=True)
                if step >= (args.max_steps or 10 ** 9):
                    break
        if stop or (args.max_steps and step >= args.max_steps):
            break
    if args.budget_target_tokens and tokens_seen < 0.95 * args.budget_target_tokens:
        print("WARNING budget short: tokens_seen=%d target=%d" % (tokens_seen, args.budget_target_tokens), flush=True)
    model.save_pretrained(out_dir / "adapter")
    tokenizer.save_pretrained(out_dir / "adapter")
    (out_dir / "metrics.json").write_text(json.dumps(
        {"steps": step, "micro": micro, "seconds": time.time() - t0,
         "code_root": "/97/fr/tracealloc", "adapter_out": str(out_dir),
         "epochs": args.epochs, "budget_tokens": total_target_tokens,
         "tokens_seen": tokens_seen}, indent=2), encoding="utf-8")
    (out_dir / "alloc_history.json").write_text(json.dumps(hist, indent=2), encoding="utf-8")
    print(f"saved {out_dir} steps={step} seconds={time.time()-t0:.0f}", flush=True)


if __name__ == "__main__":
    main()
