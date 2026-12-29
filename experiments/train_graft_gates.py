"""Train only the Progressive Graft gates on mixed QA + raw replay.

All base and inserted block weights, bridges and embeddings stay frozen.  The
optimizer sees only the scalar gate parameters (one per inserted 3.9 block), so
this is a clean fit of the gating decision for the already-built capacity.

Objective mirrors the QA experiments: answer-only QA NLL over v1-v4 plus raw
next-token NLL on the original RetirBas 2.5 corpus.  The selection score is
`token-weighted QA val NLL + raw val NLL`.

Example:
    python experiments/train_graft_gates.py --checkpoint runs/grow_graft/v1/stage4/best.pt \
        --out runs/grow_graft/gates_v1/stage4 --steps 237 --lr 0.05
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from ecra import evaluate, make_windows, split_contiguous
from ecra.bpe import BPETokenizer
from ecra.training import load_model_from_checkpoint
from experiments.ungvar_qa_sft import build_items, collate, evaluate_answer_loss, load_records
from experiments.ungvar_qa_strong import length_bucketed_batches

ROOT = Path(__file__).resolve().parent.parent
TOKENIZER = ROOT / "saved_models" / "RetirBas-2.5" / "tokenizer.json"
TOKENIZED_IDS = ROOT / "saved_models" / "RetirBas-2.5" / "tokenized_ids.json"
QA_FILES = {
    "qa_v1": ROOT / "ungvar_qa" / "ungvar_qa_v1.jsonl",
    "qa_v2": ROOT / "ungvar_qa_v2" / "ungvar_qa_v2.jsonl",
    "qa_v3_detailed": ROOT / "ungvar_qa_v3_detailed" / "ungvar_qa_v3_detailed.jsonl",
    "qa_v4_simple": ROOT / "ungvar_qa_v4_simple" / "ungvar_qa_v4_simple.jsonl",
}


def prepare_qa(tokenizer: BPETokenizer) -> tuple[list[dict], dict[str, list[dict]]]:
    splits = {}
    for name, path in QA_FILES.items():
        items = build_items(load_records(path), tokenizer)
        splits[name] = {split: [x for x in items if x["split"] == split] for split in ("train", "validation", "test")}
    train = [item for name in splits for item in splits[name]["train"]]
    val = {name: splits[name]["validation"] for name in splits}
    return train, val


def val_report(model, qa_val, raw_val) -> dict:
    parts = {}
    total_nll = 0.0
    total_tokens = 0
    for name, items in qa_val.items():
        r = evaluate_answer_loss(model, items, 32, torch.device("cpu"))
        parts[name] = float(r["loss"])
        total_nll += float(r["loss"]) * int(r["tokens"])
        total_tokens += int(r["tokens"])
    qa_mean = total_nll / total_tokens
    raw = float(evaluate(model, raw_val, batch_size=32, device="cpu").to_dict()["loss"])
    return {
        "qa_val": parts,
        "qa_mean": qa_mean,
        "raw_val": raw,
        "selection": qa_mean + raw,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "runs/grow_graft/v1/stage4/best.pt")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/grow_graft/gates_v1/stage4")
    parser.add_argument("--steps", type=int, default=237, help="optimizer steps (237 = one QA epoch at batch 32)")
    parser.add_argument("--qa-batch-size", type=int, default=32)
    parser.add_argument("--raw-batch-size", type=int, default=8)
    parser.add_argument("--raw-weight", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=79)
    parser.add_argument("--max-evals", type=int, default=0, help="stop after this many validation evals (0 = no limit)")
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    tokenizer = BPETokenizer.from_dict(json.loads(TOKENIZER.read_text(encoding="utf-8")))
    qa_train, qa_val = prepare_qa(tokenizer)
    raw_ids = json.loads(TOKENIZED_IDS.read_text(encoding="utf-8"))
    raw_train_ids, raw_val_ids, _ = split_contiguous(raw_ids, (0.8, 0.1, 0.1))
    raw_train = [list(w) for w in make_windows(raw_train_ids, 128)]
    raw_val = make_windows(raw_val_ids, 128)

    model, checkpoint = load_model_from_checkpoint(args.checkpoint)
    for p in model.parameters():
        p.requires_grad_(False)
    gates = [g.gate for g in model.grafts]
    for gate in gates:
        gate.requires_grad_(True)
    optimizer = torch.optim.Adam(gates, lr=args.lr)

    args.out.mkdir(parents=True, exist_ok=True)
    history = []
    started = time.time()

    def current_gates() -> list[float]:
        return [float(g.detach().item()) for g in gates]

    def snapshot(stage_step: int, report: dict) -> None:
        history.append({"step": stage_step, **report, "gates": current_gates()})

    baseline = val_report(model, qa_val, raw_val)
    snapshot(0, baseline)
    print("initial", json.dumps({k: baseline[k] for k in ("qa_mean", "raw_val", "selection")}), "gates", current_gates(), flush=True)
    best = {"selection": float(baseline["selection"]), "step": 0, "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
    eval_count = 0

    model.train()
    step = 0
    stopped_early = False
    while step < args.steps:
        order = list(range(len(qa_train)))
        rng.shuffle(order)  # ordering only; batches below are grouped by length
        qa_batches = length_bucketed_batches([len(x["input_ids"]) for x in qa_train], args.qa_batch_size, rng, 16)
        for indices in qa_batches:
            if step >= args.steps:
                break
            qa_batch = [qa_train[i] for i in indices]
            inputs, targets = collate(qa_batch, torch.device("cpu"))
            qa_logits, _ = model(inputs)
            qa_loss = F.cross_entropy(qa_logits.reshape(-1, qa_logits.size(-1)), targets.reshape(-1), ignore_index=-100)

            raw_batch = rng.sample(raw_train, k=min(args.raw_batch_size, len(raw_train)))
            raw_input = torch.tensor([row[:-1] for row in raw_batch], dtype=torch.long)
            raw_target = torch.tensor([row[1:] for row in raw_batch], dtype=torch.long)
            raw_logits, _ = model(raw_input)
            raw_loss = F.cross_entropy(raw_logits.reshape(-1, raw_logits.size(-1)), raw_target.reshape(-1))

            loss = qa_loss + args.raw_weight * raw_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gates, 1.0)
            optimizer.step()
            step += 1
            if step == 1 or step % max(1, args.eval_every // 4) == 0:
                print(f"step {step}/{args.steps} loss={loss.item():.4f} qa={qa_loss.item():.4f} raw={raw_loss.item():.4f} gates={[round(x,4) for x in current_gates()]}", flush=True)
            if step % args.eval_every == 0 or step == args.steps:
                model.eval()
                rep = val_report(model, qa_val, raw_val)
                snapshot(step, rep)
                eval_count += 1
                print(f"EVAL step={step} qa_mean={rep['qa_mean']:.4f} raw={rep['raw_val']:.4f} selection={rep['selection']:.4f} gates={[round(x,4) for x in current_gates()]}", flush=True)
                if rep["selection"] < best["selection"]:
                    best = {"selection": float(rep["selection"]), "step": step, "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
                model.train()
                if args.max_evals and eval_count >= args.max_evals and step < args.steps:
                    stopped_early = True
                    break
        if stopped_early:
            break

    final_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    checkpoint["model_state"] = best["state"] if best["step"] > 0 else final_state
    checkpoint["model_name"] = "RetirBas 4.0 gate-trained stage4"
    checkpoint["model_version"] = "4.0-dev"
    checkpoint["gate_training"] = {
        "steps": step,
        "lr": args.lr,
        "raw_weight": args.raw_weight,
        "best_step": best["step"],
        "best_selection": best["selection"],
        "best_gates": history[-1]["gates"] if best["step"] == step else next((h["gates"] for h in history if h["step"] == best["step"]), None),
        "final_gates": current_gates(),
        "elapsed_seconds": time.time() - started,
    }
    torch.save(checkpoint, args.out / "best.pt")
    torch.save({**checkpoint, "model_state": final_state, "gate_training": {**checkpoint["gate_training"], "saved_as": "last.pt"}}, args.out / "last.pt")
    (args.out / "gate_training_report.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", args.out / "best.pt", "best_step", best["step"], "final_gates", current_gates(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
