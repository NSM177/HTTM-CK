import argparse, json, math, random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from .data import load_wikitext, TokenBlockDataset
from .model import SmallDecoderLM
from .metrics import gini_coefficient, load_cv, perplexity

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def evaluate(model, loader, device, mtp_depth, mtp_coef):
    model.eval()
    losses, main_losses, mtp_losses = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x, targets=y)
            main = F.cross_entropy(out["logits"].reshape(-1, out["logits"].size(-1)), y.reshape(-1))
            total = main
            step_mtp = []
            for k, logits in enumerate(out["mtp_logits"], start=1):
                target = y[:, k: k + logits.size(1)]
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), target.reshape(-1))
                step_mtp.append(loss)
                total = total + mtp_coef * loss
            losses.append(float(total))
            main_losses.append(float(main))
            if step_mtp: mtp_losses.append(float(torch.stack(step_mtp).mean()))
    model.train()
    return {
        "valid_total_loss": float(np.mean(losses)),
        "valid_main_loss": float(np.mean(main_losses)),
        "valid_main_ppl": perplexity(np.mean(main_losses)),
        "valid_mtp_loss": float(np.mean(mtp_losses)) if mtp_losses else None
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run_name", default="experiment")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    set_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    tokenizer, train_ids, valid_ids = load_wikitext(
        max_train_examples=cfg["max_train_examples"],
        max_valid_examples=cfg["max_valid_examples"]
    )
    train_ds = TokenBlockDataset(train_ids, cfg["seq_len"])
    valid_ds = TokenBlockDataset(valid_ids, cfg["seq_len"])
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, drop_last=True)
    valid_loader = DataLoader(valid_ds, batch_size=cfg["batch_size"], shuffle=False)

    use_moe = cfg["moe_mode"] != "dense"
    # For Track A configs, moe_mode is none/aux/loss_free and we enable MoE.
    # Track B configs set moe_mode="dense".
    use_moe = cfg["moe_mode"] in ("none", "aux", "loss_free")
    model = SmallDecoderLM(
        vocab_size=len(tokenizer), d_model=cfg["d_model"], n_layers=cfg["n_layers"],
        n_heads=cfg["n_heads"], d_ff=cfg["d_ff"], use_moe=use_moe,
        n_experts=cfg["n_experts"], top_k=cfg["top_k"], moe_mode=cfg["moe_mode"],
        aux_loss_coef=cfg["aux_loss_coef"], bias_step=cfg.get("bias_step", 0.001),
        mtp_depth=cfg["mtp_depth"]
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                                  weight_decay=cfg["weight_decay"])
    use_bf16 = device == "cuda" and cfg.get("precision") == "bf16" and torch.cuda.is_bf16_supported()
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and not use_bf16 and cfg.get("precision") == "fp16"))
    out_dir = Path("outputs") / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    metrics_path = out_dir / "metrics.jsonl"

    model.train()
    step = 0
    while step < cfg["max_steps"]:
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model(x, targets=y)
                main_loss = F.cross_entropy(out["logits"].reshape(-1, out["logits"].size(-1)), y.reshape(-1))
                total_loss = main_loss + out["aux_loss"]
                mtp_step_losses = []
                for k, logits in enumerate(out["mtp_logits"], start=1):
                    target = y[:, k:k + logits.size(1)]
                    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), target.reshape(-1))
                    mtp_step_losses.append(loss)
                    total_loss = total_loss + cfg["mtp_loss_coef"] * loss
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            optimizer.step()
            model.update_loss_free_biases()
            step += 1

            if step % 10 == 0:
                record = {"step": step, "train_total_loss": float(total_loss.detach()),
                          "train_main_loss": float(main_loss.detach()),
                          "train_aux_loss": float(out["aux_loss"].detach())}
                if mtp_step_losses:
                    record["train_mtp_loss"] = float(torch.stack(mtp_step_losses).mean().detach())
                counts = model.expert_counts()
                if counts is not None:
                    record["expert_counts"] = counts.tolist()
                    record["expert_cv"] = load_cv(counts)
                    record["expert_gini"] = gini_coefficient(counts)
                with metrics_path.open("a") as f: f.write(json.dumps(record) + "\n")
                print(record)

            if step % cfg["eval_every"] == 0 or step == cfg["max_steps"]:
                val = evaluate(model, valid_loader, device, cfg["mtp_depth"], cfg["mtp_loss_coef"])
                record = {"step": step, **val}
                with metrics_path.open("a") as f: f.write(json.dumps(record) + "\n")
                print("EVAL", record)
                torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                            "step": step, "config": cfg, "tokenizer": "gpt2"},
                           out_dir / "checkpoint.pt")
            if step >= cfg["max_steps"]: break

if __name__ == "__main__":
    main()
