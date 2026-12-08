"""Distil the 122B support agent into a small model.

Training data is the teacher's own trajectories on training tickets - but only
the ones that left the store in the correct state. A trajectory that refunded
the wrong order or skipped a required escalation is exactly the behaviour the
student must not learn, and the store's final state says which those are
without any model judging them.

Loss is on the agent's turns only. Observations are tool output the student
will receive at run time, not produce.
"""

from __future__ import annotations

import json
from pathlib import Path


def build_sft(teacher_runs: str | Path, tickets_path: str | Path, out: str | Path) -> dict:
    split = {json.loads(l)["ticket_id"]: json.loads(l)["split"]
             for l in Path(tickets_path).read_text().splitlines() if l.strip()}
    kept = dropped_wrong = dropped_test = 0
    with Path(out).open("w") as sink:
        for line in Path(teacher_runs).read_text().splitlines():
            r = json.loads(line)
            if split.get(r["ticket_id"]) != "train":
                dropped_test += 1
                continue
            if not r["correct"] or r["invalid"]:
                dropped_wrong += 1
                continue
            sink.write(json.dumps({"messages": r["messages"]}) + "\n")
            kept += 1
    stats = {"kept": kept, "dropped_incorrect": dropped_wrong, "held_out_test": dropped_test}
    print(stats)
    return stats


def train(sft_path: str, base_model: str, out_dir: str, epochs: float = 2.0) -> None:
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    tok = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.bfloat16, device_map="auto")
    ds = load_dataset("json", data_files=sft_path, split="train")
    cfg = SFTConfig(
        output_dir=out_dir, num_train_epochs=epochs, per_device_train_batch_size=4,
        gradient_accumulation_steps=4, learning_rate=1e-4, lr_scheduler_type="cosine",
        warmup_ratio=0.03, logging_steps=10, save_strategy="no", bf16=True,
        gradient_checkpointing=True, max_length=4096, assistant_only_loss=True, report_to=[],
    )
    lora = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=lora)
    trainer.train()
    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(out_dir + "-merged", safe_serialization=True)
    tok.save_pretrained(out_dir + "-merged")
    print("saved", out_dir + "-merged")


if __name__ == "__main__":
    import sys
    if sys.argv[1] == "sft":
        build_sft(*sys.argv[2:5])
    elif sys.argv[1] == "train":
        train(sys.argv[2], sys.argv[3], sys.argv[4])
