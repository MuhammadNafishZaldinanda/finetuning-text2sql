# 1. Initialitation
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

## Import Dependecies
import json
import torch
import numpy as np
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer
from datasets import Dataset
from tqdm import tqdm
from pathlib import Path
from loguru import logger

## Model name
MODEL_NAME = "/home2/nafis/model/Qwen3.5-0.8B" 

## Dataset Path
DATASET_PATH = "/home2/nafis/text2sql/data/combine_omnisql.json"

# 2. Preprocessing Dataset
## Load Dataset
with open(DATASET_PATH, 'r', encoding='utf-8') as f:
    dataset = json.load(f)

## Formatting & Tokenizing Dataset
## Load Model Tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)

formatted_text = []
lengths = []
for i, item in enumerate(tqdm(dataset)):
    prompt_text = ""
    output_text = ""
    
    # Field JSON
    if "input_seq" in item and "output_seq" in item:
        # Format OmniSQL / SLM-SQL
        prompt_text = str(item["input_seq"])
        output_text = str(item["output_seq"])
    elif "input" in item and "output" in item:
        instruction = str(item.get("instruction", ""))
        input_text = str(item.get("input", ""))
        if instruction and input_text:
            prompt_text = f"{instruction}\n\n{input_text}"
        else:
            prompt_text = instruction or input_text
        output_text = str(item.get("output", ""))
    else:
        print(f"\nFormat tidak dikenali pada baris {i+1}. Key yang ada: {list(item.keys())}")
        continue
    
    if not prompt_text or not output_text:
        continue
        
    message = [
        {"role": "user", "content": prompt_text},
        {"role": "assistant", "content": output_text}
    ]
    
    try:
        ## Formatting & Tokenize
        formatted = tokenizer.apply_chat_template(message, tokenize=False, enable_thinking=False)
        formatted_text.append(formatted)
        
        ## Calculate Tokenize Results
        tokens = tokenizer(formatted, add_special_tokens=False, truncation=False)
        lengths.append(len(tokens["input_ids"]))
        
    except Exception as e:
        print(f"\nError pada baris {i+1}: {e}")

if not lengths:
    print("Tidak ada data yang berhasil diproses. Cek format JSON.")
else:
    lengths = np.array(lengths)
    
    ## Stastik
    print("\n" + "="*50)
    print("HASIL ANALISIS PANJANG TOKEN (POST-CHAT TEMPLATE)")
    print("="*50)
    print(f"Total sampel valid : {len(lengths)}")
    print(f"Rata-rata (Mean)   : {lengths.mean():.2f}")
    print(f"Median             : {np.median(lengths):.2f}")
    print(f"Persentil 95%      : {np.percentile(lengths, 95):.2f}")
    print(f"Persentil 99%      : {np.percentile(lengths, 99):.2f}")
    print(f"MAKSIMUM (Max)     : {lengths.max():.2f}")
    print("="*50)
    
    ## Rekomendasi max_seq_length
    p99 = int(np.percentile(lengths, 99))
    recommended_max_seq_length = ((p99 + 255) // 256) * 256
    
    print(f"\nREKOMENDASI max_seq_length:")
    print(f"{recommended_max_seq_length} (Persentil 99%)")

    print(f"\nContoh hasil tokenize:")
    print(formatted_text[0])


## Filter max_seq_length
filtered = [t for t, l in zip(formatted_text, lengths) if l <= recommended_max_seq_length]
print("\n" + "="*25)
print(f"Filter >= max_seq_length")
print("="*25)
print(f"REKOMENDASI max_seq_length: {recommended_max_seq_length} (Persentil 99%)")
print(f"Dibuang : {len(formatted_text) - len(filtered)}")
print(f"Tersisa : {len(filtered)}")

## Split Dataset
train_texts, val_texts = train_test_split(
    filtered,
    test_size=0.05,   # 95% train, 5% validation
    random_state=42
)

train_dataset = Dataset.from_dict({"text": train_texts})
val_dataset   = Dataset.from_dict({"text": val_texts})

print("\n" + "="*15)
print(f"Splitting Data")
print("="*15)
print(f"Training     : {len(train_texts)}")
print(f"Validation   : {len(val_texts)}")

# 3. Training Configuration
## Load Model
from unsloth import FastLanguageModel, is_bfloat16_supported
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = MODEL_NAME,
    max_seq_length = recommended_max_seq_length, # Persentil 99%
    load_in_4bit = True, #4Bit-QLoRA
    dtype = torch.bfloat16,
    full_finetuning = False,
    trust_remote_code = True
)

## LoRA configuration
model = FastLanguageModel.get_peft_model(
    model,
    r = 32,  
    lora_alpha = 64,
    lora_dropout = 0.0,
    bias = "none",
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj",],
    use_gradient_checkpointing = "unsloth",
    random_state = 3407,
    use_rslora = False
)

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total     = sum(p.numel() for p in model.parameters())
print(f"Trainable params : {trainable:,}")
print(f"Total params     : {total:,}")
print(f"Trainable %      : {100 * trainable / total:.4f}%")

## Training Configuration
from trl import SFTTrainer, SFTConfig
from unsloth.chat_templates import train_on_responses_only

sft_args = SFTConfig(
    output_dir = "checkpoints/sft",
    num_train_epochs = 1,
    per_device_train_batch_size = 1,
    gradient_accumulation_steps = 8,
    per_device_eval_batch_size= 1,
    learning_rate = 1.0e-05,
    warmup_steps = 5,
    weight_decay = 0.01,
    lr_scheduler_type = "cosine",
    optim = "adamw_torch_fused",
    max_grad_norm = 0.5,
    logging_steps = 5,
    eval_strategy = "steps",
    eval_steps = 200,
    save_strategy = "steps",
    save_steps = 200,
    save_total_limit = 2,
    load_best_model_at_end = True,
    metric_for_best_model = "eval_loss",
    greater_is_better = False,
    bf16 = is_bfloat16_supported(),
    fp16 = not is_bfloat16_supported(),
    seed = 3407,
    report_to = "none",
    # run_name = qwen3.5-0.8b-text2sql
    dataset_text_field = "text",
    dataset_num_proc = 4,
    packing = False,
    max_seq_length = recommended_max_seq_length, # Persentil 99%
)

trainer = SFTTrainer(
    model         = model,
    tokenizer     = tokenizer,
    train_dataset = train_dataset,
    eval_dataset  = val_dataset,
    args          = sft_args
)

trainer = train_on_responses_only(
    trainer,
    instruction_part = "<|im_start|>user\n",
    response_part    = "<|im_start|>assistant\n<think>\n\n</think>\n\n",
)

# 4. Train
trainer_stats = trainer.train()
logger.info(f"Done in {trainer_stats.metrics.get('train_runtime', 0):.0f}s")

# 5. Save Model
# Save LoRA adapter
lora_adapter_dir = "checkpoints/sft-adapter"
Path(lora_adapter_dir).mkdir(parents=True, exist_ok=True)
model.save_pretrained(lora_adapter_dir)
tokenizer.save_pretrained(lora_adapter_dir)
logger.info(f"LoRA Adapter model saved → {lora_adapter_dir}")

# Save Merge Model
merge_dir = "checkpoints/sft-merged"
Path(merge_dir).mkdir(parents=True, exist_ok=True)
model.save_pretrained_merged(merge_dir, tokenizer, save_method = "merged_16bit")
logger.info(f"Merged 16-bit model saved → {merge_dir}")