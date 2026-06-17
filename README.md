# Qwen3.5-0.8B Text-to-SQL

Supervised Fine-Tuning (SFT) for Natural Language to SQL Generation

Fine-tuning **Qwen3.5-0.8B** using **Spider**, **BIRD23**, and **SynSQL-2.5M** datasets with **QLoRA + Unsloth**.

---

# Overview

Text-to-SQL adalah salah satu task yang dapat dijalankan oleh Large Language Model (LLM), tugasnya adalah menerjemahkan pertanyaan dalam bahasa alami (natural language) menjadi query SQL yang dapat dieksekusi pada sebuah database.

Pada repository ini akan melakukan **Supervised Fine-Tuning (SFT)** pada pretrained model **Qwen3.5-0.8B** menggunakan kombinasi dari dataset:

- Spider
- BIRD23-Train-Filtered
- SynSQL-2.5M (Filtered)

Berikut model hasil SFT untuk task Text2SQL dengan base model Qwen3.5-0.8B menggunakan metode QLoRA + Unsloth:

[NafishZaldinanda/Qwen3.5-0.8B-Text2SQL](https://huggingface.co/NafishZaldinanda/Qwen3.5-0.8B-Text2SQL)

  
# Dataset

Dialect: `SQLite`

| Dataset | Source Paper | Samples Used | Notes | Links |
| :--- | :--- | :---: | :--- | :--- |
| **Spider** | [Spider: A Large-Scale Human-Labeled Dataset...](https://arxiv.org/abs/1809.08887) | 7,000 | Seluruh training split digunakan. | [Link Google Drive Donwload](https://drive.google.com/file/d/1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J/view?usp=sharing) |
| **BIRD23-Train-Filtered** | [A BIg Bench for Large-Scale Database Grounded Text-to-SQLs](https://arxiv.org/abs/2305.03111) | 6,626 | Menggunakan subset `bird23-train-filtered`. | [HuggingFace Dataset](https://huggingface.co/datasets/birdsql/bird23-train-filtered) |
| **SynSQL-2.5M (Filtered)** | [OmniSQL: Synthesizing High-quality Text-to-SQL Data at Scale](https://arxiv.org/abs/2503.02240) | 7,000 | Hasil filtering berdasarkan *question style* dan *SQL complexity*. | [HuggingFace Dataset](https://huggingface.co/datasets/seeklhy/SynSQL-2.5M)<br>[OmniSQL Official Repo](https://github.com/RUCKBReasoning/OmniSQL) |
| **Total** | | **20,626** | Dataset akhir untuk *fine-tuning*. | [NafishZaldinanda/text2sql-omnisql-style](https://huggingface.co/datasets/NafishZaldinanda/text2sql-omnisql-style) |


### SynSQL-2.5M Filtering Configuration

| Criteria | Value |
|-----------|--------|
| Question Style | Formal, Colloquial, Imperative, Interrogative, Descriptive, Concise |
| Simple | 700 |
| Moderate | 2,800 |
| Complex | 2,800 |
| Highly Complex | 700 |
| Total Samples | 7,000 |

---


# Reproduce

Instal seluruh dependensi/modul Python yang diperlukan. Disarankan untuk menggunakan virtualenv agar tidak terjadi konflik.

```bash
python -m venv .venv
source .venv/bin/activate   
pip install -r requirements.txt
```

Pastikan **Java (JDK 11+)** wajib terinstal di sistem Anda karena `pyserini` menggunakannya di latar belakang untuk membangun indeks Lucene.

# Preprocessing Dataset

Seluruh proses preprocessing dataset dapat ditemukan pada folder:

```text
processing_dataset/
```

Tahapan preprocessing mengikuti pendekatan yang digunakan pada OmniSQL dan terdiri dari dua langkah utama:

1. **Membangun Database Content Index**
2. **Membangun Database Schema dan Instruction Prompt**

---

## 1. Build Database Content Index

Tahap pertama adalah membangun **database content index** dari seluruh database SQLite yang tersedia. Index ini digunakan untuk mendukung proses **dynamic schema linking** dan **value injection** selama pembentukan instruction prompt.

Jalankan command berikut:

```bash
python processing_dataset/unified_text2sql_processor.py \
    --task build_index \
    --db_path /mnt/d/code/text2sql/spider_data/database/ \
    --index_path_prefix /mnt/d/code/text2sql/spider_data/db_contents_index
```

Output dari proses ini adalah indeks database berbasis **Apache Lucene + BM25** yang digunakan untuk melakukan pencarian nilai database yang relevan terhadap pertanyaan pengguna.

---

## 2. Build Database Schema & Instruction Prompt

Setelah proses indexing selesai, langkah berikutnya adalah membangun **database schema** dan menyusun **instruction prompt** yang akan digunakan sebagai data training.

Jalankan command berikut:

```bash
python processing_dataset/unified_text2sql_processor.py \
    --task process_dataset \
    --input_data_file /mnt/d/code/text2sql/spider_data/train_spider.json \
    --output_data_file /mnt/d/code/text2sql/spider_data/train_spider_omnisql.json \
    --db_path /mnt/d/code/text2sql/spider_data/database/ \
    --tables /mnt/d/code/text2sql/spider_data/tables.json \
    --source spider \
    --mode train \
    --value_limit_num 2 \
    --db_content_index_path /mnt/d/code/text2sql/spider_data/db_contents_index
```

Pada tahap ini sistem akan:

- Membangun representasi database schema.
- Menambahkan informasi:
  - Table names
  - Column names
  - Column types
  - Primary keys
  - Foreign keys
  - Example values
- Melakukan **database content retrieval** menggunakan indeks yang telah dibuat sebelumnya.
- Melakukan **dynamic schema linking** melalui mekanisme **value injection**.
- Menambahkan Evidence / External Knowledge (jika tersedia)
- Menyusun instruction prompt sesuai format OmniSQL.

Berikut ini contoh pipeline pada proses schema linking pada processing dataset ini:

```text
Question
    │
    ▼
N-Gram Generation
    │
    ▼
Lucene Search
    │
    ▼
BM25 Ranking
    │
    ▼
Relevant Values
    │
    ▼
Value Injection
```


Berikut contoh DDL (Data Definition Language) dari database schema:

```sql
CREATE TABLE tags (
    Id INTEGER, -- example: [1, 2]
    TagName TEXT, -- example: ['bayesian', 'prior']
    Count INTEGER, -- example: [1342, 168]
    ExcerptPostId INTEGER, -- example: [20258, 62158]
    WikiPostId INTEGER, -- example: [20257, 62157]
    PRIMARY KEY (Id),
    CONSTRAINT fk_tags_excerptpostid FOREIGN KEY (ExcerptPostId) REFERENCES posts (Id)
);
```

Berikut ini instruction prompt yang digunakan untuk membangun data training dan inference. Template ini mengacu pada pendekatan yang digunakan juga  OmniSQL:

````TEXT
Task Overview:
You are a data science expert. Below, you are provided with a database schema and a natural language question. Your task is to understand the schema and generate a valid SQL query to answer the question.

Database Engine:
SQLite

Database Schema:
{db_details}
This schema describes the database's structure, including tables, columns, primary keys, foreign keys, and any relevant relationships or constraints.

Question:
{evidence}{question}

Instructions:
- Make sure you only output the information that is asked in the question. If the question asks for a specific column, make sure to only include that column in the SELECT clause, nothing more.
- The generated query should return all of the information asked in the question without any missing or extra information.
- Before generating the final SQL query, please think through the steps of how to write the query.

Output Format:
In your answer, please enclose the generated SQL query in a code block:
```sql
-- Your SQL query
```

Take a deep breath and think step by step to find the correct SQL query.
````

Hasil akhir preprocessing berupa file JSON yang berisi:

- Instruction prompt (database schema + evidence/external knowledge + question + instruction prompt)
- Ground-truth SQL query (SQL Gold Predict)

Contoh output:

```json
{
  "input_seq": "Task Overview: You are a data science expert. Below, you are provided with a database schema and a natural language question. Your task is to understand the schema and generate a valid SQL query to answer the question. Database Engine: SQLite Database Schema: CREATE TABLE lists_users...",
  "output_seq": "SELECT movie_title FROM movies WHERE movie_release_year ..."
}
```

File hasil preprocessing ini sudah siap diproses pada script finetuning yang terdapat pada folder  `training/`

Berikut dataset hasil merge dari 3 dataset yang digunakan pada eksperimen ini: [NafishZaldinanda/text2sql-omnisql-style](https://huggingface.co/datasets/NafishZaldinanda/text2sql-omnisql-style)


# Training

Seluruh proses training dilakukan menggunakan framework **Unsloth** dengan metode **QLoRA (4-bit Quantization)** 

## Model Configuration

| Parameter | Value |
|------------|--------|
| Base Model | Qwen3.5-0.8B |
| Framework | Unsloth |
| Fine-tuning Method | QLoRA (4-bit) |

---

## LoRA Configuration

| Parameter | Value |
| :--- | :--- |
| **Quantization** | 4-bit |
| **LoRA Rank (r)** | 32 |
| **LoRA Alpha** | 64 |
| **LoRA Dropout** | 0.0 |
| **Bias** | none |
| **Trainable Parameters** | 12.78M |
| **Percentage of Trainable Parameters** | 2.22% |
| **Target Modules** | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |

## Training Configuration

| Parameter | Value |
|------------|--------|
| Base Model | Qwen3.5-0.8B |
| Total Dataset | 20626 |
| Epoch | 1 |
| Max Sequence Length | 8704 |
| Learning Rate | 1e-5 |
| Scheduler | Cosine |
| Warmup Ratio | 10% |
| Optimizer | adam_torch_fused |
| Max Gradient Norm | 0.5 |
| Batch Size | 1 |
| Gradient Accumulation Steps | 8 |
| Hardware | NVIDIA RTX 4000 SFF Ada |
| Available VRAM | 20 GB |
| Peak VRAM Usage | ~19 GB |
| Training Time | 7 Hours 36 Minutes |
---

## Run Training

Jalankan proses training menggunakan perintah berikut:

```bash
nohup python training/train.py > train.out &
```

---

## Training Results

| Metric | Value |
|---------|-------:|
| Final Train Loss | 0.262 |
| Final Validation Loss | 0.218 |

![train_loss](training/train_loss_plot.png)

![eval_loss](training/eval_loss_plot.png)

---

---

# Evaluation

Evaluasi model dilakukan menggunakan benchmark **BIRD Mini-Dev**, yang terdiri dari 500 pasangan pertanyaan dan query SQL yang berasal dari 11 database berbeda dengan tingkat kesulitan yang bervariasi.

Reference:
https://github.com/bird-bench/mini_dev

---

## Evaluation Pipeline

Pipeline evaluasi menggunakan proses yang sama seperti saat training, yaitu:

```text
Database
    │
    ▼
Build Database Content Index
    │
    ▼
Database Schema Construction
    │
    ▼
Dynamic Schema Linking
    │
    ▼
Instruction Prompt
    │
    ▼
vLLM Inference
    │
    ▼
SQL Execution Evaluation
```

---

## 1. Build Database Content Index

Sebelum evaluasi dilakukan, terlebih dahulu perlu membangun **database content index** untuk seluruh database pada BIRD Mini-Dev.

Jalankan perintah berikut:

```bash
python processing_dataset/unified_text2sql_processor.py \
    --task build_index \
    --db_path /mnt/d/code/text2sql/eval/minidev/MINIDEV/dev_databases \
    --index_path_prefix /mnt/d/code/text2sql/eval/minidev/MINIDEV/db_contents_index
```

Index ini digunakan untuk mendukung:

- Database Content Retrieval
- Dynamic Schema Linking
- Value Injection

---

## 2. Serve Model Using vLLM

Sebelum menjalankan evaluasi, pastikan model telah dijalankan menggunakan **vLLM Server**.

Contoh:

```bash
CUDA_VISIBLE_DEVICES=0 python -m vllm.entrypoints.openai.api_server \     
    --model /home2/nafis/model/Qwen3.5-0.8B/ \ 
    --dtype bfloat16 \
    --gpu-memory-utilization 0.90 \
    --port 3000
```

Pastikan endpoint API dapat diakses, misalnya:

```text
http://localhost:3000/v1
```

---

## 3. Run Evaluation

Setelah model aktif, jalankan script evaluasi berikut:

```bash
nohup python evaluation/eval_bird_vllm.py \
    --vllm-url http://localhost:3000/v1 \
    --questions /mnt/d/code/text2sql/eval/minidev/MINIDEV/mini_dev_sqlite.jsonl \
    --out /mnt/d/code/text2sql/eval/result_bird_minidev_sqlite_sft.jsonl \
    --db_content_index_path /mnt/d/code/text2sql/eval/minidev/MINIDEV/db_contents_index \
    --disable-thinking \
    > eval_bird_sft.out &
```

Hasil prediksi akan disimpan pada file:

```text
result_bird_minidev_sqlite_sft.jsonl
```

---

## Evaluation Results

Metrik yang digunakan adalah **Execution Accuracy (EX)**, yaitu query hasil predict model LLM dianggap benar apabila menghasilkan hasil eksekusi yang sama dengan query SQL ground-truth.

---

## Model Performance Evaluation: Base vs. Finetuned (Qwen3.5-0.8B)

## 1. Base Model (Qwen3.5-0.8B)

### Overall Performance
| Metric | Value |
| :--- | ---: |
| **Accuracy** | **21.3%** |
| Correct | 106 |
| Wrong | 152 |
| Execution Error | 240 |

### Performance by Difficulty
| Difficulty | Correct / Total | Accuracy |
| :--- | :---: | :---: |
| Simple | 51 / 148 | 34.5% |
| Moderate | 47 / 250 | 18.8% |
| Challenging | 8 / 102 | 7.8% |

---

## 2. Fine-Tuned Model (QLoRA)

### Overall Performance
| Metric | Value |
| :--- | ---: |
| **Accuracy** | **18.3%** |
| Correct | 91 |
| Wrong | 171 |
| Execution Error | 236 |

### Performance by Difficulty
| Difficulty | Correct / Total | Accuracy |
| :--- | :---: | :---: |
| Simple | 57 / 148 | 38.5% |
| Moderate | 26 / 250 | 10.4% |
| Challenging | 8 / 102 | 7.8% |

---

## 3. Head-to-Head Comparison

| Metric | Base Model | Fine-Tuned (QLoRA) | Selisih |
| :--- | :---: | :---: | :---: |
| **Overall Accuracy** | **21.3%** | 18.3% | -3.0% |
| **Simple** | 34.5% | **38.5%** | +4.0% |
| **Moderate** | **18.8%** | 10.4% | -8.4% |
| **Challenging** | 7.8% | 7.8% | 0.0% |
| **Execution Error** | 240 | **236** | -4 |

# Referensi

Metodologi dalam script yang ada di repositori ini diadaptasi dari paper dan repository nya:

[OmniSQL: Synthesizing High-quality Text-to-SQL Data at Scale](https://arxiv.org/abs/2503.02240)

[OmniSQL: Repository](https://arxiv.org/abs/2503.02240)

[SLM-SQL: An Exploration of Small Language Models for Text-to-SQL](https://arxiv.org/abs/2507.22478)

[Phani-labs/Slonik-7B: Repository](https://github.com/phanipal/slonik-7b)

--- 