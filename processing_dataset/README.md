# Unified Text-to-SQL Data Processor

Script ini adalah implementasi untuk memproses dataset Text-to-SQL (seperti Spider, BIRD, dll.) berdasarkan metodologi **OmniSQL**. Script ini menangani pembuatan indeks BM25 untuk pengambilan nilai database (*value retrieval*) dan formatting prompt dinamis dengan injeksi skema dan nilai contoh (*value injection*).

## Fitur Utama
1. **BM25 Value Retrieval**: Secara otomatis mencari nilai data yang relevan dengan pertanyaan user dari dalam database untuk mencegah halusinasi format data oleh LLM.
2. **Dynamic Schema (Mode Train)**: Menyuntikkan *noise* (kolom acak) secara dinamis selama training agar model belajar menyaring informasi yang tidak relevan, mencegah *overfitting*.
3. **Full Schema (Mode Inference/Dev/Test)**: Menampilkan 100% struktur database untuk memberikan konteks selengkap mungkin saat inferensi.
4. **Fallback Inference**: Dapat membangun informasi skema (`db_info`) secara dinamis langsung dari file `.sqlite` tanpa bergantung pada file `tables.json`.

---

## Prasyarat (Dependencies)

Pastikan telah menginstal dependensi berikut. **Java (JDK 11+)** wajib terinstal di sistem karena `pyserini` menggunakannya di latar belakang untuk membangun indeks Lucene.

```bash
# Install Python dependencies
pip install pyserini nltk tqdm ijson func_timeout

# Download NLTK tokenizer (jalankan sekali di Python interpreter)
python -c "import nltk; nltk.download('punkt')"
```

---

##  Cara Penggunaan

Script ini memiliki dua tugas (*task*) utama yang dijalankan melalui Command Line Interface (CLI).

### 1. Build Content Index (Hanya perlu dijalankan 1 kali per database)
Tugas ini memindai semua nilai string di database dan membangun indeks BM25 untuk pencarian yang cepat saat pemrosesan dataset atau inference.

```bash
python unified_text2sql_processor.py --task build_index \
    --db_path /mnt/d/code/text2sql/spider_data/database/ \
    --index_path_prefix /mnt/d/code/text2sql/spider_data/db_contents_index
```

### 2. Process Dataset (Training / Dev / Test)
Tugas ini membaca dataset JSON, mengambil nilai relevan via BM25, membangun prompt dinamis, dan menyimpannya ke file output baru.

```bash
python unified_text2sql_processor.py --task process_dataset \
    --input_data_file /mnt/d/code/text2sql/spider_data/train_spider.json \
    --output_data_file /mnt/d/code/text2sql/spider_omnisql_train.json \
    --db_path /mnt/d/code/text2sql/spider_data/database/ \
    --tables /mnt/d/code/text2sql/spider_data/tables.json \
    --source spider \
    --mode train \
    --value_limit_num 2 \
    --db_content_index_path /mnt/d/code/text2sql/spider_data/db_contents_index
```

---

## Penjelasan Argumen CLI

| Argumen | Deskripsi |
| :--- | :--- |
| `--task` | Tugas yang dijalankan: `build_index` atau `process_dataset`. |
| `--db_path` | Path ke folder yang berisi subfolder database (misal: `database/concert_singer/concert_singer.sqlite`). |
| `--index_path_prefix` | Path folder tujuan untuk menyimpan indeks BM25 yang dibangun. |
| `--input_data_file` | Path ke file dataset input (misal: `train_spider.json`). |
| `--output_data_file` | Path ke file dataset output yang akan dihasilkan. |
| `--tables` | Path ke file `tables.json` yang berisi metadata skema. |
| `--source` | Sumber dataset: `spider`, `bird`, `SynSQL-2.5M`, dll. |
| `--mode` | Mode pemrosesan: `train`, `dev`, `test`, atau `inference`. |
| `--value_limit_num` | Jumlah sampel nilai acak yang diambil per kolom sebagai fallback (default: 2). |
| `--db_content_index_path` | Path ke folder indeks BM25 yang sudah dibangun sebelumnya. |

---

## Bagaimana Cara Kerjanya? (Mode Train vs Inference)

### `--mode train`
Script tidak memasukkan semua kolom ke dalam prompt untuk mencegah model menjadi "manja". Skema yang dihasilkan terdiri dari:
1. Semua kolom **Primary Key (PK)** dan **Foreign Key (FK)**.
2. Kolom yang benar-benar digunakan dalam query SQL jawaban asli (*gold query*).
3. **Noise Injection**: Sebagian kolom yang *tidak* terpakai dipilih secara acak (probabilitas 10% - 100%) untuk melatih model agar bisa mengabaikan informasi yang tidak relevan.
4. **Batas Maksimal**: Total kolom dibatasi maksimal **225** agar tidak melebihi *context window* LLM.

### `--mode inference` / `dev` / `test`
Karena kita tidak memiliki jawaban SQL asli (*gold query*) sebagai referensi, script akan memasukkan **100% kolom dari semua tabel** ke dalam prompt. Ini memberikan konteks selengkap mungkin kepada LLM. Berkat training dengan *noise* di mode `train`, model sudah terlatih untuk menyaring kolom yang tidak relevan dari skema yang lengkap ini.

---

## Contoh Penggunaan untuk Inference

Jika Anda ingin menggunakan script ini secara langsung untuk inferensi real-time (tanpa file `tables.json`), Anda dapat mengimpor fungsinya seperti berikut:

```python
from unified_text2sql_processor import build_schema, generate_db_info_from_sqlite

# 1. Tentukan path file database dan pertanyaan
db_file_path = "/mnt/d/code/text2sql/spider_data/database/concert_singer/concert_singer.sqlite"
question = "What is the name of the singer who has the highest net worth?"

# 2. Baca struktur database secara otomatis dan robust langsung dari .sqlite
db_info = generate_db_info_from_sqlite(db_file_path)

# 3. Bangun schema dan prompt
result = build_schema(
    db_file_path=db_file_path,
    db_info=db_info,
    question=question,
    external_knowledge="", # Isi jika menggunakan dataset seperti BIRD
    mode="inference",
    source="spider",
    value_limit_num=2,
    db_content_index_path="/mnt/d/code/text2sql/spider_data/db_contents_index"
)

# 4. Prompt siap dikirim ke LLM
print(result["prompt"])
```

---

## Referensi
Metodologi dalam script ini diadaptasi dari paper dan repository:

**OmniSQL: Synthesizing High-quality Text-to-SQL Data at Scale**  
Haoyang Li, et al. (2025)  

[arXiv:2503.02240](https://arxiv.org/abs/2503.02240)

[Repository](https://arxiv.org/abs/2503.02240)

--- 