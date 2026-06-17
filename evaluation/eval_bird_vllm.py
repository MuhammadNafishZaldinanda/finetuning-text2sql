"""BIRD Mini-Dev SQLite eval — vLLM API Version"""
import argparse, json, sqlite3, sys, time, re
from pathlib import Path
import openai
from loguru import logger

# Import modul untuk build prompt
from unified_text2sql_processor import build_schema, generate_db_info_from_sqlite

DB_ROOT = Path("/mnt/d/code/text2sql/eval/minidev/MINIDEV/dev_databases")

# ─────────────────────────────────────────────
# SQL UTILS
# ─────────────────────────────────────────────
# def execute_sqlite(db_path, sql, timeout_ms=8000):
#     try:
#         conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=timeout_ms / 1000)
#         cur  = conn.cursor()
#         cur.execute(sql)
#         rows = cur.fetchall()
#         conn.close()
#         return True, rows
#     except Exception as e:
#         return False, f"{type(e).__name__}: {str(e)[:200]}"

class SQLiteQueryTimeout(Exception):
    pass

def execute_sqlite(db_path, sql, timeout_sec=30):
    start_time = time.time()
    
    def check_timeout():
        # Fungsi ini akan dipanggil oleh SQLite secara periodik
        if time.time() - start_time > timeout_sec:
            raise SQLiteQueryTimeout(f"Query exceeded {timeout_sec} seconds limit")
        return 0 # Return 0 agar SQLite melanjutkan eksekusi

    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        
        # PENTING: Pasang jebakan timeout. 
        # check_timeout akan dipanggil setiap 1000 instruksi virtual machine SQLite.
        conn.set_progress_handler(check_timeout, 1000) 
        
        cur = conn.cursor()
        cur.execute(sql)
        rows = cur.fetchall()
        conn.close()
        return True, rows
        
    except SQLiteQueryTimeout:
        # Query berhasil dibunuh paksa karena kelamaan
        return False, "TimeoutError: Query execution took too long (killed by progress handler)"
    except Exception as e:
        # Error SQL biasa (syntax error, kolom tidak ada, dll)
        return False, f"{type(e).__name__}: {str(e)[:200]}"

def extract_sql(text: str) -> str:
    """Ekstrak SQL dari output model — support <answer> tags, code fences, dan prose."""
    # 1. Cek tag <answer> (Format Qwen3 / SLM-SQL)
    m = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL | re.IGNORECASE)
    if m:
        sql = m.group(1).strip()
        sql = re.sub(r"```sql|```", "", sql).strip()
        return sql.rstrip(";")

    # 2. Cek ```sql ... ```
    if "```sql" in text.lower():
        m = re.search(r"```sql\s*(.+?)```", text, re.DOTALL | re.IGNORECASE)
        if m: return m.group(1).strip().rstrip(";")
        
    # 3. Cek ``` ... ``` biasa
    if "```" in text:
        m = re.search(r"```\s*(.+?)```", text, re.DOTALL)
        if m: return m.group(1).strip().rstrip(";")
        
    # 4. Cari SELECT / WITH langsung
    m = re.search(r"\b(SELECT|WITH)\b.+?(?:;|\Z)", text, re.DOTALL | re.IGNORECASE)
    if m: return m.group(0).strip().rstrip(";")
    
    return text.strip().rstrip(";")

def normalize_rows(rows) -> set:
    """Order-independent comparison."""
    if not rows: return set()
    try:
        return {tuple(str(c) if c is not None else "NULL" for c in r) for r in rows}
    except Exception:
        return {str(rows)}

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vllm-url",   default="http://localhost:3000/v1", help="URL vLLM OpenAI API")
    ap.add_argument("--model-name", default="/home2/nafis/model/Qwen3.5-0.8B/", help="Nama model yang di-serve di vLLM")
    ap.add_argument("--questions",  default="/home2/nafis/coba/minidev/MINIDEV/mini_dev_sqlite.jsonl")
    ap.add_argument("--limit",      type=int, default=0)
    ap.add_argument("--out",        default="/home2/nafis/coba/outputs/bird_vllm_results.jsonl")
    ap.add_argument("--disable-thinking", action="store_true", help="Kirim flag disable thinking untuk Qwen3")
    ap.add_argument("--db_content_index_path", type=str, default=None)
    args = ap.parse_args()

    # Inisialisasi OpenAI Client untuk vLLM
    client = openai.Client(
        base_url=args.vllm_url,
        api_key="EMPTY", 
        timeout=60.0     
    )

    # Load questions
    questions = []
    with open(args.questions) as f:
        for line in f:
            line = line.strip()
            if line: questions.append(json.loads(line))
    if args.limit > 0: questions = questions[:args.limit]
    logger.info(f"Loaded {len(questions)} questions")
    logger.info(f"Targeting vLLM at {args.vllm_url} with model '{args.model_name}'")

    # Output dir
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    # RESUME LOGIC: Load existing results & stats
    processed_ids = set()
    stats = {"total": 0, "correct": 0, "wrong": 0, "exec_error": 0, "gold_error": 0, "no_db": 0, "api_error": 0}
    by_diff = {}
    
    if Path(args.out).exists():
        with open(args.out, "r") as f:
            for line in f:
                line = line.strip()
                if not line: continue
                try:
                    res = json.loads(line)
                    q_id = res.get("question_id")
                    if q_id is not None:
                        processed_ids.add(q_id)
                    
                    # Reconstruct stats from existing file
                    stats["total"] += 1
                    status = res.get("status", "")
                    diff = res.get("difficulty", "?")
                    by_diff.setdefault(diff, {"total": 0, "correct": 0})
                    by_diff[diff]["total"] += 1
                    
                    if status == "correct":
                        stats["correct"] += 1
                        by_diff[diff]["correct"] += 1
                    elif status == "wrong":
                        stats["wrong"] += 1
                    elif status == "exec_error":
                        stats["exec_error"] += 1
                    elif status == "gold_error":
                        stats["gold_error"] += 1
                except json.JSONDecodeError:
                    # Skip corrupted/incomplete lines at the end of the file
                    continue
                    
        logger.info(f"Found {len(processed_ids)} already processed questions. Resuming...")

    # Open in append mode if resuming, otherwise write mode
    file_mode = "a" if processed_ids else "w"
    processed_this_run = 0
    t_start = time.time()

    with open(args.out, file_mode) as fout:
        for i, ex in enumerate(questions, 1):
            q_id = ex.get("question_id")
            
            # Skip if already processed in a previous run
            if q_id in processed_ids:
                continue
            
            stats["total"] += 1
            db_id      = ex["db_id"]
            question   = ex["question"]
            evidence   = ex.get("evidence", "")
            gold_sql   = ex["SQL"].strip().rstrip(";")
            difficulty = ex.get("difficulty", "?")

            by_diff.setdefault(difficulty, {"total": 0, "correct": 0})
            by_diff[difficulty]["total"] += 1

            db_path = DB_ROOT / db_id / f"{db_id}.sqlite"
            if not db_path.exists():
                logger.warning(f"DB tidak ditemukan: {db_path}")
                stats["no_db"] += 1
                continue

            # BUILD PROMPT
            try:
                db_info = generate_db_info_from_sqlite(str(db_path))
                result = build_schema(
                    db_file_path=str(db_path),
                    db_info=db_info,
                    question=question,
                    external_knowledge=evidence,
                    mode="inference",
                    source="bird",
                    value_limit_num=2,
                    db_content_index_path=args.db_content_index_path
                )
                user_msg = result["prompt"]
                # print(user_msg)
            except Exception as e:
                logger.error(f"Error building prompt for {db_id}: {e}")
                stats["api_error"] += 1 
                continue

            # HIT vLLM API
            try:
                extra_kwargs = {}
                if args.disable_thinking:
                    extra_kwargs["chat_template_kwargs"] = {"enable_thinking": False}

                response = client.chat.completions.create(
                    model=args.model_name,
                    messages=[{"role": "user", "content": user_msg}],
                    temperature=0.0, 
                    max_tokens=512,
                    extra_body=extra_kwargs if extra_kwargs else None
                )
                full_text = response.choices[0].message.content
                # print(full_text)
                pred_sql = extract_sql(full_text)
                # print(pred_sql)

            except Exception as e:
                logger.error(f"vLLM API Error pada question {i}: {e}")
                stats["api_error"] += 1
                continue

            row = {
                "question_id": q_id, "db_id": db_id, "difficulty": difficulty,
                "question": question, "evidence": evidence, "gold_sql": gold_sql, "pred_sql": pred_sql,
            }

            # Eksekusi & Evaluasi
            gold_ok, gold_rows = execute_sqlite(db_path, gold_sql)
            if not gold_ok:
                row["status"], row["gold_error"] = "gold_error", gold_rows
                stats["gold_error"] += 1
            else:
                pred_ok, pred_rows = execute_sqlite(db_path, pred_sql)
                if not pred_ok:
                    row["status"], row["error"] = "exec_error", pred_rows
                    stats["exec_error"] += 1
                elif normalize_rows(pred_rows) == normalize_rows(gold_rows):
                    row["status"] = "correct"
                    stats["correct"] += 1
                    by_diff[difficulty]["correct"] += 1
                else:
                    row["status"], row["pred_rows"], row["gold_rows"] = "wrong", str(pred_rows[:3]), str(gold_rows[:3])
                    stats["wrong"] += 1

            # Write to file and flush immediately to prevent data loss on crash
            fout.write(json.dumps(row) + "\n")
            fout.flush()
            processed_this_run += 1

            # Progress logging with accurate ETA for resumed runs
            if processed_this_run % 10 == 0:
                elapsed = time.time() - t_start
                exec_t  = stats["correct"] + stats["wrong"] + stats["exec_error"]
                acc     = stats["correct"] / max(exec_t, 1) * 100
                remaining = len(questions) - len(processed_ids) - processed_this_run
                speed = processed_this_run / elapsed if elapsed > 0 else 1
                eta     = (remaining / speed) / 60 if speed > 0 else 0
                logger.info(f"  {len(processed_ids) + processed_this_run}/{len(questions)}  acc={acc:.1f}%  correct={stats['correct']} wrong={stats['wrong']}  ETA={eta:.1f}min")

    # ─── Final Report ───
    elapsed = time.time() - t_start
    exec_t  = stats["correct"] + stats["wrong"] + stats["exec_error"]
    acc     = stats["correct"] / max(exec_t, 1) * 100

    logger.info(f"\n{'='*45}")
    logger.info(f"  BIRD-SQLITE RESULTS (vLLM API)")
    logger.info(f"{'='*45}")
    logger.info(f"  Total questions  : {stats['total']}")
    logger.info(f"  Eligible (exec)  : {exec_t}")
    logger.info(f"  CORRECT          : {stats['correct']} ({acc:.1f}%)")
    logger.info(f"  WRONG            : {stats['wrong']}")
    logger.info(f"  EXEC ERROR       : {stats['exec_error']}")
    logger.info(f"  API/PROMPT ERROR : {stats['api_error']}")
    logger.info(f"  GOLD ERROR       : {stats['gold_error']}")
    logger.info(f"  NO DB            : {stats['no_db']}")
    logger.info(f"{'='*45}")
    logger.info(f"  By difficulty:")
    for d in ["simple", "moderate", "challenging"]:
        if d in by_diff:
            dacc = by_diff[d]["correct"] / max(by_diff[d]["total"], 1) * 100
            logger.info(f"    {d:12s}: {by_diff[d]['correct']:3d}/{by_diff[d]['total']:3d} ({dacc:.1f}%)")
    logger.info(f"{'='*45}")
    logger.info(f"  Elapsed : {elapsed/60:.1f} min")
    logger.info(f"  Output  : {args.out}")

if __name__ == "__main__":
    sys.exit(main())