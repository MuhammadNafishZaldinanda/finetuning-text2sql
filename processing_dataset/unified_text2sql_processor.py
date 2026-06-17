import json
import os
import shutil
import sqlite3
import re
import random
import argparse
from collections import OrderedDict
from pathlib import Path
from tqdm import tqdm
import ijson

# NLP & Search
os.environ["OPENAI_API_KEY"] = "dummy_key_for_pyserini_local_search"
from nltk.tokenize import word_tokenize
from nltk import ngrams
from pyserini.search.lucene import LuceneSearcher

# Timeout for index building
try:
    from func_timeout import func_set_timeout
    EXECUTE_SQL_TIMEOUT = 3600
except ImportError:
    def func_set_timeout(timeout):
        def decorator(func):
            return func
        return decorator
    EXECUTE_SQL_TIMEOUT = 3600

# CONSTANTS & TEMPLATES
SQL_RESERVED_WORDS = {'IDENTIFIED', 'FOREIGN', 'CONSTRAINT', 'USER', 'POSITION', 'DESCRIBE', 'CHECK', 'RECURSIVE', 'REAL', 'CONTINUE', 'GLOBAL', 'RLIKE', 'INSENSITIVE', 'BOOLEAN', 'CHAR', 'ROLE', 'CASE', 'SCHEMA', 'CLOB', 'RESIGNAL', 'ROW', 'DEC', 'TOP', 'EXCEPT', 'SENSITIVE', 'OUT', 'RENAME', 'READS', 'BLOB', 'INT', 'EXTERNAL', 'LOCALTIMESTAMP', 'DECLARE', 'DO', 'AS', 'OVER', 'CONDITION', 'SELECT', 'SAVEPOINT', 'WITHIN', 'ELSEIF', 'UNLOCK', 'DATABASE', 'TRIGGER', 'ACCESS', 'FALSE', 'BREAK', 'ITERATE', 'SMALLINT', 'ASC', 'YEAR', 'DELETE', 'ROLLBACK', 'ON', 'ESCAPE', 'CREATE', 'MONTH', 'SPECIFIC', 'SESSION', 'SQLSTATE', 'HOLD', 'SET', 'EXPLAIN', 'RETURN', 'ROWNUM', 'BINARY', 'SYSDATE', 'SQLWARNING', 'EXTEND', 'CAST', 'FOR', 'TERMINATED', 'VIEW', 'TRAILING', 'HOUR', 'VARYING', 'RESTRICT', 'RIGHT', 'DISTINCT', 'JOIN', 'UNKNOWN', 'VALUES', 'TABLE', 'OR', 'DOUBLE', 'DROP', 'COMMIT', 'PRECISION', 'LANGUAGE', 'START', 'INTERSECT', 'IGNORE', 'NULL', 'CURRENT_DATE', 'LOCK', 'INTO', 'NEW', 'DESC', 'STATIC', 'MODIFIES', 'GRANT', 'VALUE', 'LIMIT', 'MODULE', 'DATE', 'LOCALTIME', 'PERCENT', 'REPEAT', 'FULL', 'USAGE', 'ORDER', 'WHEN', 'PRIMARY', 'BETWEEN', 'CURSOR', 'DECIMAL', 'HAVING', 'IF', 'FILTER', 'INDEX', 'ILIKE', 'VARCHAR', 'EXEC', 'USING', 'ROWS', 'PLACING', 'WHILE', 'EXECUTE', 'EACH', 'LEFT', 'FLOAT', 'COLLATE', 'CURRENT_TIME', 'OPEN', 'RANGE', 'CROSS', 'FUNCTION', 'TIME', 'BOTH', 'NOT', 'CONVERT', 'NCHAR', 'KEY', 'DEFAULT', 'LIKE', 'ANALYZE', 'EXISTS', 'IN', 'BIT', 'INOUT', 'SUM', 'NUMERIC', 'AFTER', 'LEAVE', 'INSERT', 'TO', 'COUNT', 'THEN', 'BEFORE', 'OUTER', 'COLUMN', 'ONLY', 'END', 'PROCEDURE', 'OFFSET', 'ADD', 'INNER', 'RELEASE', 'FROM', 'DAY', 'NO', 'CALL', 'BY', 'LOCAL', 'ZONE', 'TRUE', 'EXIT', 'LEADING', 'INTEGER', 'MERGE', 'OLD', 'AVG', 'MIN', 'SQL', 'LOOP', 'SIGNAL', 'REFERENCES', 'MINUTE', 'UNIQUE', 'GENERATED', 'ALL', 'MATCH', 'CASCADE', 'UNION', 'COMMENT', 'FETCH', 'UNDO', 'UPDATE', 'WHERE', 'ELSE', 'PARTITION', 'BIGINT', 'CHARACTER', 'CURRENT_TIMESTAMP', 'ALTER', 'INTERVAL', 'REVOKE', 'CONNECT', 'WITH', 'TIMESTAMP', 'GROUP', 'BEGIN', 'CURRENT', 'REGEXP', 'NATURAL', 'SOME', 'SQLEXCEPTION', 'MAX', 'SUBSTRING', 'OF', 'AND', 'REPLACE', 'IS'}
SPECIAL_CHARS_PATTERN = re.compile(r'[^a-zA-Z0-9_]')

INPUT_PROMPT_TEMPLATE = '''Task Overview:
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

Take a deep breath and think step by step to find the correct SQL query.'''


# HELPER FUNCTIONS (INDEX BUILDING)
def get_cursor_from_path(sqlite_path):
    try:
        if not os.path.exists(sqlite_path):
            print(f"Opening a new connection {sqlite_path}")
        connection = sqlite3.connect(sqlite_path, check_same_thread=False)
    except Exception as e:
        print(sqlite_path)
        raise e
    connection.text_factory = lambda b: b.decode(errors="ignore")
    return connection.cursor()

@func_set_timeout(EXECUTE_SQL_TIMEOUT)
def execute_sql(cursor, sql):
    cursor.execute(sql)
    return cursor.fetchall()

def remove_contents_of_a_folder(index_path):
    os.makedirs(index_path, exist_ok=True)
    for filename in os.listdir(index_path):
        file_path = os.path.join(index_path, filename)
        try:
            if os.path.isfile(file_path) or os.path.islink(file_path):
                os.unlink(file_path)
            elif os.path.isdir(file_path):
                shutil.rmtree(file_path)
        except Exception as e:
            print(f'Failed to delete {file_path}. Reason: {e}')

def is_number(s):
    try:
        float(s)
        return True
    except ValueError:
        return False

def build_content_index(db_file_path, index_path):
    cursor = get_cursor_from_path(db_file_path)
    results = execute_sql(cursor, "SELECT name FROM sqlite_master WHERE type='table';")
    table_names = [result[0] for result in results]
    all_column_contents = []
    
    for table_name in table_names:
        if table_name == "sqlite_sequence":
            continue
        results = execute_sql(cursor, f"SELECT name FROM PRAGMA_TABLE_INFO('{table_name}')")
        column_names_in_one_table = [result[0] for result in results]
        
        for column_name in column_names_in_one_table:
            try:
                results = execute_sql(cursor, f"SELECT DISTINCT `{column_name}` FROM `{table_name}` WHERE `{column_name}` IS NOT NULL;")
                column_contents = [result[0] for result in results if isinstance(result[0], str) and not is_number(result[0])]

                for c_id, column_content in enumerate(column_contents):
                    if len(column_content) != 0 and len(column_content) <= 40:
                        all_column_contents.append({
                            "id": "{}-**-{}-**-{}".format(table_name, column_name, c_id),
                            "contents": column_content
                        })
            except Exception as e:
                print(str(e))

    os.makedirs('./data/temp_db_index', exist_ok=True)
    with open("./data/temp_db_index/contents.json", "w") as f:
        f.write(json.dumps(all_column_contents, indent=2, ensure_ascii=True))

    cmd = f'python -m pyserini.index.lucene --collection JsonCollection --input ./data/temp_db_index --index "{index_path}" --generator DefaultLuceneDocumentGenerator --threads 16 --storePositions --storeDocvectors --storeRaw'
    d = os.system(cmd)
    print(f"Index build status: {d}")
    os.remove("./data/temp_db_index/contents.json")

# HELPER FUNCTIONS (DATASET PROCESSING & INFERENCE)
def load_json_file(file):
    dataset = []
    with open(file, 'r', encoding='utf-8') as f:
        objects = ijson.items(f, 'item')
        for obj in tqdm(objects, desc=f"Loading {file}"):
            dataset.append(obj)
    return dataset

def generate_db_info_from_sqlite(db_file_path):
    """
    Membaca struktur database langsung dari file .sqlite 
    dengan penanganan error yang robust terhadap perbedaan casing atau nilai None.
    """
    conn = sqlite3.connect(db_file_path)
    cursor = conn.cursor()
    
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';")
    tables = [row[0] for row in cursor.fetchall()]
    
    db_info = {
        "db_id": Path(db_file_path).stem,
        "table_names_original": tables,
        "table_names": tables, 
        "column_names_original": [],
        "column_names": [],
        "column_types": [],
        "primary_keys": [],
        "foreign_keys": []
    }
    
    global_col_idx = 0
    table_to_col_range = {} 
    
    for table_idx, table_name in enumerate(tables):
        cursor.execute(f"PRAGMA table_info(`{table_name}`);")
        columns = cursor.fetchall()
        table_to_col_range[table_name] = []
        
        for col in columns:
            col_name = col[1]
            col_type = col[2]
            
            if col_name is None:
                continue
                
            db_info["column_names_original"].append([table_idx, col_name])
            db_info["column_names"].append([table_idx, col_name])
            db_info["column_types"].append(col_type)
            table_to_col_range[table_name].append(global_col_idx)
            
            if col[5] == 1:
                db_info["primary_keys"].append(global_col_idx)
            global_col_idx += 1
            
        cursor.execute(f"PRAGMA foreign_key_list(`{table_name}`);")
        fks = cursor.fetchall()
        for fk in fks:
            source_col_name = fk[3]
            target_table_name = fk[2]
            target_col_name = fk[4]
            
            if source_col_name is None or target_table_name is None or target_col_name is None:
                continue
            
            source_col_local_idx = next((i for i, c in enumerate(columns) if c[1] and c[1].lower() == source_col_name.lower()), None)
            if source_col_local_idx is None:
                continue 
            
            source_col_global_idx = table_to_col_range[table_name][source_col_local_idx]
            
            actual_target_table_name = next((t for t in tables if t and t.lower() == target_table_name.lower()), None)
            
            if actual_target_table_name is None or actual_target_table_name not in table_to_col_range:
                continue 
                
            cursor.execute(f"PRAGMA table_info(`{actual_target_table_name}`);")
            target_cols = cursor.fetchall()
            
            target_col_local_idx = next((i for i, c in enumerate(target_cols) if c[1] and c[1].lower() == target_col_name.lower()), None)
            
            if target_col_local_idx is not None:
                target_col_global_idx = table_to_col_range[actual_target_table_name][target_col_local_idx]
                db_info["foreign_keys"].append([source_col_global_idx, target_col_global_idx])

    conn.close()
    return db_info

def needs_backticks(identifier):
    if identifier.upper() in SQL_RESERVED_WORDS:
        return True
    if SPECIAL_CHARS_PATTERN.search(identifier):
        return True
    return False

def format_identifier(identifier):
    if needs_backticks(identifier):
        return f'`{identifier}`'
    return identifier

def sample_table_values(db_file_dir, table_names, limit_num):
    db_values_dict = dict()
    conn = sqlite3.connect(db_file_dir)
    cursor = conn.cursor()

    for table_name in table_names:
        cursor.execute(f"PRAGMA table_info(`{table_name}`);")
        columns = cursor.fetchall()
        column_names = [column[1] for column in columns]

        for column_name in column_names:
            query = f"""
            SELECT `{column_name}` 
            FROM (
                SELECT DISTINCT `{column_name}` 
                FROM `{table_name}` 
                WHERE `{column_name}` IS NOT NULL and `{column_name}` != ''
            ) AS unique_values
            LIMIT {limit_num};
            """
            cursor.execute(query)
            values = [value[0] for value in cursor.fetchall()]

            for idx in range(len(values)):
                if isinstance(values[idx], str):
                    values[idx] = values[idx][:40]

            if len(values) > 0:
                db_values_dict[f"{table_name}.{column_name}".lower()] = values

    cursor.close()
    conn.close()
    return db_values_dict

def calculate_substring_match_percentage(query, target):
    query = query.lower()
    target = target.lower()
    substrings = []
    for i in range(len(query)):
        for j in range(i + 1, len(query) + 1):
            substrings.append(query[i:j])
    max_matched_substring_len = max([len(substring) for substring in substrings if substring in target], default=0)
    return max_matched_substring_len / len(query) if len(query) > 0 else 0.0

def retrieve_relevant_hits(searcher, queries):
    queries = list(dict.fromkeys(queries))
    q_ids = [f"{idx}" for idx in range(len(queries))]
    query2hits = dict()
    search_results = searcher.batch_search(queries, q_ids, k=10, threads=60)

    for query, q_id in zip(queries, q_ids):
        hits = search_results.get(q_id, [])
        reconstructed_hits = []
        seen_docids = set()
        
        for hit in hits:
            if hit.docid not in seen_docids:
                seen_docids.add(hit.docid)
                try:
                    raw_json = searcher.doc(hit.docid).get("raw")
                    if raw_json:
                        hit_dict = json.loads(raw_json)
                        reconstructed_hits.append(hit_dict)
                    else:
                        reconstructed_hits.append({"id": hit.docid, "contents": hit.contents})
                except Exception:
                    reconstructed_hits.append({"id": hit.docid, "contents": hit.contents})
                    
        query2hits[query] = reconstructed_hits
    return query2hits

def retrieve_question_related_db_values(hits, question):
    high_score_hits = []
    for idx, hit in enumerate(hits):
        parts = hit["id"].split("-**-")
        if len(parts) == 3:
            table_name, column_name, c_id = parts
            score = calculate_substring_match_percentage(hit["contents"], question)
            if score > 0.85:
                high_score_hits.append({
                    "table_dot_column_lower_case": f"{table_name}.{column_name}".lower(),
                    "db_value": hit["contents"],
                    "score": score,
                    "index": idx,
                })
    
    high_score_hits = sorted(high_score_hits, key=lambda x: (x["score"], len(x["db_value"]), x["index"]), reverse=True)
    high_score_hits = high_score_hits[:20]
    
    relavant_db_values_dict = dict()
    for hit in high_score_hits:
        key = hit["table_dot_column_lower_case"]
        if key in relavant_db_values_dict:
            relavant_db_values_dict[key].append(hit["db_value"])
        else:
            relavant_db_values_dict[key] = [hit["db_value"]]
    return relavant_db_values_dict

def obtain_n_grams(sequence, max_n):
    tokens = word_tokenize(sequence)
    all_n_grams = []
    for n in range(1, max_n + 1):
        all_n_grams.extend([" ".join(gram) for gram in ngrams(tokens, n)])
    return all_n_grams

def obtain_pk_fk_column_idx(db_info):
    pk_fk_column_idx_list = []
    for primary_keys_idx in db_info["primary_keys"]:
        if isinstance(primary_keys_idx, int):
            pk_fk_column_idx_list.append(primary_keys_idx)
        elif isinstance(primary_keys_idx, list):
            pk_fk_column_idx_list.extend(primary_keys_idx)
    for (source_column_idx, target_column_idx) in db_info["foreign_keys"]:
        pk_fk_column_idx_list.append(source_column_idx)
        pk_fk_column_idx_list.append(target_column_idx)
    return pk_fk_column_idx_list

def deduplicate_dicts(dict_list):
    seen = set()
    unique_dicts = []
    for d in dict_list:
        dict_tuple = frozenset(d.items())
        if dict_tuple not in seen:
            seen.add(dict_tuple)
            unique_dicts.append(d)
    return unique_dicts

# CORE SCHEMA BUILDING LOGIC
def obtain_db_details(db_info, data_source, sampled_db_values_dict, relavant_db_values_dict, output_seq, mode, question):
    db_details = []
    assert len(db_info["column_names_original"]) == len(db_info["column_names"]) == len(db_info["column_types"])
    
    if mode == "train":
        used_column_idx_list = obtain_pk_fk_column_idx(db_info)
        
        # 1. Tangani jika output_seq (gold SQL) bernilai None
        safe_output_seq = (output_seq or "").lower()
        
        # 2. SELALU MASUK: Kolom yang benar-benar digunakan di jawaban SQL
        for column_idx, (inner_table_idx, column_name) in enumerate(db_info["column_names_original"]):
            if column_name.lower() in safe_output_seq:
                used_column_idx_list.append(column_idx)
        
        used_column_idx_list = list(set(used_column_idx_list))
        used_column_num = len(used_column_idx_list)
        all_column_idx_list = list(range(len(db_info["column_names_original"])))
        unused_column_idx_list = [idx for idx in all_column_idx_list if idx not in used_column_idx_list]
        
        # 3. NOISE INJECTION: Ambil sebagian kolom yang TIDAK terpakai secara acak
        if unused_column_idx_list:
            unused_column_prob = random.choice([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1])
            sample_size = int(unused_column_prob * len(unused_column_idx_list))
            max_column_num = 225
            
            if used_column_num > max_column_num:
                sample_size = 0
            elif used_column_num + sample_size > max_column_num:
                sample_size = max_column_num - used_column_num
            
            if sample_size > 0:
                used_column_idx_list.extend(random.sample(unused_column_idx_list, sample_size))
    else:
        # Mode Inference / Dev / Test: Masukkan SEMUA kolom (100%)
        used_column_idx_list = list(range(len(db_info["column_names_original"])))

    # Iterasi untuk membangun DDL setiap tabel
    for outer_table_idx, table_name in enumerate(db_info["table_names_original"]):
        column_info_list = []
        pk_columns = []
        fk_info = []
        column_comment_prob = random.choice([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1])

        for column_idx, ((inner_table_idx, column_name), (_, column_comment), column_type) in enumerate(zip(
            db_info["column_names_original"], db_info["column_names"], db_info["column_types"]
        )):
            if inner_table_idx == outer_table_idx:
                if column_idx not in used_column_idx_list:
                    continue

                # Kumpulkan nilai contoh (BM25 + Random Sample)
                column_values = []
                col_key = f"{table_name}.{column_name}".lower()
                
                if col_key in relavant_db_values_dict:
                    column_values.extend(relavant_db_values_dict[col_key])
                if col_key in sampled_db_values_dict:
                    column_values.extend(sampled_db_values_dict[col_key])
                
                # Hapus duplikat dan batasi maksimal 6 contoh
                column_values = list(dict.fromkeys(column_values))[:6]

                # PERBAIKAN 2: Tangani jika column_comment bernilai None (Penyebab utama error sebelumnya)
                safe_comment = column_comment if column_comment is not None else ""

                # Format string kolom berdasarkan tipe data source
                if data_source == "synthetic":
                    if random.random() < column_comment_prob:
                        column_info = f'    {format_identifier(column_name)} {column_type}, -- {safe_comment}'
                        if len(column_values) > 0:
                            column_info += f", example: {column_values}"
                    else:
                        column_info = f'    {format_identifier(column_name)} {column_type},'
                        if len(column_values) > 0:
                            column_info += f" -- example: {column_values}"
                else:
                    # Cek apakah komentar sama dengan nama kolom atau kosong
                    if column_name.lower() in [safe_comment.lower(), safe_comment.lower().replace(" ", "_"), safe_comment.lower().replace("_", " ")] or safe_comment.strip() == "":
                        column_info = f'    {format_identifier(column_name)} {column_type},'
                        if len(column_values) > 0:
                            column_info += f" -- example: {column_values}"
                    else:
                        column_info = f'    {format_identifier(column_name)} {column_type}, -- {safe_comment}'
                        if len(column_values) > 0:
                            column_info += f", example: {column_values}"
                
                column_info_list.append(column_info)
                
                # Kumpulkan informasi Primary Key
                for primary_keys_idx in db_info["primary_keys"]:
                    if isinstance(primary_keys_idx, int) and column_idx == primary_keys_idx:
                        pk_columns.append(column_name)
                    elif isinstance(primary_keys_idx, list) and column_idx in primary_keys_idx:
                        pk_columns.append(column_name)

                # Kumpulkan informasi Foreign Key
                for (source_column_idx, target_column_idx) in db_info["foreign_keys"]:
                    if column_idx == source_column_idx:
                        source_table_name = db_info["table_names_original"][db_info["column_names_original"][source_column_idx][0]]
                        source_column_name = db_info["column_names_original"][source_column_idx][1]
                        target_table_name = db_info["table_names_original"][db_info["column_names_original"][target_column_idx][0]]
                        target_column_name = db_info["column_names_original"][target_column_idx][1]
                        fk_info.append(f'    CONSTRAINT fk_{source_table_name.lower().replace(" ", "_")}_{source_column_name.lower().replace(" ", "_")} FOREIGN KEY ({format_identifier(source_column_name)}) REFERENCES {format_identifier(target_table_name)} ({format_identifier(target_column_name)}),')
        
        # Rakit DDL Tabel
        if len(column_info_list) > 0:
            pk_columns = list(OrderedDict.fromkeys(pk_columns))
            pk_info = ['    PRIMARY KEY (' + ', '.join([f'{format_identifier(c)}' for c in pk_columns]) + '),'] if pk_columns else []
            fk_info = list(OrderedDict.fromkeys(fk_info))

            table_ddl = f'CREATE TABLE {format_identifier(table_name)} (\n'
            table_ddl += "\n".join(column_info_list + pk_info + fk_info)
            
            # Hapus koma terakhir jika ada sebelum penutup kurung
            if table_ddl.rstrip().endswith(","):
                table_ddl = table_ddl.rstrip()[:-1]
            table_ddl += "\n);"
            
            db_details.append(table_ddl)

    # Acak urutan tabel hanya saat training untuk meningkatkan diversitas
    if mode == "train":
        random.shuffle(db_details)

    return "\n\n".join(db_details)


# FUNGSI UTAMA: BUILD SCHEMA
def build_schema(db_file_path, db_info, question, external_knowledge="", mode="inference", source="spider", value_limit_num=2, db_content_index_path=None):
    evidence_str = f"{external_knowledge.strip()}\n" if external_knowledge and external_knowledge.strip() else ""
    full_question_for_retrieval = f"{external_knowledge}\n{question}" if external_knowledge.strip() else question
    
    sampled_db_values_dict = sample_table_values(db_file_path, db_info["table_names_original"], value_limit_num)
    
    relavant_db_values_dict = {}
    if db_content_index_path and os.path.exists(db_content_index_path):
        db_id = db_info.get("db_id", os.path.basename(os.path.dirname(db_file_path)))
        index_path = os.path.join(db_content_index_path, db_id)
        
        if os.path.exists(index_path):
            searcher = LuceneSearcher(index_path)
            queries = obtain_n_grams(full_question_for_retrieval, 8) + [full_question_for_retrieval]
            queries = list(dict.fromkeys(queries))
            
            hits_dict = retrieve_relevant_hits(searcher, queries)
            hits = []
            for q in queries:
                hits.extend(hits_dict.get(q, []))
            hits = deduplicate_dicts(hits)
            relavant_db_values_dict = retrieve_question_related_db_values(hits, full_question_for_retrieval)

    output_seq = "" if mode in ["inference", "dev", "test"] else "dummy_gold_sql" 
    
    db_details = obtain_db_details(
        db_info=db_info,
        data_source=source,
        sampled_db_values_dict=sampled_db_values_dict,
        relavant_db_values_dict=relavant_db_values_dict,
        output_seq=output_seq,
        mode=mode,
        question=full_question_for_retrieval
    )

    prompt = INPUT_PROMPT_TEMPLATE.format(
        db_details=db_details,
        evidence=evidence_str,
        question=question
    )

    return {
        "db_details": db_details,
        "prompt": prompt,
        "sampled_values": sampled_db_values_dict,
        "retrieved_values": relavant_db_values_dict
    }


# CLI ENTRY POINT
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unified Text2SQL Data Processor")
    parser.add_argument("--task", type=str, required=True, choices=["build_index", "process_dataset"], help="Task to perform")
    
    parser.add_argument("--db_path", type=str, help="Path to databases folder")
    parser.add_argument("--index_path_prefix", type=str, help="Path to save indexes")
    
    parser.add_argument("--input_data_file", type=str, help="Input JSON dataset file")
    parser.add_argument("--output_data_file", type=str, help="Output JSON dataset file")
    parser.add_argument("--tables", type=str, help="Path to tables.json")
    parser.add_argument("--source", type=str, help="Dataset source (spider, bird, synthetic, etc.)")
    parser.add_argument("--mode", type=str, choices=["train", "dev", "test", "inference"], help="Processing mode")
    parser.add_argument("--value_limit_num", type=int, default=2, help="Number of sampled values per column")
    parser.add_argument("--db_content_index_path", type=str, help="Path to pre-built BM25 indexes")
    
    args = parser.parse_args()
    random.seed(42)

    if args.task == "build_index":
        print("=== Starting Content Index Building ===")
        assert args.db_path and args.index_path_prefix, "db_path and index_path_prefix are required for build_index"
        remove_contents_of_a_folder(args.index_path_prefix)
        
        db_ids = os.listdir(args.db_path)
        for db_id in tqdm(db_ids, desc="Building Indexes"):
            db_file_path = os.path.join(args.db_path, db_id, db_id + ".sqlite")
            if os.path.exists(db_file_path) and os.path.isfile(db_file_path):
                build_content_index(db_file_path, os.path.join(args.index_path_prefix, db_id))
            else:
                print(f"Skipping: {db_file_path} does not exist.")
        print("=== Index Building Complete ===")

    # if args.task == "build_index":
    #     print("=== Starting Content Index Building ===")
    #     assert args.db_path and args.index_path_prefix, "db_path and index_path_prefix are required for build_index"
        
    #     target_db_ids = None
    #     # Jika dataset diberikan, ambil hanya db_id yang benar-benar dipakai
    #     if args.input_data_file and os.path.exists(args.input_data_file):
    #         print(f"📖 Extracting unique db_ids from {args.input_data_file}...")
    #         target_db_ids = set()
    #         with open(args.input_data_file, 'r', encoding='utf-8') as f:
    #             for obj in ijson.items(f, 'item'):
    #                 db_id = obj.get("db_id")
    #                 if db_id:
    #                     target_db_ids.add(db_id)
    #         target_db_ids = list(target_db_ids)
    #         print(f"✅ Ditemukan {len(target_db_ids)} database unik yang akan di-index.")
            
    #     remove_contents_of_a_folder(args.index_path_prefix)
        
    #     # Tentukan database mana yang akan diproses
    #     db_ids = target_db_ids if target_db_ids else os.listdir(args.db_path)
    #     if not target_db_ids:
    #         print("⚠️ Tidak ada --input_data_file diberikan. Membangun index untuk SEMUA database di folder.")
            
    #     for db_id in tqdm(db_ids, desc="Building Indexes"):
    #         db_file_path = os.path.join(args.db_path, db_id, db_id + ".sqlite")
    #         if os.path.exists(db_file_path) and os.path.isfile(db_file_path):
    #             build_content_index(db_file_path, os.path.join(args.index_path_prefix, db_id))
    #         else:
    #             print(f"⏭️ Skipping (tidak ditemukan): {db_file_path}")
                
    #     print("=== Index Building Complete ===")

    elif args.task == "process_dataset":
        print("=== Starting Dataset Processing ===")
        assert all([args.input_data_file, args.output_data_file, args.db_path, args.tables, args.source, args.mode]), "Missing required arguments for process_dataset"
        
        dataset = load_json_file(args.input_data_file)
        tables_data = load_json_file(args.tables)
        
        used_db_ids = list(set([data["db_id"] for data in dataset]))
        db_id2sampled_db_values = {}
        db_id2db_info = {}
        
        print("Pre-loading DB info and sampled values...")
        for db_info in tqdm(tables_data, desc="Pre-loading DB info"):
            db_id = db_info["db_id"]
            if db_id not in used_db_ids:
                continue
            db_file = os.path.join(args.db_path, db_id, db_id + ".sqlite")
            if os.path.exists(db_file):
                
                # CATATAN: Tipe data (column_types) TIDAK DIUBAH. 
                # Script akan sepenuhnya menggunakan apa yang sudah ada di tables.json.
                
                db_id2sampled_db_values[db_id] = sample_table_values(db_file, db_info["table_names_original"], args.value_limit_num)
                db_id2db_info[db_id] = db_info

        ek_key = "external_knowledge"
        if args.source == "spider":
            output_key = "query"
            for data in dataset: data[ek_key] = ""
        elif args.source == "bird":
            output_key = "query" if args.mode == "train" else "SQL"
            ek_key = "evidence"
        else:
            output_key = "query"
            for data in dataset: data[ek_key] = ""

        new_dataset = []
        batch_size = 20000
        sliced_datasets = [dataset[i: i+batch_size] for i in range(0, len(dataset), batch_size)]
        
        db_id2searcher = {}
        if args.db_content_index_path:
            batch_db_ids = list(set([data["db_id"] for data in dataset]))
            for db_id in batch_db_ids:
                index_path = os.path.join(args.db_content_index_path, db_id)
                if os.path.exists(index_path):
                    db_id2searcher[db_id] = LuceneSearcher(index_path)

        for batch_idx, batch_dataset in enumerate(sliced_datasets):
            print(f"Processing batch: {batch_idx+1}/{len(sliced_datasets)}")
            
            db_id2relevant_hits = {}
            if args.db_content_index_path and db_id2searcher:
                db_id2queries = {}
                for data in batch_dataset:
                    q_text = f"{data.get(ek_key, '')}\n{data['question']}".strip()
                    queries = obtain_n_grams(q_text, 8) + [q_text]
                    queries = list(set(queries))
                    db_id = data["db_id"]
                    if db_id not in db_id2queries:
                        db_id2queries[db_id] = []
                    db_id2queries[db_id].extend(queries)
                
                for db_id, queries in tqdm(db_id2queries.items(), desc="Retrieving BM25 hits"):
                    if db_id in db_id2searcher:
                        hits_dict = retrieve_relevant_hits(db_id2searcher[db_id], list(set(queries)))
                        hits = []
                        for q in list(set(queries)):
                            hits.extend(hits_dict.get(q, []))
                        db_id2relevant_hits[db_id] = deduplicate_dicts(hits)

            for data in tqdm(batch_dataset, desc="Formatting prompts"):
                q_text = f"{data.get(ek_key, '')}\n{data['question']}".strip()
                db_id = data["db_id"]
                
                schema_result = build_schema(
                    db_file_path=os.path.join(args.db_path, db_id, db_id + ".sqlite"),
                    db_info=db_id2db_info[db_id],
                    question=data["question"],
                    external_knowledge=data.get(ek_key, ""),
                    mode=args.mode,
                    source=args.source,
                    value_limit_num=args.value_limit_num,
                    db_content_index_path=args.db_content_index_path
                )
                
                if db_id in db_id2relevant_hits:
                    rel_vals = retrieve_question_related_db_values(db_id2relevant_hits[db_id], q_text)
                    schema_result["db_details"] = obtain_db_details(
                        db_info=db_id2db_info[db_id],
                        data_source=args.source,
                        sampled_db_values_dict=db_id2sampled_db_values[db_id],
                        relavant_db_values_dict=rel_vals,
                        output_seq="" if args.mode in ["inference", "dev", "test"] else data.get(output_key, ""),
                        mode=args.mode,
                        question=q_text
                    )
                    evidence_str = f"{data.get(ek_key, '').strip()}\n" if data.get(ek_key, "").strip() else ""
                    schema_result["prompt"] = INPUT_PROMPT_TEMPLATE.format(
                        db_engine="SQLite",
                        db_details=schema_result["db_details"],
                        evidence=evidence_str,
                        question=data["question"]
                    )

                new_dataset.append({
                    # "db_id": db_id,
                    # "question": data["question"],
                    # "external_knowledge": data.get(ek_key, ""),
                    "input_seq": schema_result["prompt"],
                    "output_seq": data.get(output_key, ""),
                    # "db_details": schema_result["db_details"]
                })

        with open(args.output_data_file, "w", encoding="utf-8") as f:
            json.dump(new_dataset, f, indent=2, ensure_ascii=False)
        print(f"=== Dataset Processing Complete. Saved to {args.output_data_file} ===")