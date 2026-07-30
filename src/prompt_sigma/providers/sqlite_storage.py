import sqlite3
import json
from typing import List, Optional
from prompt_sigma.core.interfaces import StorageProtocol, EvalRun, EvalScore

class SQLiteStorageProvider:
    """SQLite implementation of the StorageProtocol."""
    
    def __init__(self, db_url: str):
        # db_url usually looks like 'sqlite:///./prompt_sigma.db'
        # We need to extract the path.
        self.db_path = db_url.replace("sqlite:///", "")
        self._init_db()
        
    def _init_db(self):
        """Initializes the database schema."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS eval_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    version_id TEXT NOT NULL,
                    prompt_hash TEXT NOT NULL,
                    model TEXT NOT NULL,
                    temperature REAL NOT NULL,
                    eval_scores_json TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            conn.commit()

    async def save_eval_run(self, run: EvalRun) -> None:
        """Saves a complete evaluation run into SQLite."""
        # Convert Pydantic models to JSON string for storage
        eval_scores_dict = {
            k: v.model_dump() for k, v in run.eval_scores.items()
        }
        eval_scores_json = json.dumps(eval_scores_dict)
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO eval_runs (version_id, prompt_hash, model, temperature, eval_scores_json)
                VALUES (?, ?, ?, ?, ?)
            ''', (run.version_id, run.prompt_hash, run.model, run.temperature, eval_scores_json))
            conn.commit()

    async def get_version_history(self, limit: int = 10) -> List[EvalRun]:
        """Fetches past evaluation runs."""
        runs = []
        with sqlite3.connect(self.db_path) as conn:
            # Return rows as dictionaries
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute('''
                SELECT version_id, prompt_hash, model, temperature, eval_scores_json
                FROM eval_runs
                ORDER BY created_at DESC
                LIMIT ?
            ''', (limit,))
            
            rows = cursor.fetchall()
            for row in rows:
                scores_dict = json.loads(row['eval_scores_json'])
                eval_scores = {
                    k: EvalScore(**v) for k, v in scores_dict.items()
                }
                runs.append(EvalRun(
                    version_id=row['version_id'],
                    prompt_hash=row['prompt_hash'],
                    model=row['model'],
                    temperature=row['temperature'],
                    eval_scores=eval_scores
                ))
                
        return runs
