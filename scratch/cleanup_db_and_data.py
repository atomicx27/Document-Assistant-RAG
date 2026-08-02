import os
import shutil
from pathlib import Path

def cleanup():
    base_dir = Path(__file__).resolve().parent.parent
    
    # 1. Clear chroma_db and chroma_db_eval directories
    db_dirs = ["chroma_db", "chroma_db_eval"]
    for db_dir in db_dirs:
        db_path = base_dir / db_dir
        if db_path.exists():
            print(f"Removing database directory: {db_path}")
            try:
                shutil.rmtree(db_path)
                print(f"Successfully removed {db_dir}")
            except Exception as e:
                print(f"Failed to remove {db_dir}: {e}")
        else:
            print(f"Database directory does not exist: {db_path}")
            
    # 2. Clear data directory contents
    data_dir = base_dir / "data"
    if data_dir.exists():
        print(f"Clearing files in data directory: {data_dir}")
        for item in data_dir.iterdir():
            try:
                if item.is_file():
                    print(f"Deleting file: {item}")
                    item.unlink()
                elif item.is_dir():
                    print(f"Deleting subdirectory: {item}")
                    shutil.rmtree(item)
            except Exception as e:
                print(f"Failed to delete {item}: {e}")
    else:
        print(f"Data directory does not exist: {data_dir}")
        data_dir.mkdir(parents=True, exist_ok=True)
        print(f"Created empty data directory: {data_dir}")
        
    # 3. Clear temporary/lock files in root if any
    temp_lock_file = base_dir / "~$G-Interview-Task.docx"
    if temp_lock_file.exists():
        try:
            print(f"Deleting temp lock file: {temp_lock_file}")
            temp_lock_file.unlink()
        except Exception as e:
            print(f"Failed to delete {temp_lock_file}: {e}")

    # 4. Clear evaluation_results.json if exists
    eval_results = base_dir / "evaluation_results.json"
    if eval_results.exists():
        try:
            print(f"Deleting evaluation results file: {eval_results}")
            eval_results.unlink()
        except Exception as e:
            print(f"Failed to delete {eval_results}: {e}")

if __name__ == "__main__":
    cleanup()
