import os
from pathlib import Path
from src import config
from src.utils import logger

def load_prompt(filename: str, default_content: str) -> str:
    """
    Loads prompt content from config.PROMPTS_DIR / filename.
    If the directory or file doesn't exist, it creates them with default_content.
    If reading fails, returns default_content.
    """
    prompts_dir = Path(config.PROMPTS_DIR)
    file_path = prompts_dir / filename
    
    try:
        # Ensure the directory exists
        if not prompts_dir.exists():
            prompts_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Created prompts directory at {prompts_dir}")
            
        # If the file does not exist, initialize it with default_content
        if not file_path.exists():
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(default_content.strip())
            logger.info(f"Initialized default prompt file at {file_path}")
            return default_content.strip()
            
        # Read from file
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read().strip()
            return content
    except Exception as e:
        logger.error(f"Error reading prompt file {filename}: {e}. Using hardcoded default.")
        return default_content.strip()
