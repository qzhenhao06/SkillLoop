"""读取项目中的 YAML 提示词文件。"""

from pathlib import Path

import yaml


PROMPT_DIR = Path(__file__).resolve().parent


def load_prompt(file_name: str) -> dict:
    """读取指定 YAML 文件并返回其中的字典内容。"""

    prompt_path = PROMPT_DIR / file_name
    with prompt_path.open("r", encoding="utf-8") as prompt_file:
        return yaml.safe_load(prompt_file)
