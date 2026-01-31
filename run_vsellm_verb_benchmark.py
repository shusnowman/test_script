import csv
import io
import os
from typing import List, Dict, Any, Optional, Tuple

import requests


def env(name: str) -> Optional[str]:
    value = os.getenv(name)
    if value is None:
        return None
    stripped = value.strip()
    return stripped if stripped else None


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

BASE_URL = env("OPENAI_BASE_URL") or env("VSELLM_BASE_URL")
API_URL = env("OPENAI_CHAT_COMPLETIONS_URL") or (
    f"{BASE_URL.rstrip('/')}/v1/chat/completions" if BASE_URL else None
)

TASKS_CSV_PATH = env("TASKS_CSV_PATH") or os.path.join(SCRIPT_DIR, "tasks_for_llm_verb.csv")
SYSTEM_PROMPT_PATH = env("SYSTEM_PROMPT_PATH") or os.path.join(SCRIPT_DIR, "system_prompt_verb.txt")

RESULTS_CSV_PATH = env("RESULTS_CSV_PATH") or os.path.join(SCRIPT_DIR, "results.csv")
RESULTS_TXT_PATH = env("RESULTS_TXT_PATH") or os.path.join(SCRIPT_DIR, "results.txt")

TASKS_LIMIT_ENV = env("TASKS_LIMIT")

MODELS = [
    m.strip()
    for m in (env("MODELS") or "yandex/gpt5.1-pro,GigaChat/GigaChat-2-Max,gpt-5").split(",")
    if m.strip()
]
TEMPERATURE = float(env("TEMPERATURE") or "0.3")
ATTEMPTS = int(env("ATTEMPTS") or "3")


def get_api_key() -> str:
    api_key = env("OPENAI_API_KEY") or env("VSELLM_API_KEY")
    if not api_key:
        raise RuntimeError("Не задан API ключ (OPENAI_API_KEY или VSELLM_API_KEY)")
    try:
        api_key.encode("ascii")
    except UnicodeEncodeError as error:
        raise RuntimeError("API ключ должен содержать только ASCII-символы") from error
    if any(char.isspace() for char in api_key):
        raise RuntimeError("API ключ не должен содержать пробелы или переводы строк")
    return api_key


def read_system_prompt(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        prompt = f.read().strip()
    if not prompt:
        raise ValueError("Системный промпт пустой")
    return prompt


def read_tasks(path: str) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()

    start_tasks_index = 0
    for index, line in enumerate(lines):
        if line.lstrip().startswith('"Определите') or line.lstrip().startswith("Определите"):
            start_tasks_index = index
            break

    content = "\n".join(lines[start_tasks_index:]) + "\n"
    reader = csv.reader(io.StringIO(content))

    tasks: List[Dict[str, str]] = []
    for row in reader:
        if len(row) < 2:
            continue
        question = row[0].strip()
        text = row[1].strip()
        if not text:
            continue
        tasks.append({"question": question, "text": text})

    if not tasks:
        raise ValueError("Не найдено ни одного задания в CSV")
    return tasks


def call_model(model: str, system_prompt: str, user_prompt: str) -> str:
    api_key = get_api_key()
    if not API_URL:
        raise RuntimeError(
            "Не задан URL API (OPENAI_CHAT_COMPLETIONS_URL или OPENAI_BASE_URL/VSELLM_BASE_URL)"
        )

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    data: Dict[str, Any] = {
        "model": model,
        "temperature": TEMPERATURE,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    response = requests.post(API_URL, json=data, headers=headers, timeout=60)
    response.raise_for_status()
    payload = response.json()
    choices = payload.get("choices") or []
    if not choices:
        raise RuntimeError("Пустой ответ модели")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if not isinstance(content, str):
        raise RuntimeError("Некорректный формат ответа модели")
    return content.strip()


def get_task_answers(model: str, system_prompt: str, task_text: str) -> List[str]:
    answers: List[str] = []
    for _ in range(ATTEMPTS):
        try:
            answers.append(call_model(model, system_prompt, task_text))
        except Exception as error:
            answers.append(f"ERROR: {error}")
    return answers


def build_results(
    system_prompt: str, tasks: List[Dict[str, str]]
) -> Tuple[List[str], List[List[str]]]:
    header: List[str] = ["question", "text"]
    for model in MODELS:
        for attempt in range(1, ATTEMPTS + 1):
            header.append(f"{model}_{attempt}")

    rows: List[List[str]] = []
    for task in tasks:
        question = task["question"]
        text = task["text"]
        row: List[str] = [question, text]
        for model in MODELS:
            row.extend(get_task_answers(model, system_prompt, text))
        rows.append(row)
    return header, rows


def write_results_csv(path: str, header: List[str], rows: List[List[str]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def write_results_txt(path: str, rows: List[List[str]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for index, row in enumerate(rows, start=1):
            question = row[0] if len(row) > 0 else ""
            text = row[1] if len(row) > 1 else ""
            f.write(f"=== {index} ===\n")
            f.write(f"Вопрос: {question}\n")
            f.write(f"Запрос: {text}\n")
            f.write("Результат:\n")
            offset = 2
            for model in MODELS:
                answers = row[offset : offset + ATTEMPTS]
                offset += ATTEMPTS
                f.write(f"{model}:\n")
                for attempt_index, answer in enumerate(answers, start=1):
                    f.write(f"{attempt_index}. {answer}\n")
            f.write("\n")


def load_data() -> Dict[str, Any]:
    system_prompt = read_system_prompt(SYSTEM_PROMPT_PATH)
    return {"system_prompt": system_prompt, "tasks": read_tasks(TASKS_CSV_PATH)}


def parse_tasks_limit(value: Optional[str]) -> Optional[int]:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    try:
        limit = int(stripped)
    except ValueError as error:
        raise ValueError("TASKS_LIMIT должен быть целым числом") from error
    if limit <= 0:
        raise ValueError("TASKS_LIMIT должен быть положительным")
    return limit


def main() -> None:
    data = load_data()
    system_prompt = data["system_prompt"]
    tasks = data["tasks"]
    limit = parse_tasks_limit(TASKS_LIMIT_ENV)
    if limit is not None:
        tasks = tasks[:limit]
    header, rows = build_results(system_prompt, tasks)
    write_results_csv(RESULTS_CSV_PATH, header, rows)
    write_results_txt(RESULTS_TXT_PATH, rows)
    print(RESULTS_CSV_PATH)
    print(RESULTS_TXT_PATH)


if __name__ == "__main__":
    main()
