import json

from src.config import logger, settings


def build_golden_set():
    settings.gold_dir.mkdir(parents=True, exist_ok=True)
    gold_path = settings.gold_dir / "gold_qa.jsonl"

    if not gold_path.exists():
        raise FileNotFoundError(f"gold_qa.jsonl not found at {gold_path}")

    items = []
    categories = {}
    with open(gold_path, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            items.append(item)
            cat = item.get("category", "unknown")
            categories[cat] = categories.get(cat, 0) + 1

    logger.info(f"Verified golden QA dataset with {len(items)} items at {gold_path}.")
    print(f"Golden dataset validated with {len(items)} items:")
    for cat, count in categories.items():
        print(f" - {cat}: {count}")


if __name__ == "__main__":
    build_golden_set()
