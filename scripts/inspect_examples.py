"""Read-only tour of the school split. Run from the repository root with Python 3."""
import json
from report_labels import QWEN
from pathlib import Path


def load(path):
    records = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    indexed = {r["id"]: r for r in records}
    if len(indexed) != len(records):
        raise ValueError(f"Repeated id in {path}")
    return indexed


def only_missing_actions(expected, command):
    """Compare the complete JSON after dropping only the nested action names."""
    if expected["intent"] != "list" or not expected["items"]:
        return False
    items = [{k: v for k, v in item.items() if k != "intent"} for item in expected["items"]]
    return command == {**expected, "items": items}


def main():
    gold = load("data/dataset-v2/school.jsonl")
    methods = {
        "grammar": "Правила v2", "main": "RuBERT v1", "hybrid": "Гибрид v1",
        "candidate": "Гибрид v2", **QWEN,
    }
    predictions = {}
    print(f"Учебные задания v2 · всего {len(gold)}")
    print(f"{'Система':32} {'Действие':>10} {'Команда':>10} {'Ответ':>8}")
    for method, name in methods.items():
        rows = load(f"results/v2/school-{method}.jsonl")
        if rows.keys() != gold.keys():
            raise ValueError(f"Mismatched ids for {method}")
        predictions[method] = rows
        actions = commands = answers = 0
        for key, target in gold.items():
            command = rows[key].get("command", {})
            actions += command.get("intent") == target["command"]["intent"]
            commands += command == target["command"]
            answers += rows[key]["result"] == target["result"]
        if method in ("q1", "q2"):
            actions = commands = "—"
        print(f"{name:32} {actions:>10} {commands:>10} {answers:>8}")

    missing = [key for key, target in gold.items()
               if only_missing_actions(target["command"], predictions["q4"][key].get("command"))]
    print(f"\nQwen со словарём и решателем. Пропущены только действия внутри списка ({len(missing)})")
    print(", ".join(missing))
    for key, selected in [("irk-3", ["hybrid", "candidate"]), ("ilim-14.1", ["candidate"]),
                          ("nn-1.3.down", ["q4"])]:
        print(f"\n{key} · {gold[key]['text']}")
        print("Эталон", gold[key]["command"])
        for method in selected:
            row = predictions[method][key]
            print(methods[method], row.get("command"), "→", row["result"])


if __name__ == "__main__":
    main()
