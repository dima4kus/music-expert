"""Проверка на авторских примерах или разбор одного запроса."""
import json
import sys
from pathlib import Path
from solver import parse, solve


def check():
    cases = Path(__file__).resolve().parents[1] / "data" / "pilot.tsv"
    errors = []
    for n, line in enumerate(cases.read_text(encoding="utf-8").splitlines(), 1):
        text, expected = line.split("\t")
        try:
            command = parse(text)
        except ValueError:
            actual = "?"
        else:
            actual = " ".join(solve(command))
        if actual != expected:
            errors.append(f"{text}: ожидалось {expected}, получено {actual}")
    print(f"Пройдено {n - len(errors)} из {n} проверок")
    if errors:
        sys.exit("\n".join(errors))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        check()
    else:
        try:
            command = parse(" ".join(sys.argv[1:]))
        except ValueError as error:
            sys.exit(str(error))
        print(json.dumps(command, ensure_ascii=False))
        print(" ".join(solve(command)))
