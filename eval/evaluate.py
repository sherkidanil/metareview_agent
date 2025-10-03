#!/usr/bin/env python3

import argparse
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

try:
    import yaml  # type: ignore
except Exception as exc:  # pragma: no cover
    print("PyYAML is required. Install with: pip install pyyaml", file=sys.stderr)
    raise


DOI_PREFIXES = (
    "https://doi.org/",
    "http://doi.org/",
    "http://dx.doi.org/",
    "https://dx.doi.org/",
    "doi:",
    "doi.org/",
)


def normalize_doi(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    s = value.strip().lower()
    # Remove URL/prefixes
    for p in DOI_PREFIXES:
        if s.startswith(p):
            s = s[len(p) : ]
            break
    # Strip surrounding whitespace and trailing punctuation often present
    s = s.strip().strip('.')
    # Remove spaces inside
    s = s.replace(" ", "")
    return s or None


def parse_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    if not s:
        return None
    # Replace comma decimal if any
    s = s.replace(",", ".")
    # Remove non-numeric except sign and dot
    # Keep digits, dot, minus
    m = re.findall(r"-?\d+(?:\.\d+)?", s)
    if not m:
        return None
    try:
        return float(m[0])
    except ValueError:
        return None


def parse_range(value: Any) -> Optional[Tuple[Optional[float], Optional[float]]]:
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    # Normalize dashes
    s = s.replace("–", "-").replace("—", "-")
    # Common separators like "2.7-4.3" or "2.7 - 4.3"
    if "-" in s:
        parts = [p.strip() for p in s.split("-", 1)]
        if len(parts) == 2:
            return (parse_float(parts[0]), parse_float(parts[1]))
    # Fallback: try to extract first two numbers
    nums = re.findall(r"-?\d+(?:\.\d+)?", s)
    if len(nums) >= 2:
        return (parse_float(nums[0]), parse_float(nums[1]))
    return None


def is_close(a: Optional[float], b: Optional[float], tol: float) -> bool:
    if a is None or b is None:
        return False
    return abs(a - b) <= tol


def parse_efficiency(value: Any) -> Optional[float]:
    """Parse coulombic efficiency and return value in percentage points (0..100).

    Accepts values like "99.5%", "99.5", or fractional forms like 0.995.
    """
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    has_percent = "%" in s
    val = parse_float(value)
    if val is None:
        return None
    if has_percent or val > 1.0:
        return val
    # Assume fractional form (0..1)
    return val * 100.0


def evaluate_task(task: Dict[str, Any]) -> Optional[Tuple[str, bool]]:
    """Evaluate a single task and return (type, is_correct).

    Types supported: doi, voltage, voltage_min, voltage_max, capacity, coulombic_efficiency
    """
    task_type = task.get("type")
    correct = task.get("correct_answer")
    answer = task.get("answer")

    if task_type == "doi":
        norm_correct = normalize_doi(correct if isinstance(correct, str) else str(correct))
        norm_answer = normalize_doi(answer if isinstance(answer, str) else (None if answer is None else str(answer)))
        return (task_type, (norm_answer is not None and norm_correct == norm_answer))

    if task_type == "voltage":
        # Both endpoints must match within tolerance
        tol_v = 0.05  # Volts
        cr = parse_range(correct)
        an = parse_range(answer)
        if cr is None or an is None:
            return (task_type, False)
        c_lo, c_hi = cr
        a_lo, a_hi = an
        ok = is_close(a_lo, c_lo, tol_v) and is_close(a_hi, c_hi, tol_v)
        return (task_type, ok)

    if task_type == "voltage_min":
        tol_v = 0.05
        return (task_type, is_close(parse_float(answer), parse_float(correct), tol_v))

    if task_type == "voltage_max":
        tol_v = 0.05
        return (task_type, is_close(parse_float(answer), parse_float(correct), tol_v))

    if task_type == "capacity":
        # Accept within 1.0 mAh/g absolute tolerance
        tol_c = 1.0
        return (task_type, is_close(parse_float(answer), parse_float(correct), tol_c))

    if task_type == "coulombic_efficiency":
        # Absolute tolerance in percentage points
        tol_ce = 1.0
        return (task_type, is_close(parse_efficiency(answer), parse_efficiency(correct), tol_ce))

    # Unsupported types are ignored
    return None


def load_yaml(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, list):
        raise ValueError("YAML root must be a list of entries")
    return data


def evaluate_file(path: str, examples_limit: int = 5) -> None:
    data = load_yaml(path)

    supported_types = {"doi", "voltage", "voltage_min", "voltage_max", "capacity", "coulombic_efficiency"}
    totals: Dict[str, int] = {t: 0 for t in supported_types}
    corrects: Dict[str, int] = {t: 0 for t in supported_types}
    examples: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        t: {"correct": [], "incorrect": []} for t in supported_types
    }

    for entry in data:
        tasks = entry.get("tasks") or []
        if not isinstance(tasks, list):
            continue
        for t in tasks:
            res = evaluate_task(t)
            if res is None:
                continue
            t_type, is_ok = res
            totals[t_type] += 1
            if is_ok:
                corrects[t_type] += 1
            # Collect examples with entry context
            entry_id = entry.get("doi") or entry.get("file") or "n/a"
            ex_item = {
                "entry": entry_id,
                "correct": t.get("correct_answer"),
                "answer": t.get("answer"),
            }
            bucket = "correct" if is_ok else "incorrect"
            # Only store up to a reasonable multiple; will slice when printing
            if len(examples[t_type][bucket]) < max(50, examples_limit):
                examples[t_type][bucket].append(ex_item)

    # Print metric definitions
    print("Метрики точности:")
    print("- doi: точное совпадение после нормализации (без префикса, без регистра)")
    print("- voltage: совпадение обоих границ с допуском 0.05 В")
    print("- voltage_min/voltage_max: допуск 0.05 В")
    print("- capacity: допуск 1.0 mAh/g")
    print("- coulombic_efficiency: допуск 1.0 п.п.; принимает 0–1 или %")
    print()

    # Per-type results
    overall_correct = 0
    overall_total = 0
    print("Результаты по типам:")
    for t in sorted(supported_types):
        total = totals[t]
        corr = corrects[t]
        overall_correct += corr
        overall_total += total
        acc = (corr / total * 100.0) if total > 0 else 0.0
        print(f"- {t}: {corr}/{total} = {acc:.2f}%")

    # Examples per type
    if examples_limit > 0:
        print()
        print("Примеры ответов по типам:")
        for t in sorted(supported_types):
            corr_list = examples[t]["correct"][:examples_limit]
            inc_list = examples[t]["incorrect"][:examples_limit]
            print(f"- {t}:")
            if corr_list:
                print("  Правильные:")
                for ex in corr_list:
                    print(
                        f"    • [{ex['entry']}] expected={ex['correct']} | answer={ex['answer']}"
                    )
            if inc_list:
                print("  Неправильные:")
                for ex in inc_list:
                    print(
                        f"    • [{ex['entry']}] expected={ex['correct']} | answer={ex['answer']}"
                    )

    # Overall quality (micro-averaged accuracy)
    print()
    if overall_total > 0:
        overall_acc = overall_correct / overall_total * 100.0
    else:
        overall_acc = 0.0
    print(f"Общее качество ответов: {overall_correct}/{overall_total} = {overall_acc:.2f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate answers in eval_answers.yml")
    parser.add_argument("path", nargs="?", default="eval/eval_answers.yml", help="Path to eval_answers.yml")
    parser.add_argument(
        "-k",
        "--examples",
        type=int,
        default=5,
        help="Количество примеров правильных/неправильных ответов на тип (по умолчанию 5)",
    )
    args = parser.parse_args()
    try:
        evaluate_file(args.path, examples_limit=max(0, args.examples))
    except FileNotFoundError:
        print(f"Файл не найден: {args.path}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()


