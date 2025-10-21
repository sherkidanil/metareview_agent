#!/usr/bin/env python3
# -*- coding: utf-8 -*-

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

SOURCE_KINDS = ("text", "table", "chart")
SOURCE_KINDS_SET = set(SOURCE_KINDS)
KEY_TASKS = ("voltage", "capacity", "coulombic_efficiency")


# -------------------- parsing helpers --------------------

def normalize_doi(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    s = value.strip().lower()
    for p in DOI_PREFIXES:
        if s.startswith(p):
            s = s[len(p):]
            break
    s = s.strip().strip(".")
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
    s = s.replace(",", ".")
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
    s = s.replace("–", "-").replace("—", "-")
    if "-" in s:
        parts = [p.strip() for p in s.split("-", 1)]
        if len(parts) == 2:
            return (parse_float(parts[0]), parse_float(parts[1]))
    nums = re.findall(r"-?\d+(?:\.\d+)?", s)
    if len(nums) >= 2:
        return (parse_float(nums[0]), parse_float(nums[1]))
    return None


def is_close(a: Optional[float], b: Optional[float], tol: float) -> bool:
    if a is None or b is None:
        return False
    return abs(a - b) <= tol


def parse_efficiency(value: Any) -> Optional[float]:
    """Return efficiency in pct (0..100). Accepts '99.5%', '99.5', or fractional 0.995."""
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
    return val * 100.0


def evaluate_task(task: Dict[str, Any]) -> Optional[Tuple[str, bool]]:
    """Evaluate a single task and return (type, is_correct).
    Types: doi, voltage, voltage_min, voltage_max, capacity, coulombic_efficiency
    """
    task_type = task.get("type")
    correct = task.get("correct_answer")
    answer = task.get("answer")

    if task_type == "doi":
        norm_correct = normalize_doi(correct if isinstance(correct, str) else str(correct))
        norm_answer = normalize_doi(answer if isinstance(answer, str) else (None if answer is None else str(answer)))
        return (task_type, (norm_answer is not None and norm_correct == norm_answer))

    if task_type == "voltage":
        tol_v = 0.05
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
        tol_c = 1.0  # mAh/g
        return (task_type, is_close(parse_float(answer), parse_float(correct), tol_c))

    if task_type == "coulombic_efficiency":
        tol_ce = 1.0  # percentage points
        return (task_type, is_close(parse_efficiency(answer), parse_efficiency(correct), tol_ce))

    return None


# -------------------- source linking --------------------

def normalize_source_kind(raw: Any) -> Optional[str]:
    if raw is None:
        return None
    s = str(raw).strip().lower()
    # No synonyms/heuristics — строго text/table/chart
    return s if s in SOURCE_KINDS_SET else None


def build_tasks_index(tasks: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """Index tasks by their 'type' (there may be multiple per type)."""
    idx: Dict[str, List[Dict[str, Any]]] = {}
    for t in tasks or []:
        t_type = t.get("type")
        if not isinstance(t_type, str):
            continue
        idx.setdefault(t_type, []).append(t)
    return idx


def find_source_for_type(task: Dict[str, Any], tasks_by_type: Dict[str, List[Dict[str, Any]]], metric_type: str) -> Optional[str]:
    """
    1) Prefer inline field '<metric_type>_source_type' inside the current task.
    2) Fallback: look for a sibling task whose type is '{metric_type}_source_type'
       and read its 'correct_answer' (preferred) or 'answer'.
    """
    inline_field = normalize_source_kind(task.get(f"{metric_type}_source_type"))
    if inline_field:
        return inline_field

    src_tasks = tasks_by_type.get(f"{metric_type}_source_type") or []
    for src in src_tasks:
        # prefer ground-truth label
        val = src.get("correct_answer")
        kind = normalize_source_kind(val)
        if kind:
            return kind
        # fallback to answer if correct_answer missing
        val = src.get("answer")
        kind = normalize_source_kind(val)
        if kind:
            return kind
    return None


# -------------------- IO & evaluation --------------------

def load_yaml(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, list):
        raise ValueError("YAML root must be a list of entries")
    return data


def build_source_lookup(entries: List[Dict[str, Any]]) -> Dict[str, Dict[str, str]]:
    """
    Create mapping from entry identifier (doi/file) to {metric_type: source_kind}.
    """
    lookup: Dict[str, Dict[str, str]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        entry_keys = []
        for key_name in ("doi", "file"):
            key_val = entry.get(key_name)
            if isinstance(key_val, str) and key_val:
                entry_keys.append(key_val)
        if not entry_keys:
            continue

        tasks = entry.get("tasks") or []
        if not isinstance(tasks, list):
            continue
        tasks_by_type = build_tasks_index(tasks)

        per_entry: Dict[str, str] = {}
        for metric in KEY_TASKS:
            metric_tasks = tasks_by_type.get(metric) or []
            for mtask in metric_tasks:
                kind = find_source_for_type(mtask, tasks_by_type, metric)
                if kind:
                    per_entry[metric] = kind
                    break
            if metric not in per_entry:
                # also allow standalone '<metric>_source_type' tasks with answers only
                st_tasks = tasks_by_type.get(f"{metric}_source_type") or []
                for st_task in st_tasks:
                    kind = normalize_source_kind(st_task.get("correct_answer"))
                    if kind:
                        per_entry[metric] = kind
                        break
                    kind = normalize_source_kind(st_task.get("answer"))
                    if kind:
                        per_entry[metric] = kind
                        break
        if per_entry:
            for key in entry_keys:
                lookup[key] = per_entry
    return lookup


def load_source_lookup(path: Optional[str]) -> Dict[str, Dict[str, str]]:
    if path is None:
        return {}
    try:
        entries = load_yaml(path)
    except FileNotFoundError:
        return {}
    except Exception as exc:
        print(f"Предупреждение: не удалось загрузить source-meta '{path}': {exc}", file=sys.stderr)
        return {}
    return build_source_lookup(entries)


def resolve_entry_sources(source_lookup: Dict[str, Dict[str, str]], entry: Dict[str, Any]) -> Dict[str, str]:
    for key_name in ("doi", "file"):
        key_val = entry.get(key_name)
        if isinstance(key_val, str) and key_val in source_lookup:
            return source_lookup[key_val]
    return {}


def evaluate_file(path: str, examples_limit: int = 5, *, source_lookup: Optional[Dict[str, Dict[str, str]]] = None) -> None:
    data = load_yaml(path)
    source_lookup = source_lookup or {}

    supported_types = {"doi", "voltage", "voltage_min", "voltage_max", "capacity", "coulombic_efficiency"}
    totals: Dict[str, int] = {t: 0 for t in supported_types}
    corrects: Dict[str, int] = {t: 0 for t in supported_types}
    examples: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        t: {"correct": [], "incorrect": []} for t in supported_types
    }

    # per-source metrics for three key tasks
    metrics_by_source: Dict[str, Dict[str, Dict[str, int]]] = {
        t: {s: {"total": 0, "correct": 0} for s in SOURCE_KINDS} for t in KEY_TASKS
    }
    unknown_source_counts: Dict[str, int] = {t: 0 for t in KEY_TASKS}

    # how many *_source_type tasks we saw (debug)
    seen_source_tasks: Dict[str, int] = {f"{t}_source_type": 0 for t in KEY_TASKS}

    for entry in data:
        tasks = entry.get("tasks") or []
        if not isinstance(tasks, list):
            continue

        tasks_by_type = build_tasks_index(tasks)
        # debug: count source tasks present in this entry
        for t in KEY_TASKS:
            seen_source_tasks[f"{t}_source_type"] += len(tasks_by_type.get(f"{t}_source_type") or [])
        entry_sources = resolve_entry_sources(source_lookup, entry)

        for t in tasks:
            res = evaluate_task(t)
            if res is None:
                continue
            t_type, is_ok = res

            totals[t_type] += 1
            if is_ok:
                corrects[t_type] += 1

            entry_id = entry.get("doi") or entry.get("file") or "n/a"
            ex_item = {
                "entry": entry_id,
                "correct": t.get("correct_answer"),
                "answer": t.get("answer"),
            }
            bucket = "correct" if is_ok else "incorrect"
            if len(examples[t_type][bucket]) < max(50, examples_limit):
                examples[t_type][bucket].append(ex_item)

            # segment by source only for key tasks, using sibling task '{type}_source_type'
            if t_type in KEY_TASKS:
                st = find_source_for_type(t, tasks_by_type, t_type)
                if st is None and entry_sources:
                    st = normalize_source_kind(entry_sources.get(t_type))
                if st in SOURCE_KINDS_SET:
                    metrics_by_source[t_type][st]["total"] += 1
                    if is_ok:
                        metrics_by_source[t_type][st]["correct"] += 1
                else:
                    unknown_source_counts[t_type] += 1

    # ------ reporting ------
    print("Метрики точности:")
    print("- doi: точное совпадение после нормализации (без префикса, без регистра)")
    print("- voltage: совпадение обоих границ с допуском 0.05 В")
    print("- voltage_min/voltage_max: допуск 0.05 В")
    print("- capacity: допуск 1.0 mAh/g")
    print("- coulombic_efficiency: допуск 1.0 п.п.; принимает 0–1 или %")
    print()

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

    print()
    print("Точность по типу источника (по задачам voltage, capacity, coulombic_efficiency):")
    zero_block = True
    for t in KEY_TASKS:
        print(f"- {t}:")
        subtotal = 0
        for s in SOURCE_KINDS:
            tot = metrics_by_source[t][s]["total"]
            cor = metrics_by_source[t][s]["correct"]
            acc = (cor / tot * 100.0) if tot > 0 else 0.0
            print(f"  • {s}: {cor}/{tot} = {acc:.2f}%")
            subtotal += tot
        if unknown_source_counts[t] > 0:
            print(f"  • без метки/неизвестно: {unknown_source_counts[t]}")
        if subtotal > 0:
            zero_block = False

    if zero_block:
        print()
        print("Подсказка: не найдено ни одной соседней задачи типа '<metric>_source_type'.")
        print("Сколько таких задач встретилось (по всему файлу):")
        for k, v in seen_source_tasks.items():
            print(f"  • {k}: {v}")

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
                    print(f"    • [{ex['entry']}] expected={ex['correct']} | answer={ex['answer']}")
            if inc_list:
                print("  Неправильные:")
                for ex in inc_list:
                    print(f"    • [{ex['entry']}] expected={ex['correct']} | answer={ex['answer']}")

    print()
    overall_acc = (overall_correct / overall_total * 100.0) if overall_total > 0 else 0.0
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
    parser.add_argument(
        "--source-meta",
        default="eval/eval_dataset.yml",
        help="YAML c метками источников (по умолчанию eval/eval_dataset.yml; можно отключить, указав пустую строку)",
    )
    args = parser.parse_args()

    source_meta_path = args.source_meta or None
    source_lookup = load_source_lookup(source_meta_path)

    try:
        evaluate_file(args.path, examples_limit=max(0, args.examples), source_lookup=source_lookup)
    except FileNotFoundError:
        print(f"Файл не найден: {args.path}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()

