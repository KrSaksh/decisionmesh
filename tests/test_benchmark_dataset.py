
from collections import Counter

from benchmarks.datasets import (
    EvaluationType,
    build_benchmark_dataset,
)


def test_dataset_contains_100_cases():
    dataset = build_benchmark_dataset()

    assert len(dataset) == 100


def test_dataset_has_unique_task_ids():
    dataset = build_benchmark_dataset()

    task_ids = [case.task.id for case in dataset]

    assert len(task_ids) == len(set(task_ids))


def test_every_case_has_expected_output():
    dataset = build_benchmark_dataset()

    assert all(case.expected_output.strip() for case in dataset)


def test_every_case_has_valid_evaluation_type():
    dataset = build_benchmark_dataset()

    assert all(
        isinstance(case.evaluation_type, EvaluationType)
        for case in dataset
    )


def test_dataset_has_20_cases_per_category():
    dataset = build_benchmark_dataset()

    distribution = Counter(case.category for case in dataset)

    assert distribution == {
        "arithmetic": 20,
        "general_knowledge": 20,
        "classification": 20,
        "extraction": 20,
        "code_understanding": 20,
    }


def test_dataset_covers_all_evaluation_types():
    dataset = build_benchmark_dataset()

    evaluation_types = {case.evaluation_type for case in dataset}

    assert evaluation_types == {
        EvaluationType.NUMERIC,
        EvaluationType.CONTAINS,
        EvaluationType.EXACT_MATCH,
    }


def test_arithmetic_cases_use_math_task_type():
    dataset = build_benchmark_dataset()

    arithmetic_cases = [
        case for case in dataset if case.category == "arithmetic"
    ]

    assert all(case.task.task_type.value == "math" for case in arithmetic_cases)


def test_code_cases_use_code_task_type():
    dataset = build_benchmark_dataset()

    code_cases = [
        case for case in dataset if case.category == "code_understanding"
    ]

    assert all(case.task.task_type.value == "code" for case in code_cases)
