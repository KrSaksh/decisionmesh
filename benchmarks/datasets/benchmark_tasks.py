
from enum import Enum

from pydantic import BaseModel, Field

from decisionmesh.models import Task, TaskType


class EvaluationType(str, Enum):
    EXACT_MATCH = "exact_match"
    NUMERIC = "numeric"
    CONTAINS = "contains"


class BenchmarkCase(BaseModel):
    task: Task
    expected_output: str = Field(min_length=1)
    evaluation_type: EvaluationType
    numeric_tolerance: float = Field(default=0.0, ge=0.0)
    category: str = Field(default="uncategorized", min_length=1)


def _build_cases(
    category: str,
    task_type: TaskType,
    rows: list[tuple[str, str, str]],
    evaluation_type: EvaluationType,
    numeric_tolerance: float = 0.0,
) -> list[BenchmarkCase]:
    return [
        BenchmarkCase(
            task=Task(
                id=task_id,
                input=prompt,
                task_type=task_type,
            ),
            expected_output=expected,
            evaluation_type=evaluation_type,
            numeric_tolerance=numeric_tolerance,
            category=category,
        )
        for task_id, prompt, expected in rows
    ]


def build_benchmark_dataset() -> list[BenchmarkCase]:
    arithmetic = [
        ("math-001", "2 + 3", "5"),
        ("math-002", "17 * 24", "408"),
        ("math-003", "100 / 4", "25"),
        ("math-004", "(10 + 5) * 2", "30"),
        ("math-005", "2 ** 5", "32"),
        ("math-006", "144 / 12", "12"),
        ("math-007", "81 - 19", "62"),
        ("math-008", "7 * 8 + 4", "60"),
        ("math-009", "(45 - 15) / 3", "10"),
        ("math-010", "9 ** 2", "81"),
        ("math-011", "12 * 12", "144"),
        ("math-012", "250 / 10", "25"),
        ("math-013", "(8 + 4) * (6 - 2)", "48"),
        ("math-014", "1000 - 375", "625"),
        ("math-015", "3 ** 4", "81"),
        ("math-016", "56 / 7 + 9", "17"),
        ("math-017", "(18 + 6) / 4", "6"),
        ("math-018", "15 * 6 - 20", "70"),
        ("math-019", "(7 + 3) ** 2", "100"),
        ("math-020", "200 / (5 * 8)", "5"),
    ]

    general_knowledge = [
        ("general-001", "What is the capital of France?", "Paris"),
        ("general-002", "What is the capital of Japan?", "Tokyo"),
        ("general-003", "Which planet is known as the Red Planet?", "Mars"),
        ("general-004", "What is the largest ocean on Earth?", "Pacific Ocean"),
        ("general-005", "What is the chemical symbol for gold?", "Au"),
        ("general-006", "Who wrote Hamlet?", "William Shakespeare"),
        ("general-007", "What is the fastest land animal?", "Cheetah"),
        ("general-008", "What is the currency of the United Kingdom?", "Pound sterling"),
        ("general-009", "How many sides does a hexagon have?", "Six"),
        ("general-010", "What is the largest planet in our solar system?", "Jupiter"),
        ("general-011", "What gas do plants absorb during photosynthesis?", "Carbon dioxide"),
        ("general-012", "What is the freezing point of water in Celsius?", "0"),
        ("general-013", "Which continent contains the Sahara Desert?", "Africa"),
        ("general-014", "What is the hardest naturally occurring mineral?", "Diamond"),
        ("general-015", "Which organ pumps blood through the human body?", "Heart"),
        ("general-016", "What is the closest star to Earth?", "The Sun"),
        ("general-017", "What is the official language of Brazil?", "Portuguese"),
        ("general-018", "How many colors are traditionally in a rainbow?", "Seven"),
        ("general-019", "Which metal is liquid at room temperature?", "Mercury"),
        ("general-020", "What is the process by which plants make food?", "Photosynthesis"),
    ]

    classification = [
        ("class-001", "Classify sentiment: 'I absolutely love this product.'", "positive"),
        ("class-002", "Classify sentiment: 'This is terrible and disappointing.'", "negative"),
        ("class-003", "Classify sentiment: 'The package arrived yesterday.'", "neutral"),
        ("class-004", "Classify as spam or not_spam: 'Claim your free prize now!'", "spam"),
        ("class-005", "Classify as spam or not_spam: 'Your meeting starts at 3 PM.'", "not_spam"),
        ("class-006", "Classify the topic: 'The team won the football match.'", "sports"),
        ("class-007", "Classify the topic: 'The stock market rose today.'", "finance"),
        ("class-008", "Classify the topic: 'The new vaccine passed clinical trials.'", "health"),
        ("class-009", "Classify the topic: 'The spacecraft entered orbit.'", "science"),
        ("class-010", "Classify sentiment: 'I am unhappy with the service.'", "negative"),
        ("class-011", "Classify sentiment: 'The experience was fantastic.'", "positive"),
        ("class-012", "Classify sentiment: 'The item is blue.'", "neutral"),
        ("class-013", "Classify as urgent or non_urgent: 'Production is completely down.'", "urgent"),
        ("class-014", "Classify as urgent or non_urgent: 'Please review this next week.'", "non_urgent"),
        ("class-015", "Classify the topic: 'The election campaign has started.'", "politics"),
        ("class-016", "Classify the topic: 'The company released a new smartphone.'", "technology"),
        ("class-017", "Classify the topic: 'The team signed a new player.'", "sports"),
        ("class-018", "Classify sentiment: 'I regret buying this.'", "negative"),
        ("class-019", "Classify sentiment: 'Everything worked perfectly.'", "positive"),
        ("class-020", "Classify the topic: 'The bank announced a new loan rate.'", "finance"),
    ]

    extraction = [
        ("extract-001", "Extract the city: 'I live in New Delhi.'", "New Delhi"),
        ("extract-002", "Extract the country: 'The conference is in Germany.'", "Germany"),
        ("extract-003", "Extract the year: 'The project started in 2022.'", "2022"),
        ("extract-004", "Extract the name: 'The email was sent by Alice.'", "Alice"),
        ("extract-005", "Extract the product: 'She purchased an iPhone.'", "iPhone"),
        ("extract-006", "Extract the date: 'The deadline is 15 March 2026.'", "15 March 2026"),
        ("extract-007", "Extract the amount: 'The invoice total is 4500 rupees.'", "4500"),
        ("extract-008", "Extract the programming language: 'The service uses Python.'", "Python"),
        ("extract-009", "Extract the company: 'He works at Microsoft.'", "Microsoft"),
        ("extract-010", "Extract the animal: 'A tiger crossed the road.'", "tiger"),
        ("extract-011", "Extract the temperature: 'It is currently 28 degrees Celsius.'", "28"),
        ("extract-012", "Extract the country: 'She travelled to Canada.'", "Canada"),
        ("extract-013", "Extract the framework: 'The backend is built using Spring Boot.'", "Spring Boot"),
        ("extract-014", "Extract the number of employees: 'The firm employs 250 people.'", "250"),
        ("extract-015", "Extract the month: 'The release is scheduled for November.'", "November"),
        ("extract-016", "Extract the database: 'The application stores data in PostgreSQL.'", "PostgreSQL"),
        ("extract-017", "Extract the currency: 'The price is 100 US dollars.'", "US dollars"),
        ("extract-018", "Extract the sport: 'She plays badminton every weekend.'", "badminton"),
        ("extract-019", "Extract the operating system: 'The server runs Linux.'", "Linux"),
        ("extract-020", "Extract the degree: 'He completed a Bachelor of Technology.'", "Bachelor of Technology"),
    ]

    code_understanding = [
        ("code-001", "In Java, which keyword creates a subclass? Answer briefly.", "extends"),
        ("code-002", "Which Java keyword prevents a method from being overridden?", "final"),
        ("code-003", "Which data structure follows FIFO order?", "queue"),
        ("code-004", "Which data structure follows LIFO order?", "stack"),
        ("code-005", "What is the average time complexity of hash table lookup?", "O(1)"),
        ("code-006", "Which HTTP method is commonly used to retrieve a resource?", "GET"),
        ("code-007", "Which HTTP status code indicates a successful creation?", "201"),
        ("code-008", "Which SQL command retrieves records from a table?", "SELECT"),
        ("code-009", "Which Java collection does not allow duplicate elements?", "Set"),
        ("code-010", "Which sorting algorithm has average O(n log n) time and uses divide and conquer?", "merge sort"),
        ("code-011", "What does API stand for?", "Application Programming Interface"),
        ("code-012", "Which Git command creates a local copy of a repository?", "git clone"),
        ("code-013", "Which Java concept allows one interface to have multiple implementations?", "polymorphism"),
        ("code-014", "Which database property ensures a transaction is all-or-nothing?", "atomicity"),
        ("code-015", "Which protocol provides reliable, ordered delivery?", "TCP"),
        ("code-016", "Which design principle says a class should have one reason to change?", "single responsibility"),
        ("code-017", "What does JVM stand for?", "Java Virtual Machine"),
        ("code-018", "Which SQL clause filters grouped rows?", "HAVING"),
        ("code-019", "Which graph traversal uses a queue?", "BFS"),
        ("code-020", "Which data structure is commonly used to implement recursion?", "call stack"),
    ]

    cases = []

    cases.extend(
        _build_cases(
            "arithmetic",
            TaskType.MATH,
            arithmetic,
            EvaluationType.NUMERIC,
        )
    )

    cases.extend(
        _build_cases(
            "general_knowledge",
            TaskType.GENERAL,
            general_knowledge,
            EvaluationType.CONTAINS,
        )
    )

    cases.extend(
        _build_cases(
            "classification",
            TaskType.CLASSIFICATION,
            classification,
            EvaluationType.EXACT_MATCH,
        )
    )

    cases.extend(
        _build_cases(
            "extraction",
            TaskType.EXTRACTION,
            extraction,
            EvaluationType.EXACT_MATCH,
        )
    )

    cases.extend(
        _build_cases(
            "code_understanding",
            TaskType.CODE,
            code_understanding,
            EvaluationType.CONTAINS,
        )
    )

    return cases
