
import ast
import re

ALLOWED_AST_NODES = (
    ast.Expression,
    ast.Constant,
    ast.BinOp,
    ast.UnaryOp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.Mod,
    ast.USub,
    ast.UAdd,
)


def _is_valid_expression(candidate: str) -> bool:
    """Validate that a candidate contains only supported arithmetic."""

    try:
        tree = ast.parse(candidate, mode="eval")
    except SyntaxError:
        return False

    nodes = list(ast.walk(tree))

    if not any(
        isinstance(node, (ast.BinOp, ast.UnaryOp))
        for node in nodes
    ):
        return False

    for node in nodes:
        if not isinstance(node, ALLOWED_AST_NODES):
            return False

        if isinstance(node, ast.Constant) and (
            isinstance(node.value, bool)
            or not isinstance(node.value, (int, float))
        ):
            return False

    return True


def extract_arithmetic_expression(text: str) -> str | None:
    """Extract a supported arithmetic expression from input text."""

    text = text.strip()

    # First, handle input that is already a complete expression.
    if _is_valid_expression(text):
        return text

    # Otherwise, search for expressions inside natural language.
    pattern = r"(?<![\w.])-?\d+(?:\.\d+)?(?:\s*[+\-*/%**()]\s*(?:-?\d+(?:\.\d+)?|[()]))*"


    for match in re.finditer(pattern, text):
        candidate = match.group().strip()

        prefix = text[:match.start()]

        # Do not extract numeric arguments from function calls,
        # e.g. abs(-5) or calculate(10 + 20).
        if re.search(r"[A-Za-z_]\w*\($", prefix):
            continue

        if _is_valid_expression(candidate):
            return candidate


    return None
