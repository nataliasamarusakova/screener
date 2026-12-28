"""Generate an index of direct call sites, without inferring runtime dispatch."""
import ast
from pathlib import Path

root = Path(__file__).resolve().parents[1]
lines = ["# Статическая карта вызовов", "",
         "Индекс вызовов в исходном коде. Номер перед выражением указывает строку. "
         "Список включает условные ветки и внешние вызовы. Порядок строк не доказывает выполнение ветки. "
         "Динамические вызовы не разрешаются.", ""]


class Index(ast.NodeVisitor):
    def __init__(self):
        self.stack = []
        self.calls = {"модуль": []}

    def visit_FunctionDef(self, node):
        self.stack.append(node.name)
        self.calls[".".join(self.stack)] = [(node.lineno, "определение")]
        self.generic_visit(node)
        self.stack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_ClassDef = visit_FunctionDef

    def visit_Call(self, node):
        self.calls[".".join(self.stack) or "модуль"].append((node.lineno, ast.unparse(node.func)))
        self.generic_visit(node)


for path in sorted((root / "screener").glob("*.py")):
    index = Index()
    index.visit(ast.parse(path.read_text(encoding="utf-8")))
    lines.extend(["## " + path.name, ""])
    for name, calls in index.calls.items():
        if calls:
            lines.append("- `" + name + "` — " + ", ".join(f"{n} `{expr}`" for n, expr in sorted(calls)))
    lines.append("")
(root / "CALL_MAP_RU.md").write_text("\n".join(lines), encoding="utf-8")
