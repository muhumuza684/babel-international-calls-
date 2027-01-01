"""Fails if any module-level code rebinds the name of a function or class (this once broke sign-up in --lan mode)."""
import ast, sys
src = open(sys.argv[1] if len(sys.argv) > 1 else "babel_app.py", encoding="utf-8").read()
tree = ast.parse(src)
defs = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
bad = []
class V(ast.NodeVisitor):
    def visit_FunctionDef(self, n): pass
    visit_AsyncFunctionDef = visit_FunctionDef
    visit_ClassDef = visit_FunctionDef
    visit_Lambda = visit_FunctionDef
    def visit_Name(self, n):
        if isinstance(n.ctx, (ast.Store, ast.Del)) and n.id in defs: bad.append((n.id, n.lineno))
    def visit_alias(self, n):
        nm = (n.asname or n.name).split(".")[0]
        if nm in defs: bad.append((nm, getattr(n, "lineno", 0)))
for stmt in tree.body: V().visit(stmt)
print("function/class names overwritten at module level:", bad or "none")
sys.exit(1 if bad else 0)
