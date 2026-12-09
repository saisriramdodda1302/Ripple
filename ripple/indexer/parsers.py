from dataclasses import dataclass, field
from pathlib import Path

import tree_sitter_python
import tree_sitter_typescript
from tree_sitter import Language, Node, Parser

PY = Language(tree_sitter_python.language())
TS = Language(tree_sitter_typescript.language_typescript())
TSX = Language(tree_sitter_typescript.language_tsx())

LANG_BY_EXT = {
    ".py": ("python", PY),
    ".ts": ("typescript", TS),
    ".tsx": ("typescript", TSX),
    ".js": ("typescript", TS),
    ".jsx": ("typescript", TSX),
    ".mjs": ("typescript", TS),
}

_parsers: dict[str, Parser] = {}


def parser_for(ext):
    if ext not in _parsers:
        _parsers[ext] = Parser(LANG_BY_EXT[ext][1])
    return _parsers[ext]


@dataclass
class Call:
    name: str # last segment, e.g. `send` for `self.adapter.send(...)`
    full: str # as written, e.g. `self.adapter.send`
    line: int
    receiver_type: str | None = None #from a parameter annotation, when we have one


@dataclass
class Symbol:
    name: str
    qualname: str
    kind: str # function | method | class
    start_line: int
    end_line: int
    code: str
    signature: str
    docstring: str | None = None
    parent: str | None = None
    bases: list[str] = field(default_factory=list) #classes only
    calls: list[Call] = field(default_factory=list)


@dataclass
class Import:
    module: str
    name: str | None   # None for `import x`
    alias: str | None
    line: int


@dataclass
class ParsedFile:
    path: str
    language: str
    symbols: list[Symbol]
    imports: list[Import]


def parse_file(path: Path, rel: str) -> ParsedFile | None:
    ext = path.suffix
    if ext not in LANG_BY_EXT:
        return None
    try:
        src = path.read_bytes()
    except OSError:
        return None
    if b"\x00" in src[:1024]:
        return None
    lang_name = LANG_BY_EXT[ext][0]
    tree = parser_for(ext).parse(src)
    if lang_name == "python":
        symbols, imports = _walk_python(tree.root_node, src)
    else:
        symbols, imports = _walk_ts(tree.root_node, src)
    return ParsedFile(rel, lang_name, symbols, imports)


def _text(node: Node, src: bytes) -> str:
    return src[node.start_byte:node.end_byte].decode("utf-8", errors="replace")


def _first_line(node: Node, src: bytes) -> str:
    return _text(node, src).split("\n", 1)[0].strip()


# ---------------------------------------------------------------- python

def _walk_python(root: Node, src: bytes):
    symbols: list[Symbol] = []
    imports: list[Import] = []

    def visit(node: Node, parent_qual: str | None, in_class: bool):
        for child in node.children:
            t = child.type
            if t == "import_statement":
                for n in child.named_children:
                    if n.type == "dotted_name":
                        imports.append(Import(_text(n, src), None, None, child.start_point[0] + 1))
                    elif n.type == "aliased_import":
                        mod = _text(n.child_by_field_name("name"), src)
                        alias = _text(n.child_by_field_name("alias"), src)
                        imports.append(Import(mod, None, alias, child.start_point[0] + 1))
            elif t == "import_from_statement":
                mod_node = child.child_by_field_name("module_name")
                mod = _text(mod_node, src) if mod_node else ""
                for n in child.named_children[1:] if mod_node else child.named_children:
                    if n.type == "dotted_name":
                        imports.append(Import(mod, _text(n, src), None, child.start_point[0] + 1))
                    elif n.type == "aliased_import":
                        name = _text(n.child_by_field_name("name"), src)
                        alias = _text(n.child_by_field_name("alias"), src)
                        imports.append(Import(mod, name, alias, child.start_point[0] + 1))
                    elif n.type == "wildcard_import":
                        imports.append(Import(mod, "*", None, child.start_point[0] + 1))
            elif t == "decorated_definition":
                inner = child.child_by_field_name("definition")
                if inner is not None and not _is_overload_stub(child, src):
                    handle_def(inner, parent_qual, in_class, decorated=child)
            elif t in ("function_definition", "class_definition"):
                handle_def(child, parent_qual, in_class)
            elif t in ("if_statement", "try_statement", "with_statement", "block",
                       "else_clause", "except_clause", "finally_clause"):
                visit(child, parent_qual, in_class)

    def handle_def(node: Node, parent_qual, in_class, decorated: Node | None = None):
        name_node = node.child_by_field_name("name")
        if name_node is None:
            return
        name = _text(name_node, src)
        qual = f"{parent_qual}.{name}" if parent_qual else name
        start = (decorated or node).start_point[0] + 1
        end = node.end_point[0] + 1
        body = node.child_by_field_name("body")
        bases: list[str] = []
        if node.type == "class_definition":
            kind = "class"
            sig = _first_line(node, src)
            sup = node.child_by_field_name("superclasses")
            if sup is not None:
                bases = [_text(b, src).rsplit(".", 1)[-1] for b in sup.named_children
                         if b.type in ("identifier", "attribute")]
        else:
            kind = "method" if in_class else "function"
            params = node.child_by_field_name("parameters")
            ret = node.child_by_field_name("return_type")
            sig = f"def {name}{_text(params, src) if params else '()'}"
            if ret is not None:
                sig += f" -> {_text(ret, src)}"
        sym = Symbol(
            name=name, qualname=qual, kind=kind, start_line=start, end_line=end,
            code=_text(decorated or node, src), signature=sig,
            docstring=_py_docstring(body, src), parent=parent_qual, bases=bases,
        )
        if kind != "class" and body is not None:
            types = _py_param_types(params, src)
            types.update(_py_local_types(body, src))
            _collect_py_calls(body, src, sym.calls, types)
        symbols.append(sym)
        if body is not None:
            visit(body, qual, in_class=(kind == "class"))

    visit(root, None, False)
    return symbols, imports


def _clean_type(t: str) -> str:
    t = t.strip().strip("\"'")
    for wrapper in ("Optional[", "Union[", "t.Optional[", "t.Union[", "typing.Optional["):
        if t.startswith(wrapper):
            t = t[len(wrapper):-1]
    t = t.split("|")[0].split(",")[0].split("[")[0].strip()
    return t.rsplit(".", 1)[-1]


def _py_param_types(params: Node | None, src: bytes) -> dict[str, str]:
    out: dict[str, str] = {}
    if params is None:
        return out
    for p in params.named_children:
        if p.type in ("typed_parameter", "typed_default_parameter"):
            name_node = p.child_by_field_name("name") or next(
                (c for c in p.children if c.type == "identifier"), None)
            type_node = p.child_by_field_name("type")
            if name_node is not None and type_node is not None:
                out[_text(name_node, src)] = _clean_type(_text(type_node, src))
    return out


def _is_overload_stub(decorated: Node, src: bytes) -> bool:
    for d in decorated.children:
        if d.type == "decorator" and _text(d, src).rstrip().endswith("overload"):
            return True
    return False


def _py_local_types(body: Node, src: bytes) -> dict[str, str]:
    """`runner = CliRunner()` or `ctx: Context = ...` inside a body."""
    out: dict[str, str] = {}
    stack = [body]
    while stack:
        n = stack.pop()
        if n.type == "assignment":
            left = n.child_by_field_name("left")
            right = n.child_by_field_name("right")
            ann = n.child_by_field_name("type")
            if left is not None and left.type == "identifier":
                if ann is not None:
                    out[_text(left, src)] = _clean_type(_text(ann, src))
                elif right is not None and right.type == "call":
                    fn = right.child_by_field_name("function")
                    ctor = _text(fn, src).rsplit(".", 1)[-1] if fn is not None else ""
                    if ctor[:1].isupper():
                        out[_text(left, src)] = ctor
        if n.type in ("function_definition", "class_definition") and n is not body:
            continue
        stack.extend(n.children)
    return out


def _py_docstring(body: Node | None, src: bytes):
    if body is None or not body.named_children:
        return None
    first = body.named_children[0]
    if first.type == "expression_statement" and first.named_children:
        s = first.named_children[0]
        if s.type == "string":
            raw = _text(s, src).strip()
            for q in ('"""', "'''", '"', "'"):
                if raw.startswith(q) and raw.endswith(q) and len(raw) >= 2 * len(q):
                    return raw[len(q):-len(q)].strip()
            return raw
    return None


def _collect_py_calls(node: Node, src: bytes, out: list[Call], param_types: dict[str, str]):
    stack = [node]
    while stack:
        n = stack.pop()
        if n.type == "call":
            fn = n.child_by_field_name("function")
            if fn is not None:
                full = _text(fn, src)
                if fn.type == "identifier":
                    out.append(Call(full, full, n.start_point[0] + 1))
                elif fn.type == "attribute":
                    attr = fn.child_by_field_name("attribute")
                    obj = fn.child_by_field_name("object")
                    if attr is not None:
                        rtype = None
                        if obj is not None and obj.type == "identifier":
                            rtype = param_types.get(_text(obj, src))
                        out.append(Call(_text(attr, src), full, n.start_point[0] + 1, rtype))
        # nested defs get their own symbol, don't attribute their calls here
        if n.type in ("function_definition", "class_definition") and n is not node:
            continue
        stack.extend(n.children)


# ---------------------------------------------------------------- typescript

_TS_SCOPES = {
    "program", "statement_block", "export_statement", "class_body", "if_statement",
    "else_clause", "try_statement", "catch_clause", "finally_clause", "for_statement",
    "while_statement", "switch_statement", "switch_body", "switch_case", "switch_default",
    "expression_statement", "lexical_declaration", "variable_declaration",
    "variable_declarator", "arrow_function", "function_expression",
}


def _walk_ts(root: Node, src: bytes):
    symbols: list[Symbol] = []
    imports: list[Import] = []

    def visit(node: Node, parent_qual: str | None, in_class: bool):
        for child in node.children:
            t = child.type
            if t == "import_statement":
                _ts_import(child, src, imports)
            elif t in ("function_declaration", "generator_function_declaration"):
                define(child, parent_qual, in_class, child.child_by_field_name("name"))
            elif t == "method_definition":
                define(child, parent_qual, True, child.child_by_field_name("name"))
            elif t in ("class_declaration", "abstract_class_declaration", "class"):
                define(child, parent_qual, in_class, child.child_by_field_name("name"))
            elif t == "variable_declarator":
                val = child.child_by_field_name("value")
                if val is not None and val.type in ("arrow_function", "function_expression", "function"):
                    define(child, parent_qual, in_class, child.child_by_field_name("name"), fn_node=val)
                else:
                    visit(child, parent_qual, in_class)
            elif t in _TS_SCOPES:
                visit(child, parent_qual, in_class)

    def define(node: Node, parent_qual, in_class, name_node, fn_node: Node | None = None):
        if name_node is None:
            return
        name = _text(name_node, src)
        qual = f"{parent_qual}.{name}" if parent_qual else name
        target = fn_node or node
        is_class = node.type in ("class_declaration", "abstract_class_declaration", "class")
        bases: list[str] = []
        if is_class:
            kind = "class"
            heritage = next((c for c in node.children if c.type == "class_heritage"), None)
            if heritage is not None:
                for clause in heritage.children:
                    if clause.type == "extends_clause":
                        bases += [_text(b, src).rsplit(".", 1)[-1] for b in clause.named_children
                                  if b.type in ("identifier", "member_expression")]
        else:
            kind = "method" if in_class else "function"
        body = target.child_by_field_name("body")
        sym = Symbol(
            name=name, qualname=qual, kind=kind,
            start_line=node.start_point[0] + 1, end_line=node.end_point[0] + 1,
            code=_text(node, src), signature=_first_line(node, src).split("{")[0].strip(),
            parent=parent_qual, bases=bases,
        )
        if kind != "class":
            types = _ts_param_types(target, src)
            types.update(_ts_local_types(target, src))
            _collect_ts_calls(target, src, sym.calls, types)
        symbols.append(sym)
        if body is not None:
            visit(body, qual, in_class=is_class)

    visit(root, None, False)
    return symbols, imports


def _ts_import(node: Node, src: bytes, out: list[Import]):
    source = node.child_by_field_name("source")
    mod = _text(source, src).strip("'\"`") if source else ""
    line = node.start_point[0] + 1
    clause = next((c for c in node.named_children if c.type == "import_clause"), None)
    if clause is None:
        out.append(Import(mod, None, None, line))
        return
    for c in clause.named_children:
        if c.type == "identifier":
            out.append(Import(mod, "default", _text(c, src), line))
        elif c.type == "namespace_import":
            ident = next((x for x in c.named_children if x.type == "identifier"), None)
            out.append(Import(mod, "*", _text(ident, src) if ident else None, line))
        elif c.type == "named_imports":
            for spec in c.named_children:
                if spec.type != "import_specifier":
                    continue
                n = spec.child_by_field_name("name")
                a = spec.child_by_field_name("alias")
                out.append(Import(mod, _text(n, src), _text(a, src) if a else None, line))


def _ts_param_types(fn: Node, src: bytes) -> dict[str, str]:
    out: dict[str, str] = {}
    params = fn.child_by_field_name("parameters")
    if params is None:
        return out
    for p in params.named_children:
        pattern = p.child_by_field_name("pattern")
        ann = p.child_by_field_name("type")
        if pattern is not None and pattern.type == "identifier" and ann is not None:
            out[_text(pattern, src)] = _clean_type(_text(ann, src).lstrip(":"))
    return out


def _ts_local_types(fn: Node, src: bytes) -> dict[str, str]:
    out: dict[str, str] = {}
    stack = list(fn.children)
    while stack:
        n = stack.pop()
        if n.type == "variable_declarator":
            name = n.child_by_field_name("name")
            value = n.child_by_field_name("value")
            ann = n.child_by_field_name("type")
            if name is not None and name.type == "identifier":
                if ann is not None:
                    out[_text(name, src)] = _clean_type(_text(ann, src).lstrip(":"))
                elif value is not None and value.type == "new_expression":
                    ctor = value.child_by_field_name("constructor")
                    if ctor is not None:
                        out[_text(name, src)] = _text(ctor, src).rsplit(".", 1)[-1]
        if n.type in ("function_declaration", "method_definition", "class_declaration", "class"):
            continue
        stack.extend(n.children)
    return out


def _collect_ts_calls(node: Node, src: bytes, out: list[Call], param_types: dict[str, str]):
    stack = list(node.children)
    while stack:
        n = stack.pop()
        if n.type in ("call_expression", "new_expression"):
            fn = n.child_by_field_name("function") or n.child_by_field_name("constructor")
            if fn is not None:
                full = _text(fn, src)
                if fn.type == "identifier":
                    out.append(Call(full, full, n.start_point[0] + 1))
                elif fn.type == "member_expression":
                    prop = fn.child_by_field_name("property")
                    obj = fn.child_by_field_name("object")
                    if prop is not None:
                        rtype = None
                        if obj is not None and obj.type == "identifier":
                            rtype = param_types.get(_text(obj, src))
                        out.append(Call(_text(prop, src), full, n.start_point[0] + 1, rtype))
        if n.type in ("function_declaration", "method_definition", "class_declaration", "class"):
            continue
        stack.extend(n.children)
