"""Turn raw call sites into edges between symbols."""

from collections import defaultdict
from pathlib import PurePosixPath

from .. import db

AMBIGUOUS_LIMIT = 6

CONFIDENCE = {"typed": 1.0, "self": 1.0, "import": 1.0, "inherited": 0.9, "local": 0.9,
              "unique": 0.7}


def is_test_path(path: str) -> bool:
    p = path.lower()
    return ("/tests/" in f"/{p}" or "/test/" in f"/{p}" or p.startswith("test")
            or "/test_" in f"/{p}" or p.endswith((".test.ts", ".spec.ts", ".test.js", ".spec.js")))


def module_names_for(path: str, language: str) -> set[str]:
    p = PurePosixPath(path)
    if language == "python":
        parts = list(p.with_suffix("").parts)
        if parts and parts[-1] == "__init__":
            parts = parts[:-1]
    else:
        parts = list(p.with_suffix("").parts)
        if parts and parts[-1] == "index":
            parts = parts[:-1]
    names = set()
    for i in range(len(parts)):
        names.add(".".join(parts[i:]))
    return names


def resolve_relative(from_path: str, module: str, language: str) -> str | None:
    base = PurePosixPath(from_path).parent
    if language == "python":
        dots = len(module) - len(module.lstrip("."))
        if dots == 0:
            return None
        for _ in range(dots - 1):
            base = base.parent
        rest = module[dots:]
        tail = rest.replace(".", "/") if rest else ""
        joined = str(base / tail) if tail else str(base)
        return joined.strip("/").replace("/", ".") or None
    if module.startswith("."):
        target = (base / module)
        parts = []
        for seg in target.parts:
            if seg == "..":
                if parts:
                    parts.pop()
            elif seg not in (".", ""):
                parts.append(seg)
        return ".".join(parts) or None
    return None


def rebuild_edges(repo_id: int) -> dict:
    with db.connect() as conn:
        files = conn.execute(
            "SELECT id, path, language FROM files WHERE repo_id = %s", (repo_id,)).fetchall()
        symbols = conn.execute(
            "SELECT id, file_id, name, qualname, kind, parent, bases FROM symbols WHERE repo_id = %s",
            (repo_id,)).fetchall()
        imports = conn.execute(
            "SELECT i.file_id, i.module, i.name, i.alias FROM imports i "
            "JOIN files f ON f.id = i.file_id WHERE f.repo_id = %s", (repo_id,)).fetchall()
        refs = conn.execute(
            "SELECT r.caller_id, r.name, r.expr AS full, r.line, r.receiver_type FROM call_refs r "
            "JOIN symbols s ON s.id = r.caller_id WHERE s.repo_id = %s", (repo_id,)).fetchall()

    file_by_id = {f["id"]: f for f in files}
    files_by_module: dict[str, set[int]] = defaultdict(set)
    for f in files:
        for m in module_names_for(f["path"], f["language"]):
            files_by_module[m].add(f["id"])

    sym_by_id = {s["id"]: s for s in symbols}
    by_name: dict[str, list] = defaultdict(list)
    by_file_name: dict[tuple, list] = defaultdict(list)
    by_file_qual: dict[tuple, int] = {}
    by_qual: dict[str, list] = defaultdict(list)
    for s in symbols:
        by_name[s["name"]].append(s)
        by_file_name[(s["file_id"], s["name"])].append(s)
        by_file_qual[(s["file_id"], s["qualname"])] = s["id"]
        by_qual[s["qualname"]].append(s)

    class_bases: dict[str, list[str]] = {}
    for s in symbols:
        if s["kind"] == "class":
            class_bases.setdefault(s["qualname"], s["bases"] or [])
            class_bases.setdefault(s["name"], s["bases"] or [])

    def inherited(class_qual: str, method: str, hops: int = 6) -> list[int]:
        """Look for `method` on the class's bases, breadth first, by name within the repo."""
        queue, seen, found = list(class_bases.get(class_qual, [])), set(), []
        while queue and hops:
            hops -= 1
            nxt = []
            for base in queue:
                if base in seen:
                    continue
                seen.add(base)
                found += [s["id"] for s in by_qual.get(f"{base}.{method}", [])]
                found += [s["id"] for k, syms in by_qual.items()
                          if k.endswith(f".{base}.{method}") for s in syms]
                nxt += class_bases.get(base, [])
            if found:
                return found
            queue = nxt
        return found

    imports_by_file: dict[int, list] = defaultdict(list)
    for i in imports:
        imports_by_file[i["file_id"]].append(i)

    def files_for_module(module: str, from_file: dict) -> set[int]:
        if module.startswith("."):
            abs_mod = resolve_relative(from_file["path"], module, from_file["language"])
            return files_by_module.get(abs_mod, set()) if abs_mod else set()
        return files_by_module.get(module, set())

    def via_imports(caller_file: dict, name: str, full: str) -> list[int]:
        head = full.split(".")[0].split("(")[0]
        hits: list[int] = []
        for imp in imports_by_file[caller_file["id"]]:
            local = imp["alias"] or imp["name"]
            if imp["name"] is None or imp["name"] in ("*", "default"):
                # `import pkg.mod` / `import * as ns` / wildcard
                alias = imp["alias"] or imp["module"].split(".")[-1]
                if imp["name"] == "*" and imp["alias"] is None or head == alias and "." in full:
                    for fid in files_for_module(imp["module"], caller_file):
                        hits += [s["id"] for s in by_file_name.get((fid, name), [])]
                continue
            if local == head or local == name:
                for fid in files_for_module(imp["module"], caller_file):
                    hits += [s["id"] for s in by_file_name.get((fid, imp["name"]), [])]
                if not hits and local == head and "." in full:
                    # `from . import helpers` then `helpers.fmt()`: the name is a submodule
                    sep = "" if imp["module"].endswith(".") else "."
                    for fid in files_for_module(f"{imp['module']}{sep}{imp['name']}", caller_file):
                        hits += [s["id"] for s in by_file_name.get((fid, name), [])]
        return hits

    edges: dict[tuple, tuple[str, float]] = {}
    stats = defaultdict(int)

    def add(caller_id, callee_ids, line, how):
        conf = CONFIDENCE.get(how, round(1 / max(len(callee_ids), 1), 2))
        for cid in callee_ids:
            if cid == caller_id:
                continue
            edges.setdefault((caller_id, cid, line), (how, conf))
        stats[how] += 1

    def drop_test_defs(cands, caller_file):
        if is_test_path(caller_file["path"]):
            return cands
        kept = [c for c in cands if not is_test_path(file_by_id[c["file_id"]]["path"])]
        return kept or cands

    for r in refs:
        caller = sym_by_id.get(r["caller_id"])
        if caller is None:
            continue
        cfile = file_by_id[caller["file_id"]]
        name, full, line = r["name"], r["full"], r["line"]
        head = full.split(".")[0]
        dotted = "." in full

        # `ctx.invoke(...)` where the signature says `ctx: Context`
        if r["receiver_type"]:
            typed = by_qual.get(f"{r['receiver_type']}.{name}")
            if typed:
                add(caller["id"], [t["id"] for t in typed], line, "typed")
                continue

        if (head in ("self", "cls", "this") or head.startswith("super(")) and caller["parent"]:
            if not head.startswith("super"):
                own = by_file_qual.get((cfile["id"], f"{caller['parent']}.{name}"))
                if own:
                    add(caller["id"], [own], line, "self")
                    continue
            up = inherited(caller["parent"], name)
            if up:
                add(caller["id"], up, line, "inherited")
                continue
            same_file = [s["id"] for s in by_file_name.get((cfile["id"], name), [])
                         if s["kind"] == "method"]
            if same_file:
                add(caller["id"], same_file, line, "local")
                continue

        if not dotted:
            local = [s["id"] for s in by_file_name.get((cfile["id"], name), [])
                     if s["kind"] in ("function", "class")]
            if local:
                add(caller["id"], local, line, "local")
                continue

        imported = via_imports(cfile, name, full)
        if imported:
            add(caller["id"], imported, line, "import")
            continue

        if dotted:
            # unknown receiver: fall back to every method with that name, within reason
            methods = drop_test_defs(
                [s for s in by_name.get(name, []) if s["kind"] == "method"], cfile)
            if len(methods) == 1:
                add(caller["id"], [methods[0]["id"]], line, "unique")
            elif 1 < len(methods) <= AMBIGUOUS_LIMIT:
                add(caller["id"], [m["id"] for m in methods], line, "ambiguous")
            else:
                stats["unresolved"] += 1
            continue

        candidates = drop_test_defs(
            [s for s in by_name.get(name, []) if s["kind"] in ("function", "class")], cfile)
        if len(candidates) == 1:
            add(caller["id"], [candidates[0]["id"]], line, "unique")
        elif 1 < len(candidates) <= AMBIGUOUS_LIMIT:
            add(caller["id"], [c["id"] for c in candidates], line, "ambiguous")
        else:
            stats["unresolved"] += 1

    with db.connect() as conn:
        conn.execute(
            "DELETE FROM calls WHERE caller_id IN (SELECT id FROM symbols WHERE repo_id = %s)",
            (repo_id,))
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO calls (caller_id, callee_id, line, resolved_by, confidence) "
                "VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
                [(a, b, ln, how, conf) for (a, b, ln), (how, conf) in edges.items()])
        conn.commit()

    stats["edges"] = len(edges)
    return dict(stats)
