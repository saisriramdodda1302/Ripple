import hashlib
import subprocess
import time
from pathlib import Path

from .. import db
from ..config import settings
from .embed import embed_texts, symbol_text
from .graph import rebuild_edges
from .parsers import LANG_BY_EXT, parse_file

SKIP_DIRS = {
    ".git", "node_modules", "__pycache__", ".venv", "venv", "env", "dist", "build",
    ".mypy_cache", ".pytest_cache", ".tox", "site-packages", ".next", "coverage",
}
MAX_FILE_BYTES = 1_000_000


def repo_name_from(source: str) -> str:
    s = source.rstrip("/")
    s = s.removesuffix(".git")
    return s.rsplit("/", 1)[-1]


def ensure_checkout(source: str, name: str) -> Path:
    local = Path(source)
    if local.exists():
        return local.resolve()
    dest = settings.repos_dir / name
    settings.repos_dir.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        subprocess.run(["git", "-C", str(dest), "pull", "--ff-only", "-q"], check=False)
    else:
        subprocess.run(["git", "clone", "--depth", "1", "-q", source, str(dest)], check=True)
    return dest


def head_sha(root: Path) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def iter_source_files(root: Path):
    for p in root.rglob("*"):
        if not p.is_file() or p.suffix not in LANG_BY_EXT:
            continue
        if any(part in SKIP_DIRS for part in p.relative_to(root).parts):
            continue
        if p.name.endswith((".min.js", ".d.ts")) or p.stat().st_size > MAX_FILE_BYTES:
            continue
        yield p


def file_sha(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def index_repo(source: str, name: str | None = None, only_paths: set[str] | None = None,
               embed: bool = True, log=print) -> dict:
    t0 = time.time()
    name = name or repo_name_from(source)
    root = ensure_checkout(source, name)
    url = source if source.startswith(("http", "git@")) else None

    with db.connect() as conn:
        repo = conn.execute(
            "INSERT INTO repos (name, url, root, commit_sha) VALUES (%s, %s, %s, %s) "
            "ON CONFLICT (name) DO UPDATE SET root = EXCLUDED.root, "
            "url = COALESCE(EXCLUDED.url, repos.url), commit_sha = EXCLUDED.commit_sha "
            "RETURNING id", (name, url, str(root), head_sha(root))).fetchone()
        repo_id = repo["id"]
        known = {r["path"]: r for r in conn.execute(
            "SELECT id, path, sha FROM files WHERE repo_id = %s", (repo_id,)).fetchall()}
        conn.commit()

    seen, changed, parsed_count, symbol_count = set(), [], 0, 0
    for path in iter_source_files(root):
        rel = path.relative_to(root).as_posix()
        seen.add(rel)
        if only_paths is not None and rel not in only_paths:
            continue
        sha = file_sha(path)
        prev = known.get(rel)
        if prev and prev["sha"] == sha:
            continue
        pf = parse_file(path, rel)
        if pf is None:
            continue
        parsed_count += 1
        changed.append((pf, sha))

    removed = [p for p in known if p not in seen] if only_paths is None else []

    with db.connect() as conn:
        if removed:
            conn.execute("DELETE FROM files WHERE repo_id = %s AND path = ANY(%s)",
                         (repo_id, removed))
        pending: list[tuple[int, str]] = []
        for pf, sha in changed:
            conn.execute("DELETE FROM files WHERE repo_id = %s AND path = %s", (repo_id, pf.path))
            fid = conn.execute(
                "INSERT INTO files (repo_id, path, language, sha) VALUES (%s, %s, %s, %s) "
                "RETURNING id", (repo_id, pf.path, pf.language, sha)).fetchone()["id"]
            if pf.imports:
                with conn.cursor() as cur:
                    cur.executemany(
                        "INSERT INTO imports (file_id, module, name, alias, line) "
                        "VALUES (%s, %s, %s, %s, %s)",
                        [(fid, i.module, i.name, i.alias, i.line) for i in pf.imports])
            for s in pf.symbols:
                sid = conn.execute(
                    "INSERT INTO symbols (repo_id, file_id, name, qualname, kind, parent, bases, "
                    "start_line, end_line, signature, docstring, code) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
                    (repo_id, fid, s.name, s.qualname, s.kind, s.parent, s.bases, s.start_line,
                     s.end_line, s.signature, s.docstring, s.code)).fetchone()["id"]
                symbol_count += 1
                if s.calls:
                    with conn.cursor() as cur:
                        cur.executemany(
                            "INSERT INTO call_refs (caller_id, name, expr, line, receiver_type) "
                            "VALUES (%s, %s, %s, %s, %s)",
                            [(sid, c.name, c.full, c.line, c.receiver_type) for c in s.calls])
                pending.append((sid, symbol_text(pf.path, s.signature, s.docstring, s.code)))
        conn.commit()

    if embed and pending:
        log(f"embedding {len(pending)} symbols")
        vectors = embed_texts([t for _, t in pending])
        with db.connect() as conn:
            with conn.cursor() as cur:
                cur.executemany("UPDATE symbols SET embedding = %s WHERE id = %s",
                                [(v, sid) for (sid, _), v in zip(pending, vectors)])
            conn.commit()

    edge_stats = rebuild_edges(repo_id)

    with db.connect() as conn:
        conn.execute("UPDATE repos SET indexed_at = now() WHERE id = %s", (repo_id,))
        conn.execute("DELETE FROM query_cache WHERE repo_id = %s", (repo_id,))
        conn.commit()

    report = {
        "repo": name, "repo_id": repo_id, "files_parsed": parsed_count,
        "files_removed": len(removed), "symbols_added": symbol_count,
        "edges": edge_stats, "seconds": round(time.time() - t0, 2),
    }
    log(report)
    return report


def changed_files_between(root: Path, before: str, after: str) -> set[str]:
    out = subprocess.run(["git", "-C", str(root), "diff", "--name-only", before, after],
                         capture_output=True, text=True, check=True)
    return {line.strip() for line in out.stdout.splitlines() if line.strip()}
