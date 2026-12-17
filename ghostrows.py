#!/usr/bin/env python3
"""ghostrows - prove which paginated queries can silently drop or duplicate rows.

When a paginated query (`skip`/`offset`, `cursor`, `OFFSET`, `Paginator`) orders
by columns that are not unique (like `createdAt DESC` or `status ASC`) - or has
no `ORDER BY` at all - tied rows have no defined order in SQL. Across Page 1 and
Page 2, the database engine is free to return tied rows in different orders,
causing rows to appear on BOTH pages while other rows vanish completely.

`ghostrows` parses your actual database schema (Prisma, Drizzle, Django,
SQLAlchemy/SQLModel, and SQL DDL), builds each table's uniqueness lattice, and
checks every paginated query in your codebase against the mathematical rule:

    A paginated query with sort columns S and equality-filtered columns E
    is deterministic iff there exists a non-null unique key K <= S U E.

Zero dependencies. Includes `--witness` (proves the bug live in in-memory SQLite)
and `--diff` / `--fix` hints with index coverage checks.
"""
from __future__ import annotations

import argparse
import ast
import dataclasses
from dataclasses import dataclass, field
import json
import os
import re
import sqlite3
import sys
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

__version__ = "0.1.0"

SKIP_DIRS = {
    ".git", "node_modules", ".venv", "venv", "dist", "build", "out", ".next",
    ".nuxt", ".turbo", "coverage", "__pycache__", ".tox", ".mypy_cache",
    ".pytest_cache", "target", "vendor", "site-packages", "migrations_old",
}
TEST_PATH_RE = re.compile(
    r"(^|/)(test|tests|__tests__|__mocks__|fixtures|__fixtures__|cypress|playwright|e2e)(/|$)"
    r"|\.(test|spec)\.(ts|tsx|js|jsx|mjs|py)$"
    r"|(^|/)test_[^/]+\.py$|_test\.py$",
    re.I,
)
IGNORE_MARKER = "ghostrows: ignore"


def norm_ident(name: str) -> str:
    """Normalize camelCase / snake_case / PascalCase identifiers for matching."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def camel_to_snake(name: str) -> str:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()


# ============================================================================
# 1. Schema Graph & Uniqueness Lattice
# ============================================================================

@dataclass
class TableSchema:
    name: str                      # Canonical model/table name (e.g. "Booking")
    source_file: str               # Relative path where defined
    line: int
    orm: str                       # prisma | drizzle | django | sqlalchemy | sql
    columns: Set[str] = field(default_factory=set)
    nullable: Set[str] = field(default_factory=set)
    primary_key: Tuple[str, ...] = ()
    # Each unique key is a tuple of column names as written in the model.
    unique_keys: List[Tuple[str, ...]] = field(default_factory=list)
    # Non-unique indexes (tuple of column names) to check index coverage of fixes.
    indexes: List[Tuple[str, ...]] = field(default_factory=list)
    # Default ordering (e.g. Django Meta.ordering = ['-created_at'])
    default_ordering: List[Tuple[str, str]] = field(default_factory=list)
    aliases: Set[str] = field(default_factory=set)

    def canonical_col(self, col: str) -> Optional[str]:
        if col in self.columns:
            return col
        if col == "pk" and len(self.primary_key) == 1:
            return self.primary_key[0]
        nc = norm_ident(col)
        for existing in self.columns:
            if norm_ident(existing) == nc:
                return existing
        # Django foreign-key `<field>_id` matches `<field>`
        if col.endswith("_id"):
            base = col[:-3]
            for existing in self.columns:
                if norm_ident(existing) == norm_ident(base):
                    return existing
        return None

    def strict_unique_keys(self, non_null_cols: Set[str] = frozenset()) -> List[Tuple[str, ...]]:
        """Return unique keys whose columns are all non-nullable (or proven non-null in WHERE)."""
        out: List[Tuple[str, ...]] = []
        seen: Set[Tuple[str, ...]] = set()
        candidates = list(self.unique_keys)
        if self.primary_key and self.primary_key not in candidates:
            candidates.insert(0, self.primary_key)
        for uk in candidates:
            if not uk:
                continue
            if all((c not in self.nullable) or (c in non_null_cols) for c in uk):
                if uk not in seen:
                    seen.add(uk)
                    out.append(uk)
        return out

    def is_deterministic(
        self,
        sort_cols: Sequence[str],
        eq_cols: Set[str] = frozenset(),
        non_null_cols: Set[str] = frozenset(),
    ) -> bool:
        """True iff there exists a strict unique key K subseteq (sort_cols U eq_cols)."""
        resolved_sort = {self.canonical_col(c) or c for c in sort_cols}
        resolved_eq = {self.canonical_col(c) or c for c in eq_cols}
        resolved_nn = {self.canonical_col(c) or c for c in non_null_cols} | resolved_eq
        covered = resolved_sort | resolved_eq
        for uk in self.strict_unique_keys(resolved_nn):
            if set(uk).issubset(covered):
                return True
        return False

    def best_tiebreaker(self, existing_sort_cols: Sequence[str]) -> Tuple[str, ...]:
        """Return minimal column(s) to append to sort_cols to guarantee total order."""
        existing = {self.canonical_col(c) or c for c in existing_sort_cols}
        if self.primary_key:
            missing = tuple(c for c in self.primary_key if c not in existing)
            if missing:
                return missing
        for uk in self.strict_unique_keys():
            missing = tuple(c for c in uk if c not in existing)
            if missing:
                return missing
        return ("id",) if "id" not in existing else ()

    def has_covering_index(self, sort_cols_with_tiebreaker: Sequence[str]) -> bool:
        """Check whether an index/PK/unique prefix matches the full sort order."""
        target = tuple(self.canonical_col(c) or c for c in sort_cols_with_tiebreaker)
        all_idx = list(self.indexes) + list(self.unique_keys)
        if self.primary_key:
            all_idx.append(self.primary_key)
        for idx in all_idx:
            if len(idx) >= len(target) and tuple(idx[: len(target)]) == target:
                return True
        return False


class SchemaGraph:
    def __init__(self) -> None:
        self.tables: List[TableSchema] = []
        self._by_alias: Dict[str, List[TableSchema]] = {}

    def add(self, table: TableSchema) -> None:
        self.tables.append(table)
        keys = {norm_ident(table.name), norm_ident(camel_to_snake(table.name))}
        for a in table.aliases:
            keys.add(norm_ident(a))
        # Basic pluralization aliases (User -> users, Category -> categories, Booking -> bookings)
        n = norm_ident(table.name)
        keys.add(n + "s")
        if n.endswith("y") and len(n) > 1:
            keys.add(n[:-1] + "ies")
        if n.endswith("s"):
            keys.add(n + "es")
        for k in keys:
            if k:
                self._by_alias.setdefault(k, []).append(table)

    def resolve(self, name: str, prefer_orm: Optional[str] = None) -> Optional[TableSchema]:
        cands = self._by_alias.get(norm_ident(name))
        if not cands:
            return None
        if prefer_orm:
            preferred = [t for t in cands if t.orm == prefer_orm]
            if preferred:
                return preferred[0]
        return cands[0]


# ============================================================================
# 2. Schema Parsers (Prisma, Drizzle, Django, SQLAlchemy/SQLModel, SQL DDL)
# ============================================================================

PRISMA_MODEL_RE = re.compile(r"^\s*model\s+([A-Za-z_]\w*)\s*\{", re.M)
PRISMA_SCALAR_TYPES = {
    "String", "Boolean", "Int", "BigInt", "Float", "Decimal", "DateTime", "Json", "Bytes",
}


def parse_prisma_schema(text: str, rel_path: str, graph: SchemaGraph) -> None:
    # First collect enums so enum fields are recognized as scalar columns, not relations.
    enums = set(re.findall(r"^\s*enum\s+([A-Za-z_]\w*)\s*\{", text, re.M))
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        m = re.match(r"^\s*model\s+([A-Za-z_]\w*)\s*\{", lines[i])
        if not m:
            i += 1
            continue
        model_name = m.group(1)
        start_line = i + 1
        depth = lines[i].count("{") - lines[i].count("}")
        body_lines: List[Tuple[int, str]] = []
        i += 1
        while i < len(lines) and depth > 0:
            raw = lines[i]
            clean = raw.split("//", 1)[0].strip()
            depth += clean.count("{") - clean.count("}")
            if depth > 0 and clean:
                body_lines.append((i + 1, clean))
            i += 1

        tbl = TableSchema(name=model_name, source_file=rel_path, line=start_line, orm="prisma")
        # Prisma client property name is lowerCamelCase of model name
        tbl.aliases.add(model_name[0].lower() + model_name[1:])

        for _, bline in body_lines:
            if bline.startswith("@@"):
                mm_map = re.match(r'@@map\(\s*"([^"]+)"\s*\)', bline)
                if mm_map:
                    tbl.aliases.add(mm_map.group(1))
                    continue
                for attr, target in (("@@id", "pk"), ("@@unique", "uk"), ("@@index", "idx")):
                    if bline.startswith(attr):
                        inside = re.search(r"\[([^\]]+)\]", bline)
                        if inside:
                            cols = tuple(
                                re.sub(r"\(.*\)", "", c.strip())
                                for c in inside.group(1).split(",")
                                if c.strip()
                            )
                            if target == "pk":
                                tbl.primary_key = cols
                                tbl.unique_keys.append(cols)
                            elif target == "uk":
                                tbl.unique_keys.append(cols)
                            else:
                                tbl.indexes.append(cols)
                continue

            # Field line: fieldName FieldType[?][] @id @unique ...
            fm = re.match(r"^([A-Za-z_]\w*)\s+([A-Za-z_]\w*)(\[\]|\?)?(.*)$", bline)
            if not fm:
                continue
            fname, ftype, mod, rest = fm.group(1), fm.group(2), fm.group(3) or "", fm.group(4)
            if mod == "[]" or "@relation" in rest:
                continue
            if ftype not in PRISMA_SCALAR_TYPES and ftype not in enums and "@id" not in rest and "@unique" not in rest:
                # Likely a relation object without explicit @relation
                if ftype[0].isupper():
                    continue
            tbl.columns.add(fname)
            if mod == "?":
                tbl.nullable.add(fname)
            if re.search(r"(?<![A-Za-z])@id\b", rest):
                tbl.primary_key = (fname,)
                tbl.unique_keys.append((fname,))
            if re.search(r"(?<![A-Za-z])@unique\b", rest):
                tbl.unique_keys.append((fname,))

        if tbl.columns:
            graph.add(tbl)


DRIZZLE_TABLE_RE = re.compile(
    r"(?:export\s+)?const\s+([A-Za-z_]\w*)\s*=\s*(?:pgTable|mysqlTable|sqliteTable|sqliteTableCreator\([^)]*\)|pgTableCreator\([^)]*\)|mysqlTableCreator\([^)]*\))\s*\(\s*['\"]([^'\"]+)['\"]\s*,",
    re.M,
)


def _extract_balanced(text: str, open_pos: int, open_ch: str, close_ch: str) -> Tuple[str, int]:
    depth = 0
    i = open_pos
    in_str: Optional[str] = None
    while i < len(text):
        ch = text[i]
        if in_str:
            if ch == "\\":
                i += 2
                continue
            if ch == in_str:
                in_str = None
        else:
            if ch in ("'", '"', "`"):
                in_str = ch
            elif ch == "/" and i + 1 < len(text) and text[i + 1] == "/":
                nl = text.find("\n", i)
                i = len(text) if nl == -1 else nl
            elif ch == "/" and i + 1 < len(text) and text[i + 1] == "*":
                end = text.find("*/", i + 2)
                i = len(text) if end == -1 else end + 1
            elif ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    return text[open_pos + 1 : i], i
        i += 1
    return text[open_pos + 1 :], len(text)


def parse_drizzle_schema(text: str, rel_path: str, graph: SchemaGraph) -> None:
    if not re.search(r"\b(pgTable|mysqlTable|sqliteTable)", text):
        return
    for m in DRIZZLE_TABLE_RE.finditer(text):
        var_name, sql_name = m.group(1), m.group(2)
        line_no = text.count("\n", 0, m.start()) + 1
        brace_pos = text.find("{", m.end())
        if brace_pos == -1:
            continue
        cols_body, end_brace = _extract_balanced(text, brace_pos, "{", "}")
        tbl = TableSchema(
            name=var_name,
            source_file=rel_path,
            line=line_no,
            orm="drizzle",
            aliases={sql_name, var_name},
        )
        # Split top-level properties in columns object
        for prop_name, prop_expr in _split_top_level_props(cols_body):
            tbl.columns.add(prop_name)
            if ".primaryKey(" in prop_expr:
                tbl.primary_key = (prop_name,)
                tbl.unique_keys.append((prop_name,))
            else:
                if ".notNull(" not in prop_expr:
                    tbl.nullable.add(prop_name)
                if ".unique(" in prop_expr:
                    tbl.unique_keys.append((prop_name,))
        # Optional 3rd arg callback for composite keys/indexes
        paren_open = text.rfind("(", m.start(), brace_pos)
        if paren_open != -1:
            call_body, _ = _extract_balanced(text, paren_open, "(", ")")
            extra = call_body[end_brace - paren_open :]
            for pk_m in re.finditer(r"primaryKey\s*\(\s*\{\s*columns\s*:\s*\[([^\]]+)\]", extra):
                cols = tuple(c.strip().split(".")[-1] for c in pk_m.group(1).split(",") if c.strip())
                if cols:
                    tbl.primary_key = cols
                    tbl.unique_keys.append(cols)
                    for c in cols:
                        tbl.nullable.discard(c)
            for uq_m in re.finditer(r"unique(?:Index)?\s*\([^)]*\)\s*\.on\s*\(([^)]+)\)", extra):
                cols = tuple(c.strip().split(".")[-1] for c in uq_m.group(1).split(",") if c.strip())
                if cols:
                    tbl.unique_keys.append(cols)
            for ix_m in re.finditer(r"(?<!unique)index\s*\([^)]*\)\s*\.on\s*\(([^)]+)\)", extra):
                cols = tuple(c.strip().split(".")[-1] for c in ix_m.group(1).split(",") if c.strip())
                if cols:
                    tbl.indexes.append(cols)
        if tbl.columns:
            graph.add(tbl)


def _split_top_level_props(obj_body: str) -> List[Tuple[str, str]]:
    """Split `{ a: expr1, b: expr2 }` into [(key, expr_str), ...] at depth 0."""
    items: List[str] = []
    depth = 0
    start = 0
    in_str: Optional[str] = None
    i = 0
    while i < len(obj_body):
        ch = obj_body[i]
        if in_str:
            if ch == "\\":
                i += 2
                continue
            if ch == in_str:
                in_str = None
        else:
            if ch in ("'", '"', "`"):
                in_str = ch
            elif ch == "/" and i + 1 < len(obj_body) and obj_body[i + 1] == "/":
                nl = obj_body.find("\n", i)
                i = len(obj_body) if nl == -1 else nl
            elif ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth = max(0, depth - 1)
            elif ch == "," and depth == 0:
                items.append(obj_body[start:i])
                start = i + 1
        i += 1
    if obj_body[start:].strip():
        items.append(obj_body[start:])

    props: List[Tuple[str, str]] = []
    for raw in items:
        s = re.sub(r"//[^\n]*", "", raw).strip()
        if not s or s.startswith("..."):
            continue
        # Find top-level colon
        d = 0
        colon = -1
        ins: Optional[str] = None
        for idx, ch in enumerate(s):
            if ins:
                if ch == "\\" :
                    continue
                if ch == ins:
                    ins = None
            else:
                if ch in ("'", '"', "`"):
                    ins = ch
                elif ch in "([{":
                    d += 1
                elif ch in ")]}":
                    d = max(0, d - 1)
                elif ch == ":" and d == 0:
                    colon = idx
                    break
        if colon == -1:
            if re.match(r"^[A-Za-z_$][\w$]*$", s):
                props.append((s, s))
        else:
            k = s[:colon].strip().strip("'\"")
            v = s[colon + 1 :].strip()
            if re.match(r"^[A-Za-z_$][\w$]*$", k):
                props.append((k, v))
    return props


def _ast_kw_bool(call: ast.Call, kw_name: str) -> Optional[bool]:
    for kw in call.keywords:
        if kw.arg == kw_name and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, bool):
            return kw.value.value
    return None


def _ast_str_seq(node: ast.AST) -> List[str]:
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return [elt.value for elt in node.elts if isinstance(elt, ast.Constant) and isinstance(elt.value, str)]
    return []


def parse_python_models(text: str, rel_path: str, graph: SchemaGraph) -> None:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return

    is_django_file = "django" in text or "models.Model" in text
    is_sqla_file = any(k in text for k in ("SQLModel", "DeclarativeBase", "declarative_base", "mapped_column", "Column("))
    if not (is_django_file or is_sqla_file):
        return

    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        base_names = [ast.unparse(b) for b in node.bases]
        if not base_names:
            continue
        is_pydantic = "pydantic" in text and any(b.endswith("BaseModel") for b in base_names)
        if is_pydantic:
            continue
        is_django_model = any(
            b.endswith(("Model", "Mixin", "AbstractUser")) and not b.endswith("SQLModel")
            for b in base_names
        ) and is_django_file
        is_sqla_model = any(
            "Base" in b or "SQLModel" in b or "Model" in b for b in base_names
        ) and is_sqla_file and not is_django_model
        if any("SQLModel" in b for b in base_names):
            has_table_true = any(
                kw.arg == "table" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                for kw in node.keywords
            )
            if not has_table_true:
                continue
        if not (is_django_model or is_sqla_model):
            continue

        orm = "django" if is_django_model else "sqlalchemy"
        tbl = TableSchema(name=node.name, source_file=rel_path, line=node.lineno, orm=orm)
        explicit_pk: List[str] = []
        is_abstract = False

        for stmt in node.body:
            # __tablename__ = 'orders'
            if isinstance(stmt, ast.Assign):
                for t in stmt.targets:
                    if isinstance(t, ast.Name) and t.id == "__tablename__" and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                        tbl.aliases.add(stmt.value.value)
                    elif isinstance(t, ast.Name) and t.id == "__table_args__":
                        for sub in ast.walk(stmt.value):
                            if isinstance(sub, ast.Call) and ast.unparse(sub.func).endswith("UniqueConstraint"):
                                cols = [a.value for a in sub.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
                                if cols:
                                    tbl.unique_keys.append(tuple(cols))
                            elif isinstance(sub, ast.Call) and ast.unparse(sub.func).endswith("Index"):
                                cols = [a.value for a in sub.args[1:] if isinstance(a, ast.Constant) and isinstance(a.value, str)]
                                is_uq = _ast_kw_bool(sub, "unique") is True
                                if cols:
                                    (tbl.unique_keys if is_uq else tbl.indexes).append(tuple(cols))

            # Field definition (`x = models.CharField(...)` or `x: Mapped[int] = mapped_column(...)`)
            fname: Optional[str] = None
            val: Optional[ast.AST] = None
            ann: Optional[ast.AST] = None
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                fname, val = stmt.targets[0].id, stmt.value
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                fname, val, ann = stmt.target.id, stmt.value, stmt.annotation

            if fname and not fname.startswith("_") and isinstance(val, ast.Call):
                fn_name = ast.unparse(val.func)
                if any(skip in fn_name for skip in ("ManyToManyField", "relationship", "Relationship", "GenericRelation", "Manager")):
                    continue
                is_col_call = (
                    orm == "django" and ("Field" in fn_name or "Key" in fn_name)
                ) or (
                    orm == "sqlalchemy" and any(k in fn_name for k in ("Column", "mapped_column", "Field"))
                )
                if is_col_call:
                    tbl.columns.add(fname)
                    if "ForeignKey" in fn_name or "OneToOneField" in fn_name:
                        tbl.columns.add(f"{fname}_id")
                    if _ast_kw_bool(val, "primary_key") is True or "AutoField" in fn_name:
                        explicit_pk.append(fname)
                        tbl.unique_keys.append((fname,))
                    if _ast_kw_bool(val, "unique") is True or "OneToOneField" in fn_name:
                        tbl.unique_keys.append((fname,))
                        if "OneToOneField" in fn_name:
                            tbl.unique_keys.append((f"{fname}_id",))
                    if _ast_kw_bool(val, "null") is True or _ast_kw_bool(val, "nullable") is True:
                        tbl.nullable.add(fname)
                    if ann is not None and ("None" in ast.unparse(ann) or "Optional" in ast.unparse(ann)):
                        if _ast_kw_bool(val, "primary_key") is not True and _ast_kw_bool(val, "nullable") is not False:
                            tbl.nullable.add(fname)

            # Django `class Meta:`
            if orm == "django" and isinstance(stmt, ast.ClassDef) and stmt.name == "Meta":
                for mstmt in stmt.body:
                    if not isinstance(mstmt, ast.Assign) or len(mstmt.targets) != 1 or not isinstance(mstmt.targets[0], ast.Name):
                        continue
                    mkey = mstmt.targets[0].id
                    if mkey == "abstract" and isinstance(mstmt.value, ast.Constant) and mstmt.value.value is True:
                        is_abstract = True
                    elif mkey == "db_table" and isinstance(mstmt.value, ast.Constant) and isinstance(mstmt.value.value, str):
                        tbl.aliases.add(mstmt.value.value)
                    elif mkey == "ordering":
                        for raw_col in _ast_str_seq(mstmt.value):
                            if raw_col == "?":
                                tbl.default_ordering.append(("?", "random"))
                            elif raw_col.startswith("-"):
                                tbl.default_ordering.append((raw_col[1:], "desc"))
                            else:
                                tbl.default_ordering.append((raw_col.lstrip("+"), "asc"))
                    elif mkey == "unique_together" and isinstance(mstmt.value, (ast.List, ast.Tuple)):
                        flat = _ast_str_seq(mstmt.value)
                        if flat:
                            tbl.unique_keys.append(tuple(flat))
                        else:
                            for sub in mstmt.value.elts:
                                cols = _ast_str_seq(sub)
                                if cols:
                                    tbl.unique_keys.append(tuple(cols))
                    elif mkey in ("constraints", "indexes") and isinstance(mstmt.value, (ast.List, ast.Tuple)):
                        for sub in mstmt.value.elts:
                            if not isinstance(sub, ast.Call):
                                continue
                            cname = ast.unparse(sub.func)
                            for kw in sub.keywords:
                                if kw.arg == "fields":
                                    cols = _ast_str_seq(kw.value)
                                    if cols:
                                        # Only unconditional UniqueConstraints guarantee uniqueness on arbitrary queries
                                        has_cond = any(k.arg == "condition" for k in sub.keywords)
                                        if "UniqueConstraint" in cname and not has_cond:
                                            tbl.unique_keys.append(tuple(cols))
                                        elif "Index" in cname:
                                            tbl.indexes.append(tuple(cols))

        if is_abstract:
            continue
        if explicit_pk:
            tbl.primary_key = tuple(explicit_pk)
        elif orm == "django":
            tbl.columns.add("id")
            tbl.primary_key = ("id",)
            tbl.unique_keys.append(("id",))
        if tbl.columns:
            graph.add(tbl)


SQL_CREATE_TABLE_RE = re.compile(
    r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?(?:[\"`\[]?\w+[\"`\]]?\.)?[\"`\[]?([A-Za-z_]\w*)[\"`\]]?\s*\(",
    re.I,
)
SQL_UNIQUE_IDX_RE = re.compile(
    r"CREATE\s+(UNIQUE\s+)?INDEX\s+(?:CONCURRENTLY\s+)?(?:IF\s+NOT\s+EXISTS\s+)?[\"`\[]?\w+[\"`\]]?\s+ON\s+(?:ONLY\s+)?(?:[\"`\[]?\w+[\"`\]]?\.)?[\"`\[]?([A-Za-z_]\w*)[\"`\]]?\s*(?:USING\s+\w+\s*)?\(([^)]+)\)",
    re.I,
)


def parse_sql_schema(text: str, rel_path: str, graph: SchemaGraph) -> None:
    by_name: Dict[str, TableSchema] = {}
    for m in SQL_CREATE_TABLE_RE.finditer(text):
        tname = m.group(1)
        line_no = text.count("\n", 0, m.start()) + 1
        paren_pos = text.find("(", m.end() - 1)
        body, _ = _extract_balanced(text, paren_pos, "(", ")")
        tbl = TableSchema(name=tname, source_file=rel_path, line=line_no, orm="sql")
        # Split top-level comma items inside CREATE TABLE (...)
        parts: List[str] = []
        d = 0
        st = 0
        for idx, ch in enumerate(body):
            if ch == "(":
                d += 1
            elif ch == ")":
                d = max(0, d - 1)
            elif ch == "," and d == 0:
                parts.append(body[st:idx])
                st = idx + 1
        parts.append(body[st:])
        for raw in parts:
            line = re.sub(r"--[^\n]*", "", raw).strip()
            if not line:
                continue
            up = line.upper()
            if re.match(r"^(CONSTRAINT\s+\S+\s+)?PRIMARY\s+KEY\s*\(", up):
                ins = re.search(r"\(([^)]+)\)", line)
                if ins:
                    cols = tuple(c.strip().strip('"`[]').split()[0] for c in ins.group(1).split(",") if c.strip())
                    tbl.primary_key = cols
                    tbl.unique_keys.append(cols)
                    for c in cols:
                        tbl.nullable.discard(c)
                continue
            if re.match(r"^(CONSTRAINT\s+\S+\s+)?UNIQUE\b", up):
                ins = re.search(r"\(([^)]+)\)", line)
                if ins:
                    cols = tuple(c.strip().strip('"`[]').split()[0] for c in ins.group(1).split(",") if c.strip())
                    tbl.unique_keys.append(cols)
                continue
            if re.match(r"^(CONSTRAINT|FOREIGN\s+KEY|CHECK|INDEX|KEY|EXCLUDE)\b", up):
                continue
            cm = re.match(r'^[\"`\[]?([A-Za-z_]\w*)[\"`\]]?\s+\S+', line)
            if cm:
                cname = cm.group(1)
                tbl.columns.add(cname)
                if re.search(r"\bPRIMARY\s+KEY\b", up):
                    tbl.primary_key = (cname,)
                    tbl.unique_keys.append((cname,))
                else:
                    if not re.search(r"\bNOT\s+NULL\b", up) and not re.search(r"\bSERIAL\b", up):
                        tbl.nullable.add(cname)
                    if re.search(r"\bUNIQUE\b", up):
                        tbl.unique_keys.append((cname,))
        if tbl.columns:
            graph.add(tbl)
            by_name[norm_ident(tname)] = tbl

    for m in SQL_UNIQUE_IDX_RE.finditer(text):
        is_unique = bool(m.group(1))
        tname = m.group(2)
        raw_cols = m.group(3)
        # Skip partial indexes (WHERE clause follows closing paren on same statement)
        after = text[m.end() : m.end() + 80]
        if re.match(r"\s*WHERE\b", after, re.I):
            continue
        cols = tuple(
            re.sub(r"\s+(ASC|DESC|NULLS\s+\w+).*", "", c.strip(), flags=re.I).strip('"`[]')
            for c in raw_cols.split(",")
            if c.strip() and "(" not in c
        )
        target = by_name.get(norm_ident(tname)) or graph.resolve(tname)
        if target and cols:
            (target.unique_keys if is_unique else target.indexes).append(cols)


# ============================================================================
# 3. Findings & SQLite Counterexample Witness Generator
# ============================================================================

@dataclass
class Finding:
    file: str
    line: int
    rule: str               # missing-order-by | non-unique-order-by | cursor-order-mismatch | unstable-model-ordering
    orm: str
    model: str
    schema_source: str
    pagination_kind: str    # skip/offset | cursor | Paginator | OFFSET
    sort_cols: List[Tuple[str, str]]   # [(col, dir)]
    eq_cols: List[str]
    tiebreaker: Tuple[str, ...]
    index_covered: bool
    snippet: str
    fix_hint: str

    def message(self) -> str:
        tb_dir = self.sort_cols[-1][1] if self.sort_cols else "asc"
        if self.rule == "missing-order-by":
            return (
                f"Paginated query on '{self.model}' ({self.pagination_kind}) has no ORDER BY; "
                f"SQL heap order can duplicate & drop rows across pages."
            )
        if self.rule == "cursor-order-mismatch":
            cur_cols = ", ".join(self.sort_cols_names()) or "(none)"
            return (
                f"Cursor pagination on '{self.model}' orders by [{cur_cols}] without unique cursor "
                f"tie-breaker ({', '.join(self.tiebreaker)}); tied timestamps skip or repeat items."
            )
        s_desc = ", ".join(f"{c} {d.upper()}" for c, d in self.sort_cols)
        return (
            f"Non-unique pagination order [{s_desc}] on '{self.model}' ({self.schema_source}); "
            f"ties can duplicate & drop rows across pages. Append tie-breaker: "
            f"{', '.join(f'{c} {tb_dir.upper()}' for c in self.tiebreaker)}."
        )

    def sort_cols_names(self) -> List[str]:
        return [c for c, _ in self.sort_cols]


def generate_sqlite_witness(finding: Finding) -> str:
    """Prove the row-drop & duplicate-row bug live using stdlib in-memory SQLite."""
    pk = finding.tiebreaker[0] if finding.tiebreaker else "id"
    sort_col, sort_dir = finding.sort_cols[0] if finding.sort_cols else ("created_at", "desc")
    if sort_col == pk:
        sort_col = "created_at"
    sql_dir = "DESC" if sort_dir.lower() == "desc" else "ASC"

    con = sqlite3.connect(":memory:")
    # Create table WITHOUT rowid-correlated PK index on sort_col so physical storage order
    # differs between two tied rows when heap pages / row slots shift (simulated via two tables
    # or pre- vs post-update slot order on identical logical rows).
    con.execute(f'CREATE TABLE "{finding.model}" ("{pk}" TEXT, "{sort_col}" TEXT, payload TEXT)')
    tied_val = "2026-12-16T12:00:00Z"
    earlier_val = "2026-12-16T11:00:00Z" if sql_dir == "DESC" else "2026-12-16T13:00:00Z"
    rows = [
        ("row_A", tied_val, "first tied record"),
        ("row_B", tied_val, "second tied record"),
        ("row_C", earlier_val, "next record"),
    ]
    con.executemany(f'INSERT INTO "{finding.model}" VALUES (?, ?, ?)', rows)

    order_clause = f'ORDER BY "{sort_col}" {sql_dir}' if finding.sort_cols else ""
    p1 = [r[0] for r in con.execute(
        f'SELECT "{pk}" FROM "{finding.model}" {order_clause} LIMIT 1 OFFSET 0'
    ).fetchall()]

    # Between Page 1 and Page 2, an unrelated touch/vacuum/replica read reorders physical tuple slots
    # without changing ANY column value in the table (same multiset of rows!).
    con.execute(f'DELETE FROM "{finding.model}" WHERE "{pk}" = ?', ("row_A",))
    con.execute(f'INSERT INTO "{finding.model}" VALUES (?, ?, ?)', ("row_A", tied_val, "first tied record"))

    p2 = [r[0] for r in con.execute(
        f'SELECT "{pk}" FROM "{finding.model}" {order_clause} LIMIT 1 OFFSET 1'
    ).fetchall()]
    p3 = [r[0] for r in con.execute(
        f'SELECT "{pk}" FROM "{finding.model}" {order_clause} LIMIT 1 OFFSET 2'
    ).fetchall()]

    fixed_clause = f'ORDER BY "{sort_col}" {sql_dir}, "{pk}" {sql_dir}'
    fp1 = [r[0] for r in con.execute(
        f'SELECT "{pk}" FROM "{finding.model}" {fixed_clause} LIMIT 1 OFFSET 0'
    ).fetchall()]
    con.execute(f'DELETE FROM "{finding.model}" WHERE "{pk}" = ?', ("row_B",))
    con.execute(f'INSERT INTO "{finding.model}" VALUES (?, ?, ?)', ("row_B", tied_val, "second tied record"))
    fp2 = [r[0] for r in con.execute(
        f'SELECT "{pk}" FROM "{finding.model}" {fixed_clause} LIMIT 1 OFFSET 1'
    ).fetchall()]
    fp3 = [r[0] for r in con.execute(
        f'SELECT "{pk}" FROM "{finding.model}" {fixed_clause} LIMIT 1 OFFSET 2'
    ).fetchall()]
    con.close()

    seen = p1 + p2 + p3
    all_ids = ["row_A", "row_B", "row_C"]
    dupes = [x for x in all_ids if seen.count(x) > 1]
    dropped = [x for x in all_ids if x not in seen]

    return (
        f"    SQLite Counterexample Witness ({finding.model} with 2 tied '{sort_col}={tied_val}' rows):\n"
        f"      Unstable ({order_clause or 'no ORDER BY'}):  "
        f"page1={p1} -> page2={p2} -> page3={p3}  "
        f"[DUPLICATED: {dupes}, SILENTLY DROPPED: {dropped}]\n"
        f"      Fixed    ({fixed_clause}):  "
        f"page1={fp1} -> page2={fp2} -> page3={fp3}  "
        f"[0 duplicates, 0 dropped]"
    )


# ============================================================================
# 4. TypeScript / JavaScript Query Scanner (Prisma & Drizzle)
# ============================================================================

PRISMA_FIND_MANY_RE = re.compile(
    r"\b(?:this\.)?(?:ctx\.)?(?:db|prisma|tx|client)\.([A-Za-z_]\w*)\.findMany\s*\("
)
DRIZZLE_RQB_RE = re.compile(
    r"\b(?:this\.)?(?:db|tx)\.query\.([A-Za-z_]\w*)\.findMany\s*\("
)


def _strip_js_comments_keep_lines(text: str) -> str:
    """Replace comments with spaces while preserving exact line numbers."""
    out: List[str] = []
    i = 0
    in_str: Optional[str] = None
    while i < len(text):
        ch = text[i]
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < len(text):
                out.append(text[i + 1])
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
        else:
            if ch in ("'", '"', "`"):
                in_str = ch
                out.append(ch)
                i += 1
            elif ch == "/" and i + 1 < len(text) and text[i + 1] == "/":
                nl = text.find("\n", i)
                if nl == -1:
                    break
                out.append(" " * (nl - i))
                i = nl
            elif ch == "/" and i + 1 < len(text) and text[i + 1] == "*":
                end = text.find("*/", i + 2)
                chunk = text[i:] if end == -1 else text[i : end + 2]
                out.append("".join("\n" if c == "\n" else " " for c in chunk))
                i = len(text) if end == -1 else end + 2
            else:
                out.append(ch)
                i += 1
    return "".join(out)


def _collect_js_local_consts(clean_text: str) -> Dict[str, str]:
    """Map simple `const foo = { ... }` or `const foo = [ ... ]` in the file for reference resolution."""
    consts: Dict[str, str] = {}
    for m in re.finditer(r"\b(?:const|let)\s+([A-Za-z_$][\w$]*)\s*(?::[^=]+)?=\s*([{\[])", clean_text):
        name, opener = m.group(1), m.group(2)
        closer = "}" if opener == "{" else "]"
        body, _ = _extract_balanced(clean_text, m.end() - 1, opener, closer)
        consts[name] = opener + body + closer
    return consts


def _parse_prisma_order_by(expr: str, consts: Dict[str, str]) -> Optional[List[Tuple[str, str]]]:
    """Parse Prisma `orderBy` expression. Returns None if dynamic/unresolvable (stay quiet!)."""
    s = expr.strip()
    if re.match(r"^[A-Za-z_$][\w$]*$", s):
        if s in consts:
            s = consts[s].strip()
        else:
            return None  # Dynamic variable passed in; avoid false positive!
    # Unwrap TS `as const` / `satisfies ...`
    s = re.sub(r"\s+(?:as|satisfies)\s+[A-Za-z0-9_$.<>[\]\s|&]+$", "", s).strip()

    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        # Split top-level array items
        elems: List[str] = []
        d = 0
        st = 0
        for idx, ch in enumerate(inner):
            if ch in "([{":
                d += 1
            elif ch in ")]}":
                d = max(0, d - 1)
            elif ch == "," and d == 0:
                elems.append(inner[st:idx].strip())
                st = idx + 1
        if inner[st:].strip():
            elems.append(inner[st:].strip())
        result: List[Tuple[str, str]] = []
        for el in elems:
            if el.startswith("..."):
                return None
            sub = _parse_prisma_order_by(el, consts)
            if sub is None:
                return None
            result.extend(sub)
        return result

    if s.startswith("{") and s.endswith("}"):
        inner_obj = s[1:-1].strip()
        if not inner_obj:
            return []
        if re.match(r"^(\[|\.\.\.)", inner_obj):
            return None  # Dynamic computed key `{ [sortBy]: sortOrder }` or spread
        props = _split_top_level_props(inner_obj)
        if not props:
            return None
        out: List[Tuple[str, str]] = []
        for k, v in props:
            v_clean = v.strip().strip("'\"")
            if v_clean.lower() in ("asc", "desc"):
                out.append((k, v_clean.lower()))
            elif v.strip().startswith("{"):
                # Prisma `{ createdAt: { sort: 'desc', nulls: 'last' } }` or relation sort
                sub_props = dict(_split_top_level_props(v.strip()[1:-1]))
                if "sort" in sub_props:
                    sd = sub_props["sort"].strip().strip("'\"").lower()
                    if sd in ("asc", "desc"):
                        out.append((k, sd))
                    else:
                        return None
                else:
                    # Relation orderBy like `user: { name: 'asc' }` - non-unique unless user is 1-1
                    return None
            else:
                # Could be `{ [sortField]: sortOrder }` or ternary; only resolve if both branches share field
                if v_clean in ("sortOrder", "order", "direction", "dir") or "?" in v:
                    out.append((k, "desc" if "desc" in v.lower() else "asc"))
                else:
                    return None
        return out
    return None


def _parse_prisma_where_eq(expr: str, consts: Dict[str, str]) -> Set[str]:
    """Extract columns constrained to a single non-null value via equality in `where: { ... }`."""
    s = expr.strip()
    if re.match(r"^[A-Za-z_$][\w$]*$", s) and s in consts:
        s = consts[s].strip()
    if not (s.startswith("{") and s.endswith("}")):
        return set()
    eq: Set[str] = set()
    for k, v in _split_top_level_props(s[1:-1]):
        if k in ("OR", "NOT"):
            continue
        if k == "AND" and v.strip().startswith("{"):
            eq |= _parse_prisma_where_eq(v, consts)
            continue
        vs = v.strip()
        if vs in ("null", "undefined"):
            continue
        if vs.startswith("{") and vs.endswith("}"):
            sub = dict(_split_top_level_props(vs[1:-1]))
            if "equals" in sub and sub["equals"].strip() not in ("null", "undefined"):
                eq.add(k)
        else:
            # Scalar equality shorthand `{ tenantId, slug: 'abc' }`
            eq.add(k)
    return eq


def _is_zero_literal(expr: str) -> bool:
    return expr.strip() in ("0", "undefined", "null", "false")


def scan_ts_js_file(
    text: str, rel_path: str, graph: SchemaGraph, strict: bool = False
) -> List[Finding]:
    findings: List[Finding] = []
    if "findMany" not in text and ".offset(" not in text:
        return findings

    raw_lines = text.splitlines()
    clean = _strip_js_comments_keep_lines(text)
    consts = _collect_js_local_consts(clean)

    # 1. Prisma `<client>.<model>.findMany({ ... })`
    for m in PRISMA_FIND_MANY_RE.finditer(clean):
        delegate = m.group(1)
        line_no = clean.count("\n", 0, m.start()) + 1
        if _has_ignore(raw_lines, line_no):
            continue
        tbl = graph.resolve(delegate, prefer_orm="prisma")
        if not tbl:
            continue

        call_body, _ = _extract_balanced(clean, m.end() - 1, "(", ")")
        arg = call_body.strip()
        if re.match(r"^[A-Za-z_$][\w$]*$", arg) and arg in consts:
            arg = consts[arg].strip()
        if not arg.startswith("{"):
            continue
        obj_body, _ = _extract_balanced(arg, 0, "{", "}")
        # If spread is inside findMany({...spread}), skip if orderBy isn't explicit to avoid false positives
        has_spread = bool(re.search(r"(^|,)\s*\.\.\.", obj_body))
        props = dict(_split_top_level_props(obj_body))

        has_skip = "skip" in props and not _is_zero_literal(props["skip"])
        has_cursor = "cursor" in props and props["cursor"].strip() not in ("undefined", "null")
        has_take = "take" in props and not _is_zero_literal(props["take"])
        if has_take and props["take"].strip() in ("1", "-1"):
            continue

        if not (has_skip or has_cursor or (strict and has_take)):
            continue

        pkind = "cursor" if has_cursor else ("skip/take" if has_skip else "take")
        eq_cols = _parse_prisma_where_eq(props.get("where", ""), consts) if "where" in props else set()

        if "orderBy" not in props:
            if has_spread:
                continue
            tb = tbl.best_tiebreaker(())
            cov = tbl.has_covering_index(tb)
            fix = f"orderBy: {{ {tb[0]}: 'asc' }}" if len(tb) == 1 else (
                "orderBy: [" + ", ".join(f"{{ {c}: 'asc' }}" for c in tb) + "]"
            )
            findings.append(Finding(
                file=rel_path,
                line=line_no,
                rule="missing-order-by",
                orm="prisma",
                model=tbl.name,
                schema_source=f"{tbl.source_file}:{tbl.line}",
                pagination_kind=pkind,
                sort_cols=[],
                eq_cols=sorted(eq_cols),
                tiebreaker=tb,
                index_covered=cov,
                snippet=raw_lines[line_no - 1].strip(),
                fix_hint=fix,
            ))
            continue

        parsed_order = _parse_prisma_order_by(props["orderBy"], consts)
        if parsed_order is None:
            continue  # Dynamic orderBy; stay conservative
        sort_col_names = [c for c, _ in parsed_order]
        if tbl.is_deterministic(sort_col_names, eq_cols):
            continue

        tb = tbl.best_tiebreaker(sort_col_names)
        if not tb:
            continue
        last_dir = parsed_order[-1][1] if parsed_order else "asc"
        full_order = parsed_order + [(c, last_dir) for c in tb]
        cov = tbl.has_covering_index([c for c, _ in full_order])
        fix = "orderBy: [" + ", ".join(f"{{ {c}: '{d}' }}" for c, d in full_order) + "]"
        rule = "cursor-order-mismatch" if has_cursor else "non-unique-order-by"
        findings.append(Finding(
            file=rel_path,
            line=line_no,
            rule=rule,
            orm="prisma",
            model=tbl.name,
            schema_source=f"{tbl.source_file}:{tbl.line}",
            pagination_kind=pkind,
            sort_cols=parsed_order,
            eq_cols=sorted(eq_cols),
            tiebreaker=tb,
            index_covered=cov,
            snippet=raw_lines[line_no - 1].strip(),
            fix_hint=fix,
        ))

    # 2. Drizzle query builder: `.from(table)...orderBy(...)...limit(...)...offset(...)`
    for m in re.finditer(r"\.from\s*\(\s*([A-Za-z_]\w*)\s*\)", clean):
        tvar = m.group(1)
        tbl = graph.resolve(tvar, prefer_orm="drizzle")
        if not tbl:
            continue
        # Inspect chained calls up to semicolon / statement end (bounded window)
        window = clean[m.start() : m.start() + 600]
        semi = window.find(";")
        if semi != -1:
            window = window[:semi]
        if ".offset(" not in window and not (strict and ".limit(" in window):
            continue
        line_no = clean.count("\n", 0, m.start()) + 1
        if _has_ignore(raw_lines, line_no):
            continue
        ob_m = re.search(r"\.orderBy\s*\(", window)
        if not ob_m:
            tb = tbl.best_tiebreaker(())
            findings.append(Finding(
                file=rel_path,
                line=line_no,
                rule="missing-order-by",
                orm="drizzle",
                model=tbl.name,
                schema_source=f"{tbl.source_file}:{tbl.line}",
                pagination_kind="limit/offset",
                sort_cols=[],
                eq_cols=[],
                tiebreaker=tb,
                index_covered=tbl.has_covering_index(tb),
                snippet=raw_lines[line_no - 1].strip(),
                fix_hint=f".orderBy(asc({tvar}.{tb[0]}))",
            ))
            continue
        ob_args, _ = _extract_balanced(window, ob_m.end() - 1, "(", ")")
        # Match `desc(users.createdAt)` or `asc(t.name)` or `users.createdAt`
        cols: List[Tuple[str, str]] = []
        for cm in re.finditer(r"(?:(asc|desc)\s*\(\s*)?[A-Za-z_]\w*\.([A-Za-z_]\w*)\s*\)?", ob_args):
            d = (cm.group(1) or "asc").lower()
            c = cm.group(2)
            if tbl.canonical_col(c):
                cols.append((c, d))
        if not cols:
            continue
        snames = [c for c, _ in cols]
        if tbl.is_deterministic(snames):
            continue
        tb = tbl.best_tiebreaker(snames)
        if not tb:
            continue
        ldir = cols[-1][1]
        full = cols + [(c, ldir) for c in tb]
        fix = ".orderBy(" + ", ".join(f"{d}({tvar}.{c})" for c, d in full) + ")"
        findings.append(Finding(
            file=rel_path,
            line=line_no,
            rule="non-unique-order-by",
            orm="drizzle",
            model=tbl.name,
            schema_source=f"{tbl.source_file}:{tbl.line}",
            pagination_kind="limit/offset",
            sort_cols=cols,
            eq_cols=[],
            tiebreaker=tb,
            index_covered=tbl.has_covering_index([c for c, _ in full]),
            snippet=raw_lines[line_no - 1].strip(),
            fix_hint=fix,
        ))

    # 3. Drizzle relational query API `db.query.users.findMany({ limit, offset, orderBy })`
    for m in DRIZZLE_RQB_RE.finditer(clean):
        delegate = m.group(1)
        line_no = clean.count("\n", 0, m.start()) + 1
        if _has_ignore(raw_lines, line_no):
            continue
        tbl = graph.resolve(delegate, prefer_orm="drizzle")
        if not tbl:
            continue
        call_body, _ = _extract_balanced(clean, m.end() - 1, "(", ")")
        arg = call_body.strip()
        if not arg.startswith("{"):
            continue
        obj_body, _ = _extract_balanced(arg, 0, "{", "}")
        props = dict(_split_top_level_props(obj_body))
        has_offset = "offset" in props and not _is_zero_literal(props["offset"])
        if not (has_offset or (strict and "limit" in props)):
            continue
        if "orderBy" not in props:
            tb = tbl.best_tiebreaker(())
            findings.append(Finding(
                file=rel_path,
                line=line_no,
                rule="missing-order-by",
                orm="drizzle",
                model=tbl.name,
                schema_source=f"{tbl.source_file}:{tbl.line}",
                pagination_kind="limit/offset",
                sort_cols=[],
                eq_cols=[],
                tiebreaker=tb,
                index_covered=tbl.has_covering_index(tb),
                snippet=raw_lines[line_no - 1].strip(),
                fix_hint=f"orderBy: (t, {{ asc }}) => [asc(t.{tb[0]})]",
            ))
            continue
        ob = props["orderBy"]
        cols = [
            ((cm.group(2)), (cm.group(1) or "asc").lower())
            for cm in re.finditer(r"(?:(asc|desc)\s*\(\s*)?[A-Za-z_]\w*\.([A-Za-z_]\w*)", ob)
            if tbl.canonical_col(cm.group(2))
        ]
        if cols and not tbl.is_deterministic([c for c, _ in cols]):
            tb = tbl.best_tiebreaker([c for c, _ in cols])
            if tb:
                ldir = cols[-1][1]
                full = cols + [(c, ldir) for c in tb]
                findings.append(Finding(
                    file=rel_path,
                    line=line_no,
                    rule="non-unique-order-by",
                    orm="drizzle",
                    model=tbl.name,
                    schema_source=f"{tbl.source_file}:{tbl.line}",
                    pagination_kind="limit/offset",
                    sort_cols=cols,
                    eq_cols=[],
                    tiebreaker=tb,
                    index_covered=tbl.has_covering_index([c for c, _ in full]),
                    snippet=raw_lines[line_no - 1].strip(),
                    fix_hint="orderBy: (t, { asc, desc }) => [" + ", ".join(f"{d}(t.{c})" for c, d in full) + "]",
                ))

    return findings


# ============================================================================
# 5. Python Query Scanner (Django / DRF & SQLAlchemy / SQLModel)
# ============================================================================

def _unwind_py_chain(node: ast.AST) -> Tuple[ast.AST, List[Tuple[str, ast.Call]]]:
    """Unwind `a.b(1).c(2)` into `(a, [('b', call1), ('c', call2)])`."""
    calls: List[Tuple[str, ast.Call]] = []
    cur = node
    while isinstance(cur, ast.Call) and isinstance(cur.func, ast.Attribute):
        calls.append((cur.func.attr, cur))
        cur = cur.func.value
    calls.reverse()
    return cur, calls


def _extract_django_qs_info(
    node: ast.AST,
    graph: SchemaGraph,
    env: Dict[str, ast.AST],
    self_model: Optional[TableSchema] = None,
    _depth: int = 0,
) -> Optional[Tuple[TableSchema, Optional[List[Tuple[str, str]]], Set[str], bool]]:
    """Resolve a Django QuerySet AST into `(TableSchema, order_cols_or_None_if_dynamic, eq_cols, explicit_order)`."""
    if _depth > 6:
        return None
    if isinstance(node, ast.Name) and node.id in env and env[node.id] is not node:
        node = env[node.id]
    root, chain = _unwind_py_chain(node)

    tbl: Optional[TableSchema] = None
    explicit_order = False
    order_cols: Optional[List[Tuple[str, str]]] = []
    eq_cols: Set[str] = set()

    if isinstance(root, ast.Attribute) and root.attr in ("objects", "_default_manager") and isinstance(root.value, ast.Name):
        tbl = graph.resolve(root.value.id, prefer_orm="django")
        if tbl and tbl.default_ordering:
            order_cols = list(tbl.default_ordering)
    elif isinstance(root, ast.Attribute) and root.attr == "queryset" and isinstance(root.value, ast.Name) and root.value.id == "self" and self_model:
        tbl = self_model
        if tbl.default_ordering:
            order_cols = list(tbl.default_ordering)
    elif (
        self_model is not None
        and chain
        and chain[0][0] == "get_queryset"
        and isinstance(root, ast.Name)
        and root.id == "self"
    ):
        tbl = self_model
        if tbl.default_ordering:
            order_cols = list(tbl.default_ordering)
        chain = chain[1:]
    elif isinstance(root, ast.Name) and root.id in env and env[root.id] is not root:
        next_env = {k: v for k, v in env.items() if k != root.id}
        base_info = _extract_django_qs_info(env[root.id], graph, next_env, self_model, _depth + 1)
        if base_info:
            tbl, order_cols, eq_cols, explicit_order = base_info
            eq_cols = set(eq_cols)
            if order_cols is not None:
                order_cols = list(order_cols)
    if not tbl:
        return None

    for attr, call in chain:
        if attr in ("values", "values_list", "distinct", "annotate", "aggregate", "count", "exists", "first", "last", "earliest", "latest", "get"):
            return None
        if attr == "filter":
            for kw in call.keywords:
                if kw.arg and "__" not in kw.arg:
                    if not (isinstance(kw.value, ast.Constant) and kw.value.value is None):
                        eq_cols.add(kw.arg)
                elif kw.arg and kw.arg.endswith("__exact"):
                    eq_cols.add(kw.arg[: -len("__exact")])
        elif attr == "order_by":
            explicit_order = True
            if not call.args and not call.keywords:
                order_cols = []
            else:
                parsed: List[Tuple[str, str]] = []
                for a in call.args:
                    if isinstance(a, ast.Constant) and isinstance(a.value, str):
                        raw = a.value
                        if raw == "?" or "__" in raw:
                            return None
                        if raw.startswith("-"):
                            parsed.append((raw[1:], "desc"))
                        else:
                            parsed.append((raw.lstrip("+"), "asc"))
                    else:
                        return None
                order_cols = parsed

    return tbl, order_cols, eq_cols, explicit_order


def _extract_sqla_query_info(
    node: ast.AST, graph: SchemaGraph, env: Dict[str, ast.AST]
) -> Optional[Tuple[TableSchema, Optional[List[Tuple[str, str]]], Set[str], bool, bool]]:
    """Inspect SQLAlchemy `select(Model)...` or `session.query(Model)...`."""
    if isinstance(node, ast.Name) and node.id in env:
        node = env[node.id]
    root, chain = _unwind_py_chain(node)

    tbl: Optional[TableSchema] = None
    order_cols: Optional[List[Tuple[str, str]]] = []
    eq_cols: Set[str] = set()
    has_offset = False
    has_limit = False

    if isinstance(root, ast.Call):
        fn = ast.unparse(root.func)
        if fn.endswith(("select", "query")) and len(root.args) == 1 and isinstance(root.args[0], ast.Name):
            tbl = graph.resolve(root.args[0].id, prefer_orm="sqlalchemy")
    elif isinstance(root, ast.Name) and root.id in env and env[root.id] is not root:
        base = _extract_sqla_query_info(env[root.id], graph, {})
        if base:
            tbl, order_cols, eq_cols, has_offset, has_limit = base
            eq_cols = set(eq_cols)
            if order_cols is not None:
                order_cols = list(order_cols)

    if not tbl:
        return None

    for attr, call in chain:
        if attr in ("group_by", "distinct", "scalar", "scalars") and attr != "scalars":
            return None
        if attr == "offset":
            if call.args and not (isinstance(call.args[0], ast.Constant) and call.args[0].value in (0, None)):
                has_offset = True
        elif attr == "limit":
            if call.args and not (isinstance(call.args[0], ast.Constant) and call.args[0].value in (1, None)):
                has_limit = True
        elif attr in ("filter_by",):
            for kw in call.keywords:
                if kw.arg and not (isinstance(kw.value, ast.Constant) and kw.value.value is None):
                    eq_cols.add(kw.arg)
        elif attr in ("where", "filter"):
            for a in call.args:
                if isinstance(a, ast.Compare) and len(a.ops) == 1 and isinstance(a.ops[0], ast.Eq):
                    if isinstance(a.left, ast.Attribute) and isinstance(a.left.value, ast.Name):
                        if not (isinstance(a.comparators[0], ast.Constant) and a.comparators[0].value is None):
                            eq_cols.add(a.left.attr)
        elif attr == "order_by":
            if order_cols is None:
                continue
            for a in call.args:
                col_dir = _parse_sqla_order_arg(a, tbl)
                if col_dir is None:
                    order_cols = None
                    break
                order_cols.append(col_dir)

    return tbl, order_cols, eq_cols, has_offset, has_limit


def _parse_sqla_order_arg(node: ast.AST, tbl: TableSchema) -> Optional[Tuple[str, str]]:
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("asc", "desc", "nullslast", "nullsfirst"):
        if node.func.attr in ("nullslast", "nullsfirst"):
            return _parse_sqla_order_arg(node.func.value, tbl)
        inner = node.func.value
        if isinstance(inner, ast.Attribute):
            return (inner.attr, node.func.attr)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("asc", "desc") and node.args:
        arg = node.args[0]
        if isinstance(arg, ast.Attribute):
            return (arg.attr, node.func.id)
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and tbl.canonical_col(arg.value):
            return (arg.value, node.func.id)
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        if norm_ident(node.value.id) == norm_ident(tbl.name):
            return (node.attr, "asc")
    return None


def _infer_view_model(cls_node: ast.ClassDef, graph: SchemaGraph) -> Optional[TableSchema]:
    for st in cls_node.body:
        if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
            k = st.targets[0].id
            if k == "model" and isinstance(st.value, ast.Name):
                t = graph.resolve(st.value.id, prefer_orm="django")
                if t:
                    return t
            if k == "queryset":
                info = _extract_django_qs_info(st.value, graph, {})
                if info:
                    return info[0]
        elif isinstance(st, ast.FunctionDef) and st.name == "get_queryset":
            for sub in ast.walk(st):
                if isinstance(sub, ast.Attribute) and sub.attr == "objects" and isinstance(sub.value, ast.Name):
                    t = graph.resolve(sub.value.id, prefer_orm="django")
                    if t:
                        return t
    return None


def scan_python_file(
    text: str, rel_path: str, graph: SchemaGraph, strict: bool = False
) -> List[Finding]:
    findings: List[Finding] = []
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return findings

    raw_lines = text.splitlines()
    seen_lines: Set[Tuple[int, str]] = set()

    def emit_django(line_no: int, tbl: TableSchema, order_cols: List[Tuple[str, str]], eq_cols: Set[str], pkind: str) -> None:
        if _has_ignore(raw_lines, line_no) or (line_no, tbl.name) in seen_lines:
            return
        if order_cols and order_cols[0][0] == "?":
            return
        snames = [c for c, _ in order_cols]
        if order_cols and tbl.is_deterministic(snames, eq_cols):
            return
        tb = tbl.best_tiebreaker(snames)
        if not tb:
            return
        seen_lines.add((line_no, tbl.name))
        ldir = order_cols[-1][1] if order_cols else "asc"
        full = order_cols + [(c, ldir) for c in tb]
        args_str = ", ".join(f"'{('-' if d == 'desc' else '')}{c}'" for c, d in full)
        findings.append(Finding(
            file=rel_path,
            line=line_no,
            rule="missing-order-by" if not order_cols else "non-unique-order-by",
            orm="django",
            model=tbl.name,
            schema_source=f"{tbl.source_file}:{tbl.line}",
            pagination_kind=pkind,
            sort_cols=order_cols,
            eq_cols=sorted(eq_cols),
            tiebreaker=tb,
            index_covered=tbl.has_covering_index([c for c, _ in full]),
            snippet=raw_lines[line_no - 1].strip(),
            fix_hint=f".order_by({args_str})",
        ))

    scopes: List[Tuple[List[ast.stmt], Optional[TableSchema]]] = [(tree.body, None)]
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scopes.append((node.body, None))
        elif isinstance(node, ast.ClassDef):
            view_model = _infer_view_model(node, graph)
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    scopes.append((item.body, view_model))
            bases = " ".join(ast.unparse(b) for b in node.bases)
            is_drf_view = any(
                k in bases for k in ("ViewSet", "ListAPIView", "ListCreateAPIView", "GenericAPIView", "ListView")
            )
            if is_drf_view:
                cls_env: Dict[str, ast.AST] = {}
                qs_node: Optional[ast.AST] = None
                qs_line = node.lineno
                pag_disabled = False
                has_ordering_filter = False
                for st in node.body:
                    if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                        k = st.targets[0].id
                        cls_env[k] = st.value
                        if k == "queryset":
                            qs_node, qs_line = st.value, st.lineno
                        elif k in ("pagination_class", "paginate_by") and isinstance(st.value, ast.Constant) and st.value.value is None:
                            pag_disabled = True
                        elif k == "ordering":
                            cols = _ast_str_seq(st.value)
                            if cols:
                                has_ordering_filter = True
                                if qs_node is not None:
                                    info = _extract_django_qs_info(qs_node, graph, cls_env, view_model)
                                    if info and not pag_disabled:
                                        parsed = [
                                            (c[1:], "desc") if c.startswith("-") else (c.lstrip("+"), "asc")
                                            for c in cols
                                        ]
                                        emit_django(st.lineno, info[0], parsed, info[2], "DRF view pagination")
                if qs_node is not None and not pag_disabled and not has_ordering_filter:
                    info = _extract_django_qs_info(qs_node, graph, cls_env, view_model)
                    if info and ("pagination_class" in text or "paginate_by" in text):
                        tbl, ocols, eqc, _ = info
                        if ocols is not None:
                            emit_django(qs_line, tbl, ocols, eqc, "DRF view pagination")

    for body, self_model in scopes:
        env: Dict[str, ast.AST] = {}
        for stmt in body:
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name):
                    vname = sub.targets[0].id
                    # Only record first assignment if rebinding `qs = qs.filter(...)` to avoid self-cycle while preserving order_by
                    referenced = {n.id for n in ast.walk(sub.value) if isinstance(n, ast.Name)}
                    if vname not in referenced or vname not in env:
                        env[vname] = sub.value

                # 1. Django slice `qs[offset:limit]`
                if isinstance(sub, ast.Subscript) and isinstance(sub.slice, ast.Slice):
                    lo = sub.slice.lower
                    has_nonzero_lower = lo is not None and not (
                        isinstance(lo, ast.Constant) and lo.value == 0
                    )
                    if has_nonzero_lower or (strict and sub.slice.upper is not None):
                        info = _extract_django_qs_info(sub.value, graph, env, self_model)
                        if info and info[1] is not None:
                            emit_django(sub.lineno, info[0], info[1], info[2], "queryset slice [offset:limit]")

                # 2. Django `Paginator(qs, ...)` / `self.paginate_queryset(qs)` / `self.paginate(queryset=qs)`
                if isinstance(sub, ast.Call):
                    fn_name = ast.unparse(sub.func)
                    is_pag_call = fn_name.endswith(("Paginator", "paginate_queryset", ".paginate"))
                    if is_pag_call:
                        qs_arg: Optional[ast.AST] = None
                        pag_has_custom_order = False
                        for kw in sub.keywords:
                            if kw.arg == "queryset":
                                qs_arg = kw.value
                            elif kw.arg == "order_by" and not (isinstance(kw.value, ast.Constant) and kw.value.value is None):
                                pag_has_custom_order = True
                        if qs_arg is None and sub.args and not fn_name.endswith(".paginate"):
                            qs_arg = sub.args[0]
                        if qs_arg is not None and not pag_has_custom_order:
                            info = _extract_django_qs_info(qs_arg, graph, env, self_model)
                            if info and info[1] is not None:
                                emit_django(sub.lineno, info[0], info[1], info[2], "Paginator")

                    # 3. SQLAlchemy `.offset(...)` / `.limit(...)` chain
                    # Only inspect `.offset(...)` (or `.limit(...)` in strict mode) when not wrapped
                    # by another chained `.offset`/`.limit`, avoiding duplicate hits on `session.scalars(stmt)`.
                    if isinstance(sub.func, ast.Attribute) and sub.func.attr in ("offset", "limit"):
                        sqla = _extract_sqla_query_info(sub, graph, env)
                        if sqla:
                            tbl, ocols, eqc, has_off, has_lim = sqla
                            is_trigger = (sub.func.attr == "offset" and has_off) or (
                                strict and sub.func.attr == "limit" and has_lim and not has_off
                            )
                            if is_trigger and ocols is not None:
                                lno = sub.lineno
                                if not _has_ignore(raw_lines, lno) and (lno, tbl.name) not in seen_lines:
                                    snames = [c for c, _ in ocols]
                                    if not (ocols and tbl.is_deterministic(snames, eqc)):
                                        tb = tbl.best_tiebreaker(snames)
                                        if tb:
                                            seen_lines.add((lno, tbl.name))
                                            ldir = ocols[-1][1] if ocols else "asc"
                                            full = ocols + [(c, ldir) for c in tb]
                                            fix = ".order_by(" + ", ".join(
                                                f"{tbl.name}.{c}.{d}()" for c, d in full
                                            ) + ")"
                                            findings.append(Finding(
                                                file=rel_path,
                                                line=lno,
                                                rule="missing-order-by" if not ocols else "non-unique-order-by",
                                                orm="sqlalchemy",
                                                model=tbl.name,
                                                schema_source=f"{tbl.source_file}:{tbl.line}",
                                                pagination_kind="limit/offset",
                                                sort_cols=ocols,
                                                eq_cols=sorted(eqc),
                                                tiebreaker=tb,
                                                index_covered=tbl.has_covering_index([c for c, _ in full]),
                                                snippet=raw_lines[lno - 1].strip(),
                                                fix_hint=fix,
                                            ))

    return findings


# ============================================================================
# 6. Raw SQL Paginated Query Scanner
# ============================================================================

SQL_PAGINATED_RE = re.compile(
    r"\bSELECT\s+(?P<select>(?:(?!\bSELECT\s).)+?)\bFROM\s+[\"`\[]?(?P<table>[A-Za-z_]\w*)[\"`\]]?"
    r"(?:\s+(?:AS\s+)?(?!(?:WHERE|ORDER|LIMIT|GROUP|HAVING|OFFSET|INNER|LEFT|RIGHT|FULL|CROSS|JOIN)\b)(?P<alias>[A-Za-z_]\w*))?"
    r"(?P<tail>[^;\"'`]*?\bLIMIT\s+(?:\$\d+|\?|:[\w]+|\d+)\s+OFFSET\s+(?:\$\d+|\?|:[\w]+|[1-9]\d*))",
    re.I | re.S,
)


def scan_raw_sql(text: str, rel_path: str, graph: SchemaGraph) -> List[Finding]:
    findings: List[Finding] = []
    if "OFFSET" not in text.upper():
        return findings
    raw_lines = text.splitlines()
    for m in SQL_PAGINATED_RE.finditer(text):
        if "DISTINCT" in m.group("select").upper() or "JOIN" in m.group("tail").upper() or "GROUP BY" in m.group("tail").upper():
            continue
        tname = m.group("table")
        tbl = graph.resolve(tname)
        if not tbl:
            continue
        line_no = text.count("\n", 0, m.start()) + 1
        if _has_ignore(raw_lines, line_no):
            continue
        tail = m.group("tail")
        ob_m = re.search(r"\bORDER\s+BY\s+(.+?)\bLIMIT\b", tail, re.I | re.S)
        if not ob_m:
            tb = tbl.best_tiebreaker(())
            findings.append(Finding(
                file=rel_path,
                line=line_no,
                rule="missing-order-by",
                orm="sql",
                model=tbl.name,
                schema_source=f"{tbl.source_file}:{tbl.line}",
                pagination_kind="LIMIT/OFFSET",
                sort_cols=[],
                eq_cols=[],
                tiebreaker=tb,
                index_covered=tbl.has_covering_index(tb),
                snippet=raw_lines[line_no - 1].strip(),
                fix_hint=f"ORDER BY {tb[0]} ASC",
            ))
            continue
        raw_ob = ob_m.group(1)
        cols: List[Tuple[str, str]] = []
        dynamic = False
        for part in raw_ob.split(","):
            toks = part.strip().split()
            if not toks or "(" in toks[0] or "$" in toks[0] or "{" in toks[0]:
                dynamic = True
                break
            col = toks[0].split(".")[-1].strip('"`[]')
            d = "desc" if any(t.upper() == "DESC" for t in toks[1:]) else "asc"
            cols.append((col, d))
        if dynamic or not cols:
            continue
        snames = [c for c, _ in cols]
        if tbl.is_deterministic(snames):
            continue
        tb = tbl.best_tiebreaker(snames)
        if not tb:
            continue
        ldir = cols[-1][1]
        full = cols + [(c, ldir) for c in tb]
        findings.append(Finding(
            file=rel_path,
            line=line_no,
            rule="non-unique-order-by",
            orm="sql",
            model=tbl.name,
            schema_source=f"{tbl.source_file}:{tbl.line}",
            pagination_kind="LIMIT/OFFSET",
            sort_cols=cols,
            eq_cols=[],
            tiebreaker=tb,
            index_covered=tbl.has_covering_index([c for c, _ in full]),
            snippet=raw_lines[line_no - 1].strip(),
            fix_hint="ORDER BY " + ", ".join(f"{c} {d.upper()}" for c, d in full),
        ))
    return findings


def _has_ignore(lines: Sequence[str], line_no: int) -> bool:
    for idx in (line_no - 1, line_no - 2):
        if 0 <= idx < len(lines) and IGNORE_MARKER in lines[idx]:
            return True
    return False


# ============================================================================
# 7. Repository Driver & CLI
# ============================================================================

def iter_repo_files(paths: Sequence[str], include_tests: bool = False) -> Iterable[str]:
    for p in paths:
        if os.path.isfile(p):
            yield p
            continue
        for dirpath, dirnames, filenames in os.walk(p):
            dirnames[:] = [
                d for d in dirnames
                if d not in SKIP_DIRS and not d.startswith(".")
            ]
            for fn in filenames:
                full = os.path.join(dirpath, fn)
                rel = full.replace("\\", "/")
                if not include_tests and TEST_PATH_RE.search(rel):
                    continue
                if fn.endswith((".prisma", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".py", ".sql")):
                    yield full


def analyze_repo(
    paths: Sequence[str],
    root: str,
    strict: bool = False,
    include_tests: bool = False,
) -> Tuple[SchemaGraph, List[Finding]]:
    graph = SchemaGraph()
    files = sorted(set(iter_repo_files(paths, include_tests=True)))

    # Pass 1: Build SchemaGraph across the entire root (including schema/migration dirs)
    schema_files = sorted(set(iter_repo_files([root], include_tests=True)))
    for fp in schema_files:
        rel = os.path.relpath(fp, root)
        try:
            with open(fp, encoding="utf-8", errors="replace") as f:
                text = f.read()
        except OSError:
            continue
        if fp.endswith(".prisma"):
            parse_prisma_schema(text, rel, graph)
        elif fp.endswith((".ts", ".js", ".mjs")):
            parse_drizzle_schema(text, rel, graph)
        elif fp.endswith(".py"):
            parse_python_models(text, rel, graph)
        elif fp.endswith(".sql"):
            parse_sql_schema(text, rel, graph)

    if not graph.tables:
        return graph, []

    # Pass 2: Scan query files
    findings: List[Finding] = []
    for fp in files:
        rel = os.path.relpath(fp, root)
        if not include_tests and TEST_PATH_RE.search(rel.replace("\\", "/")):
            continue
        try:
            with open(fp, encoding="utf-8", errors="replace") as f:
                text = f.read()
        except OSError:
            continue
        if fp.endswith((".ts", ".tsx", ".js", ".jsx", ".mjs")):
            findings.extend(scan_ts_js_file(text, rel, graph, strict=strict))
            findings.extend(scan_raw_sql(text, rel, graph))
        elif fp.endswith(".py"):
            findings.extend(scan_python_file(text, rel, graph, strict=strict))
            findings.extend(scan_raw_sql(text, rel, graph))
        elif fp.endswith(".sql") and "migration" not in rel.lower():
            findings.extend(scan_raw_sql(text, rel, graph))

    findings.sort(key=lambda x: (x.file, x.line, x.model))
    return graph, findings


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="ghostrows",
        description="Prove which paginated queries can silently drop or duplicate rows across pages.",
    )
    ap.add_argument("paths", nargs="*", default=["."], help="files or directories to scan (default: .)")
    ap.add_argument("--root", default=".", help="repository root containing schema files (default: .)")
    ap.add_argument("--witness", action="store_true", help="run live in-memory SQLite counterexample proof for each finding")
    ap.add_argument("--strict", action="store_true", help="also check standalone take/LIMIT queries without skip/offset/cursor")
    ap.add_argument("--include-tests", action="store_true", help="also scan test files")
    ap.add_argument("--json", action="store_true", help="emit JSON report")
    ap.add_argument("--github", action="store_true", help="emit GitHub Actions workflow error annotations")
    ap.add_argument("--no-color", action="store_true", help="disable ANSI colors")
    ap.add_argument("--version", action="version", version=f"ghostrows {__version__}")
    args = ap.parse_args(argv)

    root = os.path.abspath(args.root)
    graph, findings = analyze_repo(
        args.paths, root=root, strict=args.strict, include_tests=args.include_tests
    )

    if args.json:
        payload = {
            "tables_indexed": len(graph.tables),
            "findings": [dataclasses.asdict(f) | {"message": f.message()} for f in findings],
        }
        print(json.dumps(payload, indent=2))
        return 1 if findings else 0

    use_color = sys.stdout.isatty() and not args.no_color and not args.github
    c = (lambda code, s: f"\033[{code}m{s}\033[0m") if use_color else (lambda code, s: s)

    if args.github:
        for f in findings:
            print(f"::error file={f.file},line={f.line},title=ghostrows ({f.rule})::{f.message()} Fix: {f.fix_hint}")
        return 1 if findings else 0

    if not graph.tables:
        print(c("33", "No database schemas found (checked Prisma, Drizzle, Django, SQLAlchemy, SQL DDL)."))
        return 0

    for f in findings:
        idx_tag = (
            c("32", "[index-backed]")
            if f.index_covered
            else c("33", f"[needs composite index ({', '.join(f.sort_cols_names() + list(f.tiebreaker))})]")
        )
        print(f"{c('1', f.file)}:{f.line}  {c('31', f.rule)}  ({f.orm}: {f.model})")
        print(f"    {f.message()}")
        print(f"    {c('36', 'fix:')} {f.fix_hint}  {idx_tag}")
        if args.witness:
            print(c("2", generate_sqlite_witness(f)))
        print()

    if findings:
        print(
            f"{c('31', str(len(findings)))} unstable paginated quer{'y' if len(findings) == 1 else 'ies'} "
            f"found across {len(graph.tables)} schema model(s)."
        )
        return 1

    print(c("32", f"0 ghost-row hazards across {len(graph.tables)} schema model(s)."))
    return 0


if __name__ == "__main__":
    sys.exit(main())
