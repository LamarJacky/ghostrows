# ghostrows

[![ci](https://github.com/LamarJacky/ghostrows/actions/workflows/ci.yml/badge.svg)](https://github.com/LamarJacky/ghostrows/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Prove which paginated queries in your codebase can silently drop or duplicate rows across pages.**

Every database engine (PostgreSQL, MySQL, SQLite) makes the same guarantee: if an `ORDER BY` clause has ties — or is missing — the engine may return tied rows in **any physical order**, and that order can shift between Page 1 and Page 2 (after an `UPDATE`, MVCC heap movement, parallel seq scan, or read-replica switch).

When developers paginate with `orderBy: { createdAt: 'desc' }`, `.order_by('-created_at')`, or `Meta.ordering = ['name']`, two rows created in the same millisecond, batch import, or transaction tie. **Result: Row A appears on both Page 1 and Page 2, and Row B vanishes completely.**

`ghostrows` parses your **actual database schema** (Prisma, Drizzle, Django, SQLAlchemy/SQLModel, and SQL DDL), builds each table's uniqueness lattice, and checks every paginated query against the determinism invariant:

> A paginated query over table $T$ with sort columns $S$ and equality-filtered `WHERE` columns $E$ is total-ordered if and only if there exists a non-nullable unique key $K \in \text{Unique}(T)$ such that $K \subseteq S \cup E$.

If $K \subseteq S \cup E$ holds (for example, `@@unique([tenantId, slug])` with `where: { tenantId }` and `orderBy: { slug: 'asc' }`), `ghostrows` proves it safe and stays silent. If not, it proves the bug — and with `--witness`, reproduces the exact duplicate + dropped row live in in-memory SQLite.

---

## Real-world demo

Running `ghostrows --witness` on production open-source codebases:

```text
$ ghostrows --witness
apps/web/lib/response/response-reads.ts:377  non-unique-order-by  (prisma: Response)
    Non-unique pagination order [createdAt DESC] on 'Response' (packages/database/schema/responses.prisma:12); ties can duplicate & drop rows across pages. Append tie-breaker: id DESC.
    fix: orderBy: [{ createdAt: 'desc' }, { id: 'desc' }]  [index-backed]
    SQLite Counterexample Witness (Response with 2 tied 'createdAt=2026-12-16T12:00:00Z' rows):
      Unstable (ORDER BY "createdAt" DESC):  page1=['row_A'] -> page2=['row_A'] -> page3=['row_C']  [DUPLICATED: ['row_A'], SILENTLY DROPPED: ['row_B']]
      Fixed    (ORDER BY "createdAt" DESC, "id" DESC):  page1=['row_B'] -> page2=['row_A'] -> page3=['row_C']  [0 duplicates, 0 dropped]
```

### Verified findings on major open-source projects

Tested out of the box across 6 production repositories (480+ schema models):

| Project | Stack | Result |
|---|---|---|
| **Formbricks** | Prisma / Next.js | Caught 4 `skip`/`take` queries with **no `orderBy` at all** (`Organization`, `Workspace`, `Integration`, `Tag`) + non-unique `createdAt`/`updatedAt` pagination on `Response` and `Survey` |
| **Plane** (35k+ ★) | Django / DRF | Traced `self.get_queryset()` across files into `Meta.ordering = ('name',)` on `Intake` and `-created_at` on `Cycle` / `Label` inside `self.paginate(...)` |
| **Documenso** | Prisma / tRPC | Caught non-unique `createdAt DESC` / `submittedAt DESC` / `name ASC` pagination on `Envelope`, `BackgroundJob`, `SubscriptionClaim`, `Team` |
| **Dub** | Prisma / Next.js | 1 exact hit (`Folder` paginated by `createdAt ASC`), 0 false positives across 40 models |
| **Umami** | Prisma | 0 false positives across 82 models |
| **Netflix Dispatch** | SQLAlchemy | 0 false positives across 136 models |

---

## What makes `ghostrows` different

- **Cross-file schema lattice, not regex:** Understands `@id`, `@@id([...])`, `@unique`, `@@unique([...])`, nullable `@unique` traps (`String? @unique` allows multiple `NULL` rows!), Drizzle `pgTable`/`mysqlTable`/`sqliteTable`, Django `UniqueConstraint` / `unique_together` / implicit `Meta.ordering`, SQLAlchemy `primary_key` / `UniqueConstraint`, and SQL `CREATE TABLE` / `CREATE UNIQUE INDEX`.
- **Equality-filter promotion ($K \subseteq S \cup E$):** Knows that filtering `where: { tenantId }` turns `@@unique([tenantId, slug])` into a unique sort key on `slug`.
- **Index-awareness:** Checks your schema's `@@index` / `Index` definitions and tells you whether appending the primary-key tie-breaker is already `[index-backed]` or `[needs composite index]` so you don't accidentally introduce a filesort.
- **Live counterexample witness (`--witness`):** Uses Python's built-in `sqlite3` `:memory:` engine to execute your query shape on tied rows and print the concrete page-by-page row loss and duplication.
- **Zero dependencies:** Single Python file, stdlib only, runs in under a second on 100k+ LOC repositories across TypeScript, JavaScript, Python, and SQL.

---

## Install

```bash
pip install git+https://github.com/LamarJacky/ghostrows.git
# or run on any repo without installing:
pipx run --spec git+https://github.com/LamarJacky/ghostrows.git ghostrows
```

## Usage

```bash
ghostrows                    # scan current repo
ghostrows --witness          # attach a live SQLite row-drop proof to every finding
ghostrows apps/web/          # scan a specific path (still loads schemas from --root .)
ghostrows --strict           # also check standalone take/LIMIT queries without skip/offset/cursor
ghostrows --json             # machine-readable JSON output
ghostrows --github           # GitHub Actions inline PR annotations
```

Suppress an intentional case with `// ghostrows: ignore` or `# ghostrows: ignore` on the same or preceding line.

### GitHub Actions

```yaml
- uses: actions/checkout@v4
- uses: actions/setup-python@v5
  with:
    python-version: "3.12"
- run: pip install ghostrows && ghostrows --github
```

### pre-commit

```yaml
- repo: https://github.com/LamarJacky/ghostrows
  rev: v0.1.0
  hooks:
    - id: ghostrows
```

## License

MIT © Ameer Morri
