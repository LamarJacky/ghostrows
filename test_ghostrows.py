from pathlib import Path
from ghostrows import analyze_repo, generate_sqlite_witness, main


PRISMA_SCHEMA = """
enum BookingStatus {
  PENDING
  ACCEPTED
}

model Booking {
  id        String        @id @default(cuid())
  tenantId  String
  slug      String
  email     String?       @unique
  status    BookingStatus
  createdAt DateTime      @default(now())

  @@unique([tenantId, slug])
  @@index([createdAt, id])
}
"""


def test_prisma_uniqueness_lattice_and_zero_false_positives(tmp_path: Path):
    (tmp_path / "schema.prisma").write_text(PRISMA_SCHEMA)
    (tmp_path / "api.ts").write_text(
        """
        // 1. SAFE: composite unique key @@unique([tenantId, slug]) covered by WHERE + ORDER BY!
        export async function safeComposite(prisma: any, tenantId: string, page: number) {
          return prisma.booking.findMany({
            where: { tenantId },
            orderBy: { slug: 'asc' },
            skip: page * 20,
            take: 20,
          });
        }

        // 2. SAFE: tie-breaker id appended
        export async function safeTieBreaker(prisma: any, page: number) {
          return prisma.booking.findMany({
            orderBy: [{ createdAt: 'desc' }, { id: 'desc' }],
            skip: page * 20,
            take: 20,
          });
        }

        // 3. SAFE: unpaginated top-5 widget (no skip, no cursor)
        export async function topFivePreview(prisma: any) {
          return prisma.booking.findMany({
            orderBy: { createdAt: 'desc' },
            take: 5,
          });
        }

        // 4. BUG: createdAt is not unique -> drops/duplicates rows across pages
        export async function unstableOffset(prisma: any, skip: number, take: number) {
          return prisma.booking.findMany({
            orderBy: { createdAt: 'desc' },
            skip,
            take,
          });
        }

        // 5. BUG: email is @unique BUT nullable (String?) -> multiple NULL rows can tie!
        export async function nullableUniqueSort(prisma: any, skip: number) {
          return prisma.booking.findMany({
            orderBy: { email: 'asc' },
            skip,
            take: 25,
          });
        }

        // 6. BUG: cursor pagination sorting by createdAt without id tie-breaker
        export async function cursorMismatch(prisma: any, cursorId: string) {
          return prisma.booking.findMany({
            cursor: { id: cursorId },
            skip: 1,
            take: 20,
            orderBy: { createdAt: 'desc' },
          });
        }

        // 7. BUG: skip/take with NO orderBy at all
        export async function noOrder(prisma: any, offset: number) {
          return prisma.booking.findMany({ skip: offset, take: 10 });
        }
        """
    )

    graph, findings = analyze_repo([str(tmp_path)], root=str(tmp_path))
    assert len(graph.tables) == 1
    rules = [(f.rule, [c for c, _ in f.sort_cols], f.index_covered) for f in findings]
    assert rules == [
        ("non-unique-order-by", ["createdAt"], True),   # @@index([createdAt, id]) covers fix!
        ("non-unique-order-by", ["email"], False),      # nullable @unique caught!
        ("cursor-order-mismatch", ["createdAt"], True),
        ("missing-order-by", [], True),
    ]


def test_sqlite_counterexample_witness_proves_drop_and_duplicate(tmp_path: Path):
    (tmp_path / "schema.prisma").write_text(PRISMA_SCHEMA)
    (tmp_path / "svc.ts").write_text(
        "prisma.booking.findMany({ orderBy: { createdAt: 'desc' }, skip: page * 10, take: 10 });\n"
    )
    _, findings = analyze_repo([str(tmp_path)], root=str(tmp_path))
    assert len(findings) == 1
    witness = generate_sqlite_witness(findings[0])
    assert "DUPLICATED: ['row_B']" in witness or "DUPLICATED: ['row_A']" in witness
    assert "SILENTLY DROPPED:" in witness
    assert "[0 duplicates, 0 dropped]" in witness


def test_drizzle_builder_and_relational(tmp_path: Path):
    (tmp_path / "schema.ts").write_text(
        """
        import { pgTable, text, timestamp } from 'drizzle-orm/pg-core';
        export const events = pgTable('events', {
          id: text('id').primaryKey(),
          kind: text('kind').notNull(),
          createdAt: timestamp('created_at').notNull(),
        });
        """
    )
    (tmp_path / "repo.ts").write_text(
        """
        export async function listBad(db: any, offset: number) {
          const a = await db.select().from(events).orderBy(desc(events.createdAt)).limit(20).offset(offset);
          const b = await db.select().from(events).orderBy(desc(events.createdAt), desc(events.id)).limit(20).offset(offset);
          const c = await db.query.events.findMany({
            orderBy: (t, { desc }) => [desc(t.createdAt)],
            limit: 20,
            offset,
          });
          return [a, b, c];
        }
        """
    )
    _, findings = analyze_repo([str(tmp_path)], root=str(tmp_path))
    assert len(findings) == 2
    assert all(f.orm == "drizzle" and f.tiebreaker == ("id",) for f in findings)


def test_django_meta_ordering_paginator_and_drf(tmp_path: Path):
    (tmp_path / "models.py").write_text(
        """
from django.db import models

class Invoice(models.Model):
    org = models.ForeignKey('Org', on_delete=models.CASCADE)
    number = models.CharField(max_length=32)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']
        constraints = [
            models.UniqueConstraint(fields=['org', 'number'], name='uq_org_num')
        ]
"""
    )
    (tmp_path / "views.py").write_text(
        """
from django.core.paginator import Paginator
from rest_framework.viewsets import ModelViewSet

def list_bad(request, offset, limit):
    # Inherits Meta.ordering = ['-created_at'] -> non-unique!
    qs = Invoice.objects.filter(org_id=1)
    page = Paginator(qs, 25)
    # Safe: org_id in filter + number in order_by covers UniqueConstraint(org, number)!
    safe_qs = Invoice.objects.filter(org=1).order_by('number')[offset:limit]
    return page, safe_qs

class InvoiceViewSet(ModelViewSet):
    queryset = Invoice.objects.all()
    pagination_class = CustomPagination
"""
    )
    _, findings = analyze_repo([str(tmp_path)], root=str(tmp_path))
    assert len(findings) == 2
    assert [f.pagination_kind for f in findings] == ["Paginator", "DRF view pagination"]


def test_sqlalchemy_and_raw_sql(tmp_path: Path):
    (tmp_path / "db.py").write_text(
        """
from sqlalchemy import Column, Integer, String, DateTime, select
from sqlalchemy.orm import DeclarativeBase

class Base(DeclarativeBase):
    pass

class AuditLog(Base):
    __tablename__ = 'audit_logs'
    id = Column(Integer, primary_key=True)
    actor = Column(String, nullable=False)
    created_at = Column(DateTime, nullable=False)

def fetch_page(session, off):
    stmt = select(AuditLog).order_by(AuditLog.created_at.desc()).limit(50).offset(off)
    ok = select(AuditLog).order_by(AuditLog.created_at.desc(), AuditLog.id.desc()).limit(50).offset(off)
    raw = session.execute("SELECT id, actor FROM audit_logs ORDER BY created_at DESC LIMIT 50 OFFSET :off")
    return session.scalars(stmt), session.scalars(ok), raw
"""
    )
    _, findings = analyze_repo([str(tmp_path)], root=str(tmp_path))
    assert [(f.orm, f.rule) for f in findings] == [
        ("sqlalchemy", "non-unique-order-by"),
        ("sql", "non-unique-order-by"),
    ]


def test_cli_modes(tmp_path: Path, capsys):
    (tmp_path / "schema.prisma").write_text(PRISMA_SCHEMA)
    (tmp_path / "q.ts").write_text(
        "prisma.booking.findMany({ orderBy: { createdAt: 'desc' }, skip: s, take: 10 });\n"
    )
    rc = main([str(tmp_path), "--root", str(tmp_path), "--witness", "--no-color"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "SQLite Counterexample Witness" in out


def test_prisma_computed_orderby_stays_quiet_and_django_viewset_paginate(tmp_path: Path):
    (tmp_path / "schema.prisma").write_text(PRISMA_SCHEMA)
    (tmp_path / "dyn.ts").write_text(
        """
        export async function dynamicSort(prisma: any, col: string, dir: string, page: number) {
          return prisma.booking.findMany({
            orderBy: { [col]: dir },
            skip: page * 20,
            take: 20,
          });
        }
        """
    )
    (tmp_path / "models.py").write_text(
        """
from django.db import models
from app.db import BaseModel

class Sticky(BaseModel):
    name = models.CharField(max_length=100)
    created_at = models.DateTimeField(auto_now_add=True)
"""
    )
    (tmp_path / "views.py").write_text(
        """
class StickyViewSet:
    model = Sticky
    def list(self, request):
        stickies = self.get_queryset().order_by('-created_at')
        return self.paginate(request=request, queryset=stickies)
"""
    )
    _, findings = analyze_repo([str(tmp_path)], root=str(tmp_path))
    assert len(findings) == 1
    assert findings[0].orm == "django"
    assert findings[0].model == "Sticky"
