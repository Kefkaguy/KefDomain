"""Optional compressed pages for regenerable unsigned spatial samples."""

import json
import zlib
from contextlib import nullcontext

MAX_PAGE_RAW_BYTES = 8 * 1024 * 1024


class SpatialPages:
    def __init__(self, db, budget):
        self.db, self.budget = db, budget
        with db:
            db.execute("""CREATE TABLE IF NOT EXISTS spatial_pages (
                object_id TEXT PRIMARY KEY, revision INTEGER NOT NULL,
                touched INTEGER NOT NULL, payload BLOB NOT NULL)""")

    def save(self, object_id, revision, rows):
        raw = json.dumps(rows, allow_nan=False, separators=(",", ":")).encode()
        if len(raw) > MAX_PAGE_RAW_BYTES:
            return False
        payload = zlib.compress(raw, level=3)
        if len(payload) > self.budget:
            return False
        with self.db:
            self.db.execute("""INSERT OR REPLACE INTO spatial_pages VALUES (?, ?,
                (SELECT COALESCE(MAX(touched), 0) + 1 FROM spatial_pages), ?)""",
                (object_id, revision, payload))
            total = self.bytes()
            while total > self.budget:
                victim, size = self.db.execute("""SELECT object_id, LENGTH(payload)
                    FROM spatial_pages ORDER BY touched, object_id LIMIT 1""").fetchone()
                self.db.execute("DELETE FROM spatial_pages WHERE object_id = ?", (victim,))
                total -= size
        return True

    def take(self, object_id, revision):
        with self.db:
            row = self.db.execute("""DELETE FROM spatial_pages
                WHERE object_id = ? AND revision = ? RETURNING payload""",
                (object_id, revision)).fetchone()
        if row is None:
            return []
        try:
            stream = zlib.decompressobj()
            raw = stream.decompress(row[0], MAX_PAGE_RAW_BYTES + 1)
            if len(raw) > MAX_PAGE_RAW_BYTES or not stream.eof:
                return []
            rows = json.loads(raw)
            if not isinstance(rows, list):
                return []
            return [(tuple(path), tuple(sample)) for path, sample in rows]
        except (ValueError, TypeError, zlib.error):
            return []

    def discard(self, object_id, *, commit=True):
        with self.db if commit else nullcontext():
            self.db.execute("DELETE FROM spatial_pages WHERE object_id = ?", (object_id,))

    def bytes(self):
        return self.db.execute("SELECT COALESCE(SUM(LENGTH(payload)), 0) FROM spatial_pages").fetchone()[0]
