import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4


class Storage:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.database = self.directory / "recordings.sqlite3"
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS recordings (
                id TEXT PRIMARY KEY, owner TEXT NOT NULL, chat TEXT NOT NULL,
                name TEXT NOT NULL, suffix TEXT NOT NULL, state TEXT NOT NULL,
                result TEXT, checkpoint TEXT NOT NULL DEFAULT '{}',
                version INTEGER NOT NULL DEFAULT 0,
                created INTEGER NOT NULL DEFAULT (unixepoch())
            )""")
            db.execute("""CREATE INDEX IF NOT EXISTS recordings_scope
                ON recordings (owner, chat, created)""")
            db.execute(
                "UPDATE recordings SET state='paused' WHERE state IN ('running','cancelling')"
            )

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.database, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def create(self, scope, name, suffix):
        identifier = uuid4().hex
        with self.connect() as db:
            db.execute(
                "INSERT INTO recordings (id,owner,chat,name,suffix,state) "
                "VALUES (?,?,?,?,?,'running')",
                (identifier, *scope, name, suffix),
            )
        return identifier

    def media_path(self, identifier, suffix):
        return self.directory / (identifier + suffix)

    def get(self, scope, identifier):
        with self.connect() as db:
            row = db.execute(
                "SELECT * FROM recordings WHERE owner=? AND chat=? AND id=?", (*scope, identifier)
            ).fetchone()
        if row is None:
            return None
        record = dict(row)
        record["checkpoint"] = json.loads(record["checkpoint"])
        record["result"] = json.loads(record["result"]) if record["result"] else None
        return record

    def listing(self, scope):
        with self.connect() as db:
            return [
                dict(row)
                for row in db.execute(
                    "SELECT id,name,state,version FROM recordings WHERE owner=? AND chat=? "
                    "ORDER BY created DESC, rowid DESC",
                    scope,
                )
            ]

    def transition(self, scope, identifier, previous, state):
        with self.connect() as db:
            return bool(
                db.execute(
                    "UPDATE recordings SET state=? WHERE owner=? AND chat=? AND id=? AND state=?",
                    (state, *scope, identifier, previous),
                ).rowcount
            )

    def save_checkpoint(self, identifier, checkpoint):
        with self.connect() as db:
            db.execute(
                "UPDATE recordings SET checkpoint=? WHERE id=?",
                (json.dumps(checkpoint, ensure_ascii=False), identifier),
            )

    def finish(self, identifier, result):
        with self.connect() as db:
            return bool(
                db.execute(
                    "UPDATE recordings SET state='ready', result=?, checkpoint='{}', version=1 "
                    "WHERE id=? AND state='running'",
                    (json.dumps(result, ensure_ascii=False), identifier),
                ).rowcount
            )

    def revise(self, scope, identifier, version, result):
        with self.connect() as db:
            return bool(
                db.execute(
                    "UPDATE recordings SET result=?, version=version+1 "
                    "WHERE owner=? AND chat=? AND id=? AND version=? AND state='ready'",
                    (json.dumps(result, ensure_ascii=False), *scope, identifier, version),
                ).rowcount
            )

    def delete(self, scope, identifier):
        with self.connect() as db:
            row = db.execute(
                "DELETE FROM recordings WHERE owner=? AND chat=? AND id=? "
                "AND state NOT IN ('running','cancelling') RETURNING suffix",
                (*scope, identifier),
            ).fetchone()
        if row:
            self.media_path(identifier, row["suffix"]).unlink(missing_ok=True)
        return bool(row)
