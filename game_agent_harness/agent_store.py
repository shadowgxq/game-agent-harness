"""Task snapshots, event evidence and a rebuildable index of local Markdown."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from pathlib import Path
from uuid import uuid4


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def fingerprint(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def terms(text):
    words = []
    for part in re.findall(r"[a-z0-9]+|[\u3400-\u9fff]+", text.lower()):
        if part.isascii() or len(part) <= 2:
            words.append(part)
        else:
            words.extend(part[i : i + 2] for i in range(len(part) - 1))
    return list(dict.fromkeys(words))


class AgentStore:
    """Only the scheduler thread owns SQLite. No model chooses paths or SQL."""

    def __init__(self, directory: Path, docs: Path, knowledge, public: dict, now=time.time):
        directory.mkdir(parents=True, exist_ok=True)
        self.docs, self.knowledge, self.public, self.now = docs, knowledge, public, now
        self.scope = fingerprint([knowledge.game_id, public["edition"], public["region"], public["build"]])
        self.index_scope = fingerprint(
            [self.scope, public.get("character_class"), public.get("stage"), knowledge.content_sha256]
        )
        self.db = sqlite3.connect(directory / "tasks.sqlite3", timeout=1)
        self.db.executescript("""
          PRAGMA journal_mode=WAL;
          CREATE TABLE IF NOT EXISTS tasks(
            id TEXT PRIMARY KEY, identity TEXT, status TEXT, snapshot TEXT, owner TEXT,
            searches INTEGER DEFAULT 0, summary TEXT, updated REAL);
          CREATE TABLE IF NOT EXISTS events(
            id INTEGER PRIMARY KEY, task TEXT, stamp REAL, kind TEXT, data TEXT);
          CREATE INDEX IF NOT EXISTS history ON events(task,id);
          CREATE TABLE IF NOT EXISTS requests(
            key TEXT PRIMARY KEY, task TEXT, until REAL);
          CREATE TABLE IF NOT EXISTS bindings(
            identity TEXT, action TEXT, slot TEXT, frame TEXT, task TEXT, stamp REAL,
            PRIMARY KEY(identity,action));
          CREATE TABLE IF NOT EXISTS combat_windows(
            scope TEXT PRIMARY KEY, rate INTEGER, density TEXT, finish INTEGER);
          CREATE TABLE IF NOT EXISTS combat_samples(
            scope TEXT, drops INTEGER, elapsed INTEGER);
          CREATE INDEX IF NOT EXISTS combat_history ON combat_samples(scope);
          CREATE TABLE IF NOT EXISTS strategies(
            task TEXT PRIMARY KEY, scope TEXT, strategy TEXT, assessment TEXT, evidence TEXT);
          CREATE VIRTUAL TABLE IF NOT EXISTS docs USING fts5(
            scope UNINDEXED, name UNINDEXED, hash UNINDEXED, body UNINDEXED, words);
        """)
        self.owner = uuid4().hex
        self.notes = {}
        self.reindex()

    def scope_for(self, topic):
        if topic in self.public.get("class_topics", ()):
            return fingerprint([self.scope, self.public.get("character_class"), self.public.get("stage")])
        return self.scope

    def _files(self):
        return [
            (path, st.st_mtime_ns, st.st_size)
            for path in sorted(self.docs.glob("*.md"))
            if not path.is_symlink() and (st := path.stat()).st_size <= 65536
        ]

    def refresh(self):
        if self._files() != self.files:
            self.reindex()

    def reindex(self):
        rows = []
        self.notes.clear()
        self.scenes = {}
        for doc in self.knowledge.documents:
            if "manager" not in doc.roles:
                continue
            self.scenes[doc.id] = doc.scene_id
            for i, section in enumerate(re.split(r"\n(?=## )", doc.text)):
                if section.strip():
                    rows.append((doc.id + "/" + str(i), section.strip()))
        # Notes are append-only revisions. An invalid newest revision invalidates its predecessor.
        self.files = self._files()
        for path, _, _ in self.files:
            try:
                raw = path.read_text(encoding="utf-8")
                _, meta, body = raw.split("---\n", 2)
                note = json.loads(meta)
                if (
                    note["scope"] != self.scope_for(note["topic"])
                    or note["topic"] not in self.public["topics"]
                ):
                    continue
                if note["question"] != self.public["topics"][note["topic"]]:
                    continue
                if not all(
                    isinstance(note.get(key), str) for key in ("claim", "conditions", "exceptions")
                ) or not note.get("sources"):
                    note["status"] = "invalid"
                elif not body.startswith(self._brief_text(note)):
                    note["status"] = "invalid"
                if not self.public["build"] and note["status"] == "verified":
                    note["status"] = "needs_version_check"
                if note["hash"] != fingerprint(body) or note["expires"] <= self.now():
                    note["status"] = "outdated"
                self.notes[note["topic"]] = dict(note, body=body, file=path.name)
            except (KeyError, ValueError, TypeError, OSError):
                continue
        rows += [(name, item["body"]) for name, item in self.notes.items() if item["status"] == "verified"]
        with self.db:
            self.db.execute("DELETE FROM docs WHERE scope=?", (self.index_scope,))
            self.db.executemany(
                "INSERT INTO docs VALUES(?,?,?,?,?)",
                [
                    (self.index_scope, name, fingerprint(body), body, " ".join(terms(name + " " + body)))
                    for name, body in rows
                ],
            )
        self.revisions = {name: fingerprint(body) for name, body in rows}
        self.version = fingerprint(rows)

    def valid(self, revisions):
        return all(
            self.revisions.get(name) == digest and (name not in self.public["topics"] or self.cached(name))
            for name, digest in revisions.items()
        )

    def brief(self, topic):
        note = self.cached(topic)
        if not note:
            return None
        return dict(claim=note["claim"], conditions=note["conditions"], exceptions=note["exceptions"])

    def cached(self, topic):
        item = self.notes.get(topic)
        if item and item["status"] == "verified" and item["expires"] > self.now():
            return item
        return None

    def lookup(self, query, limit=4, *, scene=None):
        tokens = terms(query)
        if not tokens:
            return []
        rows = self.db.execute(
            "SELECT name,hash,body FROM docs WHERE scope=? AND words MATCH ? ORDER BY rank, name",
            (self.index_scope, " OR ".join('"' + token + '"' for token in tokens)),
        )
        return [
            dict(id=name, revision=digest, reference=body)
            for name, digest, body in rows
            if (name not in self.notes or self.cached(name))
            and self.scenes.get(name.split("/")[0]) in (None, scene)
        ][:limit]

    @staticmethod
    def _brief_text(note):
        return "".join(
            f"**{label}**　{note[key].strip()}\n\n"
            for label, key in (("结论", "claim"), ("适用条件", "conditions"), ("例外", "exceptions"))
        )

    def publish(self, topic, result):
        if topic not in self.public["topics"] or not re.fullmatch(r"[a-z0-9_]+", topic):
            raise ValueError("Unknown public topic")
        self.docs.mkdir(exist_ok=True, parents=True)
        stamp = self.now()
        old = self.notes.get(topic, {})
        status = result["status"]
        if status == "verified" and (
            not self.public["build"]
            or not result["evidence"].strip()
            or not result["conditions"].strip()
            or not result["sources"]
        ):
            status = "needs_version_check"
        if old and old["claim"] != result["claim"] and old["status"] in ("verified", "conflict"):
            status = "conflict"
        body = self._brief_text(result) + f"**证据**　{result['evidence'].strip()}\n"
        meta = dict(
            scope=self.scope_for(topic),
            topic=topic,
            question=self.public["topics"][topic],
            edition=self.public["edition"],
            region=self.public["region"],
            build=self.public["build"],
            claim=result["claim"],
            conditions=result["conditions"],
            exceptions=result["exceptions"],
            status=status,
            sources=result["sources"],
            checked=stamp,
            expires=stamp + self.public["refresh_days"] * 86400,
            supersedes=old.get("file"),
            hash=fingerprint(body),
        )
        if topic in self.public.get("class_topics", ()):
            meta.update(character_class=self.public.get("character_class"), stage=self.public.get("stage"))
        path = self.docs / f"{topic}-{time.time_ns()}.md"
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write("---\n" + encode(meta) + "\n---\n" + body)
        self.reindex()
        return self.notes[topic]

    def reserve_search(self, task, topic, settings):
        key = fingerprint([self.scope_for(topic), topic, self.public["topics"][topic]])
        now = self.now()
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if self.db.execute("SELECT 1 FROM requests WHERE key=? AND until>?", (key, now)).fetchone():
                return "cooldown"
            if not self.db.execute(
                "UPDATE tasks SET searches=searches+1 WHERE id=? AND owner=? AND searches<?",
                (task, self.owner, settings["search_queries"]),
            ).rowcount:
                return "exhausted"
            self.db.execute(
                "INSERT OR REPLACE INTO requests VALUES(?,?,?)",
                (key, task, now + settings["search_cooldown_s"]),
            )
        return "reserved"

    def latest_paused(self, identity):
        """Find a compatible, unexpired plan when the user didn't enter a task ID."""
        rows = self.db.execute(
            "SELECT id,snapshot FROM tasks WHERE identity=? AND status='paused' "
            "ORDER BY updated DESC, rowid DESC", (identity,)
        )
        for task, payload in rows:
            snapshot = json.loads(payload)
            if (snapshot.get("expires", 0) > self.now()
                    and isinstance(snapshot.get("dependencies"), dict)
                    and "state_fields" in (snapshot.get("plan") or {})):
                return task
        return None

    def acquire(self, task, identity, resume=False):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            row = self.db.execute(
                "SELECT identity,status,snapshot,updated FROM tasks WHERE id=?", (task,)
            ).fetchone()
            if row is None:
                if resume:
                    raise ValueError("Task not found")
                self.db.execute(
                    "INSERT INTO tasks(id,identity,status,snapshot,owner,updated) VALUES(?,?,?,?,?,?)",
                    (task, identity, "active", "{}", self.owner, self.now()),
                )
                return {}
            if not resume or row[0] != identity or row[1] != "paused":
                raise ValueError("Task already started, finished, or context changed")
            snapshot = json.loads(row[2])
            if not isinstance(snapshot.get("dependencies"), dict) or "state_fields" not in (
                snapshot.get("plan") or {}
            ):
                raise ValueError("Paused task uses an obsolete context format")
            self.db.execute(
                "UPDATE tasks SET owner=?,status='active',updated=? WHERE id=?",
                (self.owner, self.now(), task),
            )
            return snapshot

    def save(self, task, snapshot, status="active", summary=None):
        with self.db:
            if not self.db.execute(
                "UPDATE tasks SET status=?,snapshot=?,updated=?,summary=? "
                "WHERE id=? AND owner=? AND status='active'",
                (status, encode(snapshot), self.now(), encode(summary), task, self.owner),
            ).rowcount:
                raise ValueError("Task ownership lost")

    def event(self, task, kind, data):
        with self.db:
            return self.db.execute(
                "INSERT INTO events(task,stamp,kind,data) VALUES(?,?,?,?)",
                (task, self.now(), kind, encode(data)),
            ).lastrowid

    def since(self, task, cursor=0, *, kind=None):
        sql = "SELECT id,kind,data FROM events WHERE task=? AND id>?"
        params = [task, cursor]
        if kind is not None:
            kinds = (kind,) if isinstance(kind, str) else tuple(kind)
            if not kinds:
                return []
            sql += " AND kind IN (" + ",".join("?" for _ in kinds) + ")"
            params.extend(kinds)
        rows = self.db.execute(sql + " ORDER BY id", params)
        return [dict(id=i, kind=k, **json.loads(d)) for i, k, d in rows]

    def confirm_binding(self, identity, action, slot, frame, task):
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO bindings VALUES(?,?,?,?,?,?)",
                (identity, action, encode(slot), frame, task, self.now()),
            )

    def previous(self, scope, intent=None):
        rows = self.db.execute(
            "SELECT summary,snapshot FROM tasks WHERE status='closed' AND "
            "json_extract(snapshot,'$.scope')=? AND summary IS NOT NULL "
            "AND summary != 'null' ORDER BY updated DESC",
            (scope,),
        )
        for raw, snapshot in rows:
            saved = json.loads(snapshot)
            if (
                (intent and saved.get("intent") != intent)
                or "used_sources" not in saved
                or not self.valid(saved["used_sources"])
            ):
                continue
            summary = json.loads(raw)
            return {k: summary[k] for k in ("facts", "unknown", "exceptions")}

    def save_summary(self, task, summary):
        with self.db:
            self.db.execute(
                "UPDATE tasks SET summary=? WHERE id=? AND owner=? AND status='closed'",
                (encode(summary), task, self.owner),
            )

    def combat_window(self, scope):
        return self.db.execute(
            "SELECT rate,density,finish FROM combat_windows WHERE scope=?", (scope,)
        ).fetchone()

    def combat_samples(self, scope):
        rows = self.db.execute(
            "SELECT drops,elapsed FROM combat_samples WHERE scope=? ORDER BY rowid DESC LIMIT 24", (scope,)
        ).fetchall()
        return list(reversed(rows))

    def save_combat_samples(self, scope, samples, window=None):
        with self.db:
            if window:
                self.db.execute("INSERT OR REPLACE INTO combat_windows VALUES(?,?,?,?)", (scope, *window))
            self.db.executemany("INSERT INTO combat_samples VALUES(?,?,?)",
                                ((scope, drops, elapsed) for drops, elapsed in samples))
            self.db.execute(
                "DELETE FROM combat_samples WHERE scope=? AND rowid NOT IN "
                "(SELECT rowid FROM combat_samples WHERE scope=? ORDER BY rowid DESC LIMIT 24)", (scope, scope)
            )

    def remember(self, task, scope, summary):
        if summary["assessment"] == "uncertain" or not summary["strategy"].strip():
            return
        with self.db:
            self.db.execute(
                "INSERT INTO strategies VALUES(?,?,?,?,?)",
                (task, scope, summary["strategy"], summary["assessment"], encode(summary)),
            )

    def experience(self, scope, query=None):
        rows = self.db.execute(
            "SELECT s.strategy,s.assessment,s.evidence,t.snapshot FROM strategies s "
            "LEFT JOIN tasks t ON t.id=s.task WHERE s.scope=? ORDER BY s.rowid DESC",
            (scope,),
        )
        wanted = set(terms(query)) if query else None
        groups = {}
        for strategy, assessment, evidence, snapshot in rows:
            if snapshot:
                saved = json.loads(snapshot)
                if "used_sources" not in saved or not self.valid(saved["used_sources"]):
                    continue
            if strategy not in groups:
                exceptions = json.loads(evidence)["exceptions"]
                if wanted is not None and not wanted.intersection(terms(strategy + " " + exceptions)):
                    continue
                if len(groups) >= 3:
                    continue
                groups[strategy] = dict(strategy=strategy, exceptions=exceptions, support=0, closed=False)
            group = groups[strategy]
            if assessment == "counterexample":
                group["closed"] = True
            elif not group["closed"]:
                group["support"] += 1
        for group in groups.values():
            count = group.pop("support")
            group.pop("closed")
            group["status"] = "supported" if count >= 2 else "hypothesis" if count else "withdrawn"
        return list(groups.values())

    def close(self):
        self.db.close()
