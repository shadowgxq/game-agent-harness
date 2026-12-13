"""A single background research worker. The scheduler owns cache updates."""

from __future__ import annotations

import queue
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

from .manager import RESEARCH_FIELDS


class Research:
    def __init__(self, store, task, client, settings, emit, clock):
        self.store, self.task, self.client, self.settings = store, task, client, settings
        self.clock, self.emit = clock, emit
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="research")
        self.jobs = {}
        self.done = queue.SimpleQueue()

    def submit(self, topic, revision, blocking):
        public = self.store.public
        if topic not in public["topics"]:
            raise ValueError("Topic outside public catalog")
        cached = self.store.cached(topic)
        if cached:
            self.emit("cache", dict(topic=topic, file=cached["file"], status="hit"))
            return "cached"
        if topic in self.jobs:
            job = self.jobs[topic][0]
            job.update(revision=revision, blocking=blocking or job["blocking"])
            return "pending"
        if not self.client or not self.client.web:
            return "disabled"
        status = self.store.reserve_search(self.task, topic, self.settings)
        if status != "reserved":
            return status
        # Only operator-defined public terms are transmitted. No generated free text.
        query = {k: public[k] for k in ("edition", "region", "build")}
        if topic in public.get("class_topics", ()):
            query.update(character_class=public["character_class"], stage=public["stage"])
        query.update(question=public["topics"][topic], source_limit=self.settings["search_sources"])
        job = dict(topic=topic, revision=revision, request_id=uuid4().hex, blocking=blocking)
        self.emit(
            "research",
            dict(
                job,
                status="queued",
                query=query["question"],
                model=self.client.models["research"],
                limit=self.settings["search_queries"],
            ),
        )

        def search():
            start = self.clock.now_mono_ms()
            try:
                data = self.client.call("research", query, RESEARCH_FIELDS, domains=public["domains"])
                if self.clock.now_mono_ms() - start > self.settings["search_timeout_s"] * 1000:
                    return None
                return data
            except Exception:
                return None

        future = self.pool.submit(search)
        self.jobs[topic] = (job, future, self.clock.now_mono_ms())
        future.add_done_callback(lambda _: self.done.put(topic))
        return "pending"

    def updates(self):
        for topic, (job, future, start) in list(self.jobs.items()):
            elapsed = self.clock.now_mono_ms() - start
            if not future.done() and elapsed >= self.settings["search_timeout_s"] * 1000:
                self.jobs.pop(topic)
                future.cancel()
                update = dict(job, status="timeout", elapsed_ms=elapsed)
                self.emit("research", update)
                yield update
        while not self.done.empty():
            topic = self.done.get()
            if topic not in self.jobs:
                continue
            job, future, start = self.jobs.pop(topic)
            data = None if future.cancelled() else future.result()
            update = dict(job, status="unresolved", elapsed_ms=self.clock.now_mono_ms() - start)
            if (
                data
                and update["elapsed_ms"] <= self.settings["search_timeout_s"] * 1000
                and data["status"] != "unknown"
                and data["claim"].strip()
            ):
                note = self.store.publish(topic, data)
                update.update(file=note["file"], status=note["status"], sources=note["sources"])
            self.emit("research", update)
            yield update

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        list(self.updates())
