"""Single-writer plan lifecycle. Inference threads can only return proposals."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from uuid import uuid4

from .agent_context import (
    HUD_FIELDS,
    aggregate,
    evidence,
    focused_facts,
    milestones,
    observation,
    outcome,
    query_for,
)
from .agent_store import encode, fingerprint
from .manager import SUMMARY_FIELDS, ManagerUnavailable
from .maple_combat import CombatAssessment
from .maple_progress import ATTACKS, ExperienceProgress, TrainingProgress
from .research import Research


class Halt(RuntimeError):
    """No more choices may be executed in this run."""


@dataclass(frozen=True)
class Ticket:
    task: str
    identity: str
    scene: str
    revision: int
    generation: int
    evidence: int


class Coordinator:
    RECOVERABLE = frozenset(("no_progress", "no_available_actions", "unstable_decisions"))
    RECOVERY_MS = 5000

    def __init__(
        self,
        store,
        settings,
        clock,
        client,
        task,
        instruction,
        identity,
        capabilities,
        *,
        resume=False,
        emit=lambda event: None,
    ):
        self.store, self.settings, self.clock, self.client = store, settings, clock, client
        self.task, self.instruction, self.identity = task, instruction, identity
        self.capabilities, self.output = capabilities, emit
        snapshot = store.acquire(task, identity, resume)
        self.resuming = resume
        self.plan = snapshot.get("plan")
        self.revision = snapshot.get("revision", 0)
        self.cursor = snapshot.get("cursor", 0)
        self.scene = snapshot.get("scene")
        self.expires = snapshot.get("expires", 0)
        self.generation = 0
        self.latest = snapshot.get("latest", 0)
        self.last_review = self.now()
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="manager")
        self.research = Research(store, task, client, settings, self.log, clock)
        self.pending = None
        self.blocked_since = None
        self.help = None
        self.last_problem = None
        self.repeated = False
        self.replanning = False
        self.blocked = True
        self.finished = self.started = False
        self.latest_state, self.feedback, self.facts = {}, None, {}
        self.escalated = False
        self.await_topic = None
        self.scope = None
        self.last_wait = None
        self.changed = False
        self.detail = {}
        self.notifications = []
        self.dependencies = snapshot.get("dependencies", {})
        self.used_sources = snapshot.get("used_sources", {})
        self.proposal_sources = {}
        self.outcomes = {}
        self.last_action = None
        self.intent = fingerprint(instruction.strip())
        self.worker_plans = False
        self.progress = ExperienceProgress()
        self.recovery_used = False
        self.recovery_actions = None
        self.recovery_until = None
        self.refreshed = False

    def now(self):
        return self.clock.now_mono_ms()

    @property
    def cloud_enabled(self):
        return self.client is not None

    def confirm_binding(self, character, preset, action, slot, frame, inferred):
        identity = fingerprint([character, preset, action, slot])
        self.store.confirm_binding(identity, action, slot, frame, self.task)
        self.log("binding", dict(action=action, inferred=inferred, frame=frame))

    def log(self, kind, data):
        event_id = self.store.event(self.task, kind, data)
        self.output(dict(kind=kind, task=self.task, **data))
        return event_id

    def discard(self, cause, **details):
        """Advance the evidence cursor without manufacturing an action result."""
        if isinstance(self.progress, TrainingProgress):
            self.progress.metrics.discard(cause, details.get("wait_ms", 0))
        self.latest = self.log("discard", dict(stage="before_input", cause=cause, **details))
        self.changed = True
        if self.recovery_actions is not None and self.recovery_until is None:
            self.recovery_actions = None
            self.generation += 1
        if self.recovery_until is not None:
            self.blocked = True
            raise Halt("local_recovery_failed")

    def ticket(self):
        return Ticket(self.task, self.identity, self.scene, self.revision, self.generation, self.latest)

    def valid(self, stamp):
        current = self.ticket()
        return (
            not self.finished
            and stamp.task == current.task
            and stamp.identity == current.identity
            and stamp.scene == current.scene
            and stamp.revision == current.revision
            and stamp.generation == current.generation
        )

    def track_training(self, runtime):
        self.progress = TrainingProgress(runtime["no_progress_skills"], runtime["max_failed_reviews"],
                                         baseline=self.progress.baseline)
        return self.progress

    def start_combat(self, scope):
        prior = self.store.combat_samples(scope) if scope else ()
        window = self.store.combat_window(scope) if scope else None
        self.progress.combat = CombatAssessment(scope, prior, window)

    def finish_combat(self):
        combat = getattr(self.progress, "combat", None)
        if combat:
            if combat.scope and (combat.new_samples or combat.window_record):
                count = min(combat.new_samples, len(combat.samples))
                samples = list(combat.samples)[-count:] if count else []
                self.store.save_combat_samples(combat.scope, samples, combat.window_record)
            self.log("combat_assessment", combat.report())

    def remaining_ms(self):
        """An active local instruction is bounded by the session's own monotonic deadline."""
        remaining = float("inf") if self.expires is None else (self.expires - self.store.now()) * 1000
        if self.recovery_until is not None:
            remaining = min(remaining, self.recovery_until - self.now())
        return remaining

    def permits(self, ticket, reserve_ms=0):
        return (not self.blocked and self.valid(ticket) and self.plan is not None
                and self.remaining_ms() > reserve_ms)

    def snapshot(self):
        return dict(
            plan=self.plan,
            scene=self.scene,
            scope=self.scope,
            dependencies=self.dependencies,
            used_sources=self.used_sources,
            intent=self.intent,
            revision=self.revision,
            cursor=self.cursor,
            latest=self.latest,
            # Paused tasks have a finite resume window, including local tasks.
            expires=self.expires if self.expires is not None else self.store.now() + self.settings["plan_ttl_s"],
        )

    def start(self, scene, state, facts):
        if self.started:
            raise Halt("duplicate_start")
        self.started = True
        if self.resuming and scene != self.scene:
            raise Halt("resume_scene_changed")
        self.scene, self.facts = scene, facts
        self.worker_plans = facts.get("operation_planning") == "qwen"
        self.gain_goal = self.worker_plans and self.instruction.strip() in {
            "经验增长", "确认经验增长", "在当前地图获得经验", "获得经验"
        }
        self._observe(state)
        self.scope = fingerprint([self.facts.get("experience_scope", self.identity), self.scene])
        self.facts = {k: v for k, v in facts.items() if k != "experience_scope"}
        self.log("task", dict(scene=scene, resumed=self.resuming, revision=self.revision))
        self.store.refresh()
        if self.resuming and not self.store.valid(self.dependencies):
            self._invalidate_knowledge()
        elif self.client:
            self._submit("luna" if self.resuming else "sol", "resume" if self.resuming else "initial")
        elif self.resuming:
            if not self.plan or self.expires <= self.store.now():
                raise Halt("offline_plan_expired")
            if self.worker_plans:
                self.expires = None
            self.blocked = False
        else:
            # Offline mode takes a single user-specified objective, with no surrogate manager.
            self._publish(
                dict(
                    objective=self.instruction,
                    success="仅依据新的可见结果",
                    interrupt=("目标达成或出现风险时停止，暂时无可行操作时等待新画面"
                               if self.worker_plans else "当前目标已完成或没有可行操作"),
                    constraint="",
                    actions=list(self.capabilities),
                    state_fields=list(HUD_FIELDS),
                    decision="revise",
                    reason="本地用户指令",
                ),
                "local",
            )

    def _observe(self, state):
        self.latest_state = state
        self.progress.observe(state)

    def _goal_verified(self, inspection):
        # Never let the model convert an intermediate skill into task completion.
        goal = self.instruction.strip()
        if self.worker_plans:
            if self.gain_goal:
                current = self.latest_state
                return (self.progress.gain_at(current) or 0) > 0
            # Training is continuous. A level, a hit or one successful inspection
            # cannot prove completion of the user's open-ended instruction.
            return False
        if inspection:
            return (self.plan and self.plan.get("inspect")
                    and inspection.get("question") == self.plan["objective"] == goal
                    and inspection.get("answer") == "yes")
        required = {"向左移动": "progress_left", "向右移动": "progress_right",
                    "展开历程任务提示": "tracker_open"}.get(goal)
        return bool(required and self.feedback and self.feedback.get("confirmed")
                    and self.feedback.get("effect") == required
                    and self.feedback.get("revision") == self.revision)

    def _submit(self, role, cause):
        if not self.client:
            raise Halt("manager_required_offline")
        if self.pending:
            raise Halt("concurrent_plan_writer")
        self.store.refresh()
        topics = self.store.public["topics"]
        full = cause in ("initial", "resume")
        stage = self.plan or {}
        if self.worker_plans:
            stage = {key: value for key, value in stage.items() if key != "actions"}
        delta = aggregate(self.store.since(self.task, self.cursor, kind=("feedback", "discard")))
        focus = set(stage.get("actions", [])) | set(delta["actions"])
        facts = focused_facts(self.facts, self.capabilities, focus, full=full)
        query, relevant = query_for(
            self.instruction, stage, self.latest_state, self.help, self.detail, facts, self.store.public
        )
        refs = self.store.lookup(query, scene=self.scene)
        relevant.update(event["topic"] for event in self.notifications)
        relevant.update(r["id"] for r in refs if r["id"] in topics)
        cached = {topic: brief for topic in sorted(relevant) if (brief := self.store.brief(topic))}
        refs = [r for r in refs if r["id"] not in topics]
        self.proposal_sources = {r["id"]: r["revision"] for r in refs}
        self.proposal_sources.update({name: self.store.revisions[name] for name in cached})
        # Stateless models still need the current goal, legal capabilities and stage constraints.
        # IDs, request traces, source URLs and full research evidence stay in the local audit log.
        request = dict(
            goal=self.instruction,
            phase=cause,
            stage=stage or None,
            scene=self.scene,
            observed=observation(self.latest_state),
            capabilities=self.capabilities,
            delta=delta,
            references=[r["reference"] for r in refs],
            cached=cached,
            topics={k: v for k, v in topics.items() if k not in cached and self.client.web},
        )
        if self.worker_plans:
            request["operation_planning"] = "qwen"
            request["task_type"] = "experience_gain" if self.gain_goal else "continuous"
            request["gain_since_start"] = self.progress.gain_at(self.latest_state)
            if isinstance(self.progress, TrainingProgress) and not full:
                observed = self.help["observed"] if self.help else self.latest_state
                request["training"] = self.progress.summary(observed)
        if facts:
            request["facts"] = facts
        if self.help:
            request["help"] = dict(
                reason=self.help["reason"],
                input_state=self.help["input_state"],
                observed=observation(self.help["observed"]),
            )
            request["observed"] = {
                k: v for k, v in request["observed"].items() if self.help["observed"].get(k) != v
            }
            last = self.help.get("last_result")
            if last and evidence(last) not in delta["evidence"]:
                request["help"]["last_result"] = evidence(last)
        if self.detail:
            request["conflict"] = self.detail
        if full or self.help or self.detail:
            request["rules"] = list(self.store.knowledge.worker_rules)
            if experience := self.store.experience(self.scope, query):
                request["experience"] = experience
        if cause == "initial" and (prior := self.store.previous(self.scope, self.intent)):
            request["prior_summary"] = prior
        if self.notifications:
            request["notifications"] = [
                {k: event[k] for k in ("topic", "status")} for event in self.notifications
            ]
        self.notifications = []
        ticket = self.ticket()
        self.log(
            "dispatch",
            dict(
                role=role,
                model=self.client.models[role],
                cause=cause,
                revision=ticket.revision,
                evidence=ticket.evidence,
                hits=list(self.proposal_sources),
                context_chars=len(encode(request)),
                context_sections=sorted(request),
                evidence_count=len(delta["evidence"]),
            ),
        )
        self._measure_blocking(self.blocked)
        self.dispatched_state = self._critical_state(self.latest_state)
        self.pending = (self.pool.submit(self.client.plan, role, request), role, cause, ticket, self.now())

    def _invalidate_knowledge(self):
        self.log("discard", dict(cause="knowledge_changed"))
        if self.pending:
            self.pending[0].cancel()
            self.pending = None
        self.generation += 1
        self.blocked = True
        self.plan = None
        self.feedback = self.last_action = None
        self.outcomes.clear()
        self.dependencies = {}
        self.detail = dict(reason="来源已过期或修订。重新核对当前目标和条件。")
        self._submit("luna", "knowledge_changed")

    @staticmethod
    def _critical_state(state):
        return {k: state.get(k) for k in ("tracker", "visible_slots", "level_estimate")}

    def _publish(self, proposal, role):
        # A new plan supersedes any outstanding retry from the previous revision.
        self.recovery_actions = self.recovery_until = None
        if proposal["decision"] != "keep":
            self.plan = {
                k: proposal[k]
                for k in ("objective", "success", "interrupt", "constraint", "actions", "state_fields")
            }
            self.feedback = self.last_action = None
            if isinstance(self.progress, TrainingProgress):
                self.progress.recent.clear()
                self.progress.visited.clear()
            self.outcomes.clear()
            self.dependencies = {}
            if proposal["decision"] == "observe":
                self.plan["actions"] = []
                self.plan["inspect"] = True
        elif not self.plan:
            raise Halt("unresolved_review")
        if self.worker_plans and self.client:
            # Keep the tactical update across revisions and pause/resume. A
            # reason is guidance only, never a source of input permissions.
            self.plan = dict(self.plan, strategy=proposal["reason"])
        self.dependencies.update(self.proposal_sources)
        # A later note cannot retroactively validate earlier evidence.
        for name, digest in self.dependencies.items():
            self.used_sources.setdefault(name, digest)
        # A simultaneous routine review can supersede an unread research notification.
        for update in self.notifications:
            self.log("discard", dict(cause="stale_research", topic=update["topic"]))
        self.notifications = []
        self.revision += 1
        # Only continuous local training uses the session deadline. Keep the finite
        # plan lifetime for navigation, observation and manager-issued objectives.
        self.expires = (None if self.worker_plans and not self.client
                        else self.store.now() + self.settings["plan_ttl_s"])
        self.blocked = self.escalated = self.refreshed = False
        self.replanning = False
        self.help = self.last_wait = None
        self.detail = {}
        self.last_review = self.now()
        self.store.save(self.task, self.snapshot())
        self.log(
            "plan",
            dict(
                role=role,
                revision=self.revision,
                change=proposal["decision"],
                objective=self.plan["objective"],
                reason=proposal["reason"],
                success=self.plan["success"],
                evidence=self.cursor,
            ),
        )

    def _replan(self, cause, reason, *, role="sol"):
        """Give the Manager one correction before ending an unresolved stage."""
        if self.replanning or not self.client:
            raise Halt(cause)
        self.replanning = self.blocked = True
        self.generation += 1
        self.detail = dict(reason=reason)
        self.log("replan", dict(cause=cause, role=role, reason=reason))
        self._submit(role, cause)

    def _accept(self, proposal, role, stamp):
        if not self.valid(stamp):
            self.log("discard", dict(role=role, cause="stale_plan"))
            return
        decision = proposal["decision"]
        if self.worker_plans:
            if "actions" in proposal:
                raise Halt("unexpected_manager_actions")
            proposal = dict(proposal, actions=list(self.capabilities) if decision == "revise" else [])
        if not set(proposal["actions"]) <= set(self.capabilities):
            raise Halt("unauthorized_action")
        if decision == "escalate":
            if role != "luna" or self.escalated:
                raise Halt("unresolved_escalation")
            self.escalated = self.blocked = True
            self.generation += 1
            self.detail = dict(reason=proposal["reason"], question=proposal["objective"])
            self._submit("sol", "escalation")
            return
        if decision == "pause":
            self.log("pause", dict(reason=proposal["reason"], role=role))
            raise Halt("manager_pause")
        inspection = (self.help or {}).get("observed", {}).get("inspection", {})
        if decision == "complete":
            confirmed = self._goal_verified(inspection)
            if not confirmed or not self.plan or not stamp.evidence or stamp.evidence != self.latest:
                return self._replan("completion_unverified", "没有证据确认用户目标完成。请安排下一步或补充观察。")
            self.log("complete", dict(role=role, reason=proposal["reason"], evidence=stamp.evidence))
            raise Halt("completed")
        topic = proposal["topic"]
        blocking = proposal["blocking"]
        if blocking and topic == "none":
            raise Halt("missing_research_question")
        if topic != "none":
            self.log("gap", dict(role=role, topic=topic, reason=proposal["reason"]))
            status = self.research.submit(topic, self.revision + int(not blocking), blocking)
            if blocking:
                self.blocked = True
                if status == "pending":
                    self.await_topic = topic
                    return
                if status == "cached":
                    self.notifications.append(dict(topic=topic, status="verified"))
                    self._submit("luna", "knowledge_hit")
                    return
                return self._research_fallback(topic, status)
        if decision == "revise" and not proposal["actions"]:
            return self._replan("empty_plan", "计划中没有动作。请选择可用动作或用 observe 核对关键事实。")
        if decision == "observe" and inspection.get("question") == proposal["objective"]:
            return self._replan("repeated_inspection", "同一问题已有回答。请根据结果换一个步骤。")
        if decision == "keep":
            if not self.plan or self.plan.get("inspect") or self.replanning or (
                self.help and (self.help["reason"] != "worker_review" or self.repeated)
            ):
                return self._replan("unresolved_review", "原步骤无法继续，请根据最新证据调整目标或动作。")
            if self.remaining_ms() <= 0:
                return self._replan("expired_plan_requires_revision", "原计划已过期，请重新制定当前步骤。")
        self.cursor = stamp.evidence
        self.changed = self.latest > self.cursor
        self._publish(proposal, role)

    def _research_fallback(self, topic, status):
        self._replan("research_unresolved", f"{topic} 未核实（{status}）。只安排不依赖该结论的步骤。",
                     role="luna")

    def recovery_exclusion(self, reason, observed=None):
        if reason != "no_progress" or not self.last_action or self.last_action["confirmed"]:
            return None
        action = self.last_action["action"]
        if action in ATTACKS and isinstance(self.progress, TrainingProgress):
            state = self.latest_state if observed is None else observed
            return self.progress.repeated_attack(state.get("minimap_xy"))
        return action

    def _recover(self, cause):
        """One fresh Qwen choice under the existing plan after a released review."""
        if (not self.worker_plans or not self.help or not self.help["allow_recovery"]
                or self.help["reason"] not in self.RECOVERABLE
                or not self.plan or self.plan.get("inspect")
                or self.remaining_ms() <= 0 or self.replanning or self.escalated or self.await_topic
                or not self.store.valid(self.dependencies)):
            return False
        observed = self.help["observed"]
        # In a live training loop a retry is a fresh choice within the same
        # plan. The plan expiry still applies during a transient cloud outage.
        continuous = isinstance(self.progress, TrainingProgress)
        if self.recovery_used and not continuous:
            return False
        visual = observed.get("visual", {})
        if (self.help["input_state"] != "released" or not observed.get("minimap_xy")
                or observed["minimap_xy"] != self.latest_state.get("minimap_xy")
                or self._critical_state(observed) != self._critical_state(self.latest_state)
                or visual.get("risk") != "clear" or visual.get("footing") != "standing"
                or visual.get("player") not in ("left", "center", "right")):
            return False
        excluded = self.recovery_exclusion(self.help["reason"], observed)
        available = set(observed.get("available_actions", ())) & set(self.plan["actions"])
        if not available - {excluded}:
            return False
        self.recovery_used = True
        self.recovery_until = None if continuous else self.now() + self.RECOVERY_MS
        self.recovery_actions = frozenset(available - {excluded})
        self.generation += 1
        self.blocked = False
        self.log("local_recovery", dict(cause=cause, reason=self.help["reason"], excluded=excluded,
                                        revision=self.revision, limit_ms=None if continuous else self.RECOVERY_MS))
        self.help = None
        return True

    def _measure_blocking(self, blocked):
        if not self.client or not isinstance(self.progress, TrainingProgress):
            return
        if blocked and self.blocked_since is None:
            self.blocked_since = self.now()
        elif not blocked and self.blocked_since is not None:
            self.progress.metrics.totals["manager_wait_ms"] += self.now() - self.blocked_since
            self.blocked_since = None

    def poll(self, state):
        try:
            return self._poll(state)
        finally:
            self._measure_blocking(self.blocked)

    def _poll(self, state):
        """Called between actions only, never while a key is held."""
        self._observe(state)
        if self.recovery_until is not None and self.remaining_ms() <= 0:
            raise Halt("local_recovery_expired")
        if self.gain_goal and not self.client and self._goal_verified({}):
            self.log("complete", dict(role="local", reason="experience_gain",
                                      gain=self.progress.gain_at(state)))
            raise Halt("completed")
        for update in self.research.updates():
            if update["revision"] != self.revision:
                self.log("discard", dict(cause="stale_research", topic=update["topic"]))
                continue
            self.notifications.append(update)
            if update["topic"] == self.await_topic:
                self.await_topic = None
                if update["status"] != "verified":
                    self._research_fallback(update["topic"], update["status"])
                    return None
        if self.dependencies.keys() & self.store.public["topics"].keys():
            self.store.refresh()
        if self.plan and not self.store.valid(self.dependencies):
            self._invalidate_knowledge()
            return None
        if self.pending:
            future, role, cause, stamp, start = self.pending
            if self.now() - start >= self.settings["deadline_ms"]:
                self.pending = None
                # Never override a completed (possibly explicit pause) response with a retry.
                running = not future.done()
                future.cancel()
                if running and cause == "request_review" and self._recover("manager_timeout"):
                    return None
                raise Halt("manager_timeout")
            if future.done():
                self.pending = None
                self.store.refresh()
                if not self.store.valid(self.proposal_sources) or not self.store.valid(self.dependencies):
                    self._invalidate_knowledge()
                    return None
                if self.valid(stamp) and self.dispatched_state != self._critical_state(state):
                    self.log("discard", dict(role=role, cause="critical_evidence_changed"))
                    if self.refreshed:
                        raise Halt("unstable_evidence")
                    self.refreshed = self.blocked = True
                    self.generation += 1
                    self._submit("luna", "changed_evidence")
                elif self.valid(stamp):
                    try:
                        proposal = future.result()
                    except ManagerUnavailable:
                        if cause == "request_review" and self._recover("manager_unavailable"):
                            return None
                        raise
                    self.log("response", dict(role=role, elapsed_ms=self.now() - start))
                    self._accept(proposal, role, stamp)
                else:
                    self.log("discard", dict(cause="superseded_" + cause))
        if self.recovery_until is not None:
            return self.plan
        if not self.pending and not self.await_topic:
            if self.help:
                if not self.client and self._recover("local_only"):
                    return None
                if self.repeated and not self.replanning:
                    self._replan("repeated_review", "相同计划和观测再次产生相同阻碍。请换用其他可行步骤。")
                else:
                    self._submit("luna", "request_review")
            elif self.notifications:
                self._submit("luna", "knowledge_update")
            elif self.plan:
                remaining = self.remaining_ms()
                if remaining <= self.settings["deadline_ms"] and self.client:
                    self._submit("luna", "renew")
                elif (self.client and not self.worker_plans
                      and self.now() - self.last_review >= self.settings["review_check_s"] * 1000):
                    self.last_review = self.now()
                    if self.changed:
                        self._submit("luna", "periodic")
        if self.plan and self.remaining_ms() <= 0:
            self.blocked = True
            if not self.pending and not self.await_topic:
                raise Halt("plan_expired")
        return None if self.blocked else self.plan

    def request_review(self, reason, frame, state, *, allow_recovery=False):
        if self.recovery_until is not None:
            raise Halt("local_recovery_failed")
        if self.help:
            if (
                any(self.help["observed"].get(key) != value for key, value in state.items())
                or reason != self.help["reason"]
            ):
                self.latest = self.log(
                    "additional_evidence", dict(frame=frame, reason=reason, observed=state)
                )
                self.help = dict(self.help, frame=frame, observed=state, reason=reason, allow_recovery=allow_recovery)
                self._observe(state)
                if self.pending:
                    # Coalesce new evidence while the previous proposal is still running.
                    self.generation += 1
            return
        problem = (reason, state, self.plan)
        if self.repeated and self.last_problem == problem:
            raise Halt("unresolved_review")
        self.repeated = self.last_problem == problem
        self.last_problem = problem
        self.generation += 1
        self.blocked = True
        self.help = dict(
            request_id=uuid4().hex,
            revision=self.revision,
            frame=frame,
            reason=reason,
            input_state="released",
            allow_recovery=allow_recovery,
            observed=state,
            last_result=self.last_action,
        )
        if isinstance(self.progress, TrainingProgress):
            self.help["diagnosis"] = self.progress.diagnosis(state) if reason == "no_progress" else reason
        self.latest = self.log("help", self.help)
        if self.pending:
            self.pending[0].cancel()
            self.log("discard", dict(cause="superseded_" + self.pending[2]))
            self.pending = None
        self.poll(state)

    def worker_feedback(self):
        if not self.last_action:
            return None
        last = self.last_action
        outcomes = self.outcomes[last["action"]]
        if len(outcomes) == 1:
            return last
        current = outcome(last, self.plan["state_fields"])
        return dict(last, contrasts=[value for key, value in outcomes.items() if key != current])

    def record(self, feedback):
        self.progress.record(feedback)
        self.latest_state = feedback["after"]
        self.latest = self.log("feedback", feedback)
        self.feedback = dict(feedback, id=self.latest)
        if self.recovery_actions is not None:
            continuous = self.recovery_until is None
            confirmed = (self.remaining_ms() > 0 and feedback["accepted"] and feedback["confirmed"]
                         and feedback["action"] in self.recovery_actions)
            self.log("recovery_result", dict(action=feedback["action"], confirmed=confirmed,
                                              exp_gain=feedback.get("exp_gain")))
            self.recovery_actions = self.recovery_until = None
            self.generation += 1
            if not confirmed and not continuous:
                self.blocked = True
                raise Halt("local_recovery_failed")
        if feedback["action"] != "wait":
            self.last_problem = None
            self.repeated = False
            prior = self.last_action
            self.last_action = self.feedback
            if prior and prior["action"] == feedback["action"]:
                # Keep just the first reading and counts, never a chain of earlier frames.
                span = prior.get("span", {})
                self.last_action = dict(
                    self.feedback,
                    span=dict(
                        count=span.get("count", 1) + 1,
                        confirmed=span.get("confirmed", int(prior["confirmed"])) + int(feedback["confirmed"]),
                        first=span.get("first", prior["before"]),
                    ),
                )
            key = outcome(feedback, self.plan["state_fields"])
            outcomes = self.outcomes.setdefault(feedback["action"], {})
            outcomes[key] = dict(effect=feedback["effect"], confirmed=feedback["confirmed"])
            if key[2]:
                outcomes[key]["trend"] = dict(key[2])
        if feedback["action"] != "wait" or feedback["after"] != feedback["before"]:
            self.changed = True
            self.last_wait = None
        elif self.last_wait is None:
            self.last_wait = self.now()
        elif self.now() - self.last_wait >= self.settings["review_check_s"] * 1000:
            self.request_review("no_new_evidence", feedback["frame"], feedback["after"])

    def close(self, reason, *, released, pause=False):
        """The host must release and close the backend before calling this method."""
        if self.finished:
            return
        self._measure_blocking(False)
        self.finished = True
        self.generation += 1
        if self.pending:
            self.pending[0].cancel()
        self.pool.shutdown(wait=False, cancel_futures=True)
        can_pause = self.plan and released and not self.blocked and self.recovery_until is None
        status = "paused" if pause and can_pause else "closed"
        if released:
            self.finish_combat()
        self.log("end", dict(status=status, reason=reason, released=released))
        self.store.save(self.task, self.snapshot(), status=status)
        try:
            if status == "closed" and self.client and self.scope and released:
                self.store.refresh()
                rows = self.store.since(self.task)
                request = dict(
                    goal=self.instruction,
                    end=reason,
                    stage=self.plan,
                    changes=milestones(rows),
                    outcome=aggregate(rows),
                    prior=self.store.experience(self.scope, self.instruction),
                )
                if isinstance(self.progress, TrainingProgress):
                    request["training"] = self.progress.summary(self.latest_state)
                started = self.now()
                self.log(
                    "dispatch",
                    dict(
                        role="sol",
                        cause="summary",
                        model=self.client.models["sol"],
                        context_chars=len(encode(request)),
                        context_sections=sorted(request),
                        evidence_count=len(request["outcome"]["evidence"]),
                    ),
                )
                summary = self.client.call("summary", request, SUMMARY_FIELDS)
                supported = any(r["kind"] == "feedback" and r["accepted"] and r["confirmed"] for r in rows)
                if self.worker_plans:
                    gain = self.progress.gain_at(self.latest_state)
                    supported = supported and bool(gain)
                    if isinstance(self.progress, TrainingProgress) and self.progress.metrics.frames:
                        metrics = self.progress.metrics
                        supported = supported and metrics.input_started and gain > (metrics.before_input_gain or 0)
                if summary["assessment"] == "support" and not supported:
                    summary = dict(summary, assessment="uncertain")
                self.log("summary", dict(summary, elapsed_ms=self.now() - started))
                self.store.save_summary(self.task, summary)
                if any(r["kind"] == "feedback" and r["accepted"] for r in rows):
                    self.store.remember(self.task, self.scope, summary)
        except Exception as exc:
            self.log("summary_failed", dict(reason=type(exc).__name__))
        finally:
            self.research.close()
            if self.client and hasattr(self.client, "budget"):
                self.log(
                    "budget",
                    dict(
                        estimated_usd=self.client.budget.committed_usd,
                        calls=self.client.budget.calls_in_rolling_hour(),
                    ),
                )
        return status
