from __future__ import annotations

import os
import re
import warnings
from datetime import datetime
from typing import Any

# LangChain currently emits this Python 3.14 compatibility warning from an
# internal Pydantic v1 fallback path. It is noisy but not actionable here.
warnings.filterwarnings(
    "ignore",
    message=r"Core Pydantic V1 functionality isn't compatible with Python 3\.14 or greater\.",
    category=UserWarning,
)

import pandas as pd
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from app_config import AppConfig
from data_loader import CSVPack, DAY_ORDER, SectionContext, build_section_context
from scheduler import ScheduleArtifacts, build_constraint_summary, generate_dummy_schedule, validate_schedule
from vector_index import VectorIndex

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "for",
    "from",
    "give",
    "how",
    "in",
    "is",
    "me",
    "of",
    "please",
    "section",
    "show",
    "tell",
    "the",
    "this",
    "to",
    "what",
    "which",
}

HARD_RULES = [
    "A teacher cannot be assigned to two classes in the same slot.",
    "A room cannot host more than one class in the same slot.",
    "A section cannot have overlapping classes.",
    "Lab subjects must occupy consecutive slots matching their duration.",
    "Room blocks from other_routines.csv are unavailable.",
    "Teacher daily load cannot exceed max_hours_per_day.",
]


def _infer_intent(query: str) -> str:
    lowered = query.lower()
    if (
        lowered.startswith("add ")
        or lowered.startswith("remove ")
        or lowered.startswith("delete ")
        or lowered.startswith("swap ")
        or lowered.startswith("interchange ")
        or lowered.startswith("move ")
        or any(token in lowered for token in ["swap", "interchange", "move ", "reschedule", "shift ", "remove", "delete", "drop ", "add class", "add subject", "add session", "change room", "change teacher", "replace teacher", "replace room", "update class"])
    ):
        return "edit_schedule"
    if any(token in lowered for token in ["validate", "conflict", "clash", "issue", "report"]):
        return "validate_schedule"
    if any(token in lowered for token in ["generate", "create", "build", "dummy", "routine", "timetable", "schedule"]):
        return "generate_schedule"
    if any(token in lowered for token in ["constraint", "rule", "availability", "preference"]):
        return "constraints"
    return "qa"


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    return [token for token in tokens if token not in STOPWORDS and len(token) > 1]


def _unique_nonempty(values: list[Any]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        text = str(value or "").strip()
        if not text or text.lower() == "nan" or text in seen:
            continue
        seen.add(text)
        output.append(text)
    return output


def _short_list(items: list[str], limit: int = 6) -> str:
    if not items:
        return "none"
    if len(items) <= limit:
        return ", ".join(items)
    return ", ".join(items[:limit]) + f", and {len(items) - limit} more"


def _is_teacher_query(text: str) -> bool:
    lowered = text.lower()
    return any(token in lowered for token in ["teacher", "teachers", "teach", "teaches", "faculty", "takes", "take", "taken by", "who takes", "who teaches"])


def _wants_broad_scope(text: str) -> bool:
    lowered = text.lower()
    return any(
        phrase in lowered
        for phrase in [
            "all sections",
            "every section",
            "across all sections",
            "across sections",
            "system-wide",
            "system wide",
            "full system",
            "source mapping",
            "static mapping",
            "all mappings",
            "csv pack",
        ]
    )


def _normalize_section_token(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _extract_days(text: str) -> list[str]:
    pattern = re.compile(r"(?i)\b(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Mon|Tue|Wed|Thu|Fri|Sat)\b")
    lookup = {
        "mon": "Monday",
        "monday": "Monday",
        "tue": "Tuesday",
        "tuesday": "Tuesday",
        "wed": "Wednesday",
        "wednesday": "Wednesday",
        "thu": "Thursday",
        "thursday": "Thursday",
        "fri": "Friday",
        "friday": "Friday",
        "sat": "Saturday",
        "saturday": "Saturday",
    }
    days: list[str] = []
    for match in pattern.findall(text):
        day = lookup[str(match).lower()]
        if day not in days:
            days.append(day)
    return days


class WorkflowState(TypedDict, total=False):
    query: str
    section_key: str | None
    intent: str
    context_rows: list[dict[str, Any]]
    schedule: ScheduleArtifacts | None
    constraint_summary: dict[str, Any] | None
    response: str
    schedule_error: str | None
    edit_summary: str | None


class GeminiResponder:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.enabled = False
        self.model: ChatGoogleGenerativeAI | None = None
        if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
            try:
                self.model = ChatGoogleGenerativeAI(
                    model=self.config.gemini_model,
                    temperature=0.25,
                )
                self.enabled = True
            except Exception:
                self.model = None
                self.enabled = False

    def _style_hint(self, intent: str) -> str:
        hints = {
            "qa": "Answer directly. Prefer a short lead sentence and then compact bullets only if they add clarity.",
            "generate_schedule": "Summarize the generated result clearly. Highlight section, row count, and issues.",
            "validate_schedule": "Lead with the validation result first, then list only the most important issues.",
            "edit_schedule": "State the applied edit first, then the updated schedule state and any remaining issues.",
            "constraints": "Present the constraints as a clear summary, not a raw dump.",
            "status": "Polish the message into clear app-facing UI copy. Keep it short and factual.",
        }
        return hints.get(intent, hints["qa"])

    def _extract_text(self, response: Any) -> str:
        content = getattr(response, "content", "")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    text = item.get("text")
                    if text:
                        parts.append(str(text))
            return "\n".join(part.strip() for part in parts if str(part).strip()).strip()
        return str(content).strip() if content else ""

    def refine(self, text: str, query: str = "", intent: str = "qa") -> str:
        if self.enabled and self.model is not None:
            prompt = f"""
Rewrite the grounded answer for the user.
Do not add, remove, or change facts.
Keep all names, ids, counts, and issue totals exactly as written.
Keep the answer concise, polished, and easy to scan in Streamlit markdown.
Do not invent missing context.
If the answer is already strong, lightly refine it instead of rewriting aggressively.

Style requirement:
{self._style_hint(intent)}

Intent: {intent}
User query: {query}

Grounded answer:
{text}
""".strip()
            try:
                response = self.model.invoke(prompt)
                content = self._extract_text(response)
                if content:
                    return content
            except Exception:
                pass
        return text

    def respond(self, query: str, intent: str, grounded_answer: str) -> str:
        return self.refine(text=grounded_answer, query=query, intent=intent)


class RoutineChatWorkflow:
    def __init__(self, config: AppConfig, pack: CSVPack, vector_index: VectorIndex) -> None:
        self.config = config
        self.pack = pack
        self.vector_index = vector_index
        self.responder = GeminiResponder(config)
        self.section_keys = pack.sections["section_key"].astype(str).tolist()
        self.section_key_set = set(self.section_keys)
        self.section_key_index = {
            _normalize_section_token(section_key): section_key for section_key in self.section_keys
        }
        self.graph = self._compile()

    def refine_text(self, text: str, query: str = "", intent: str = "status") -> str:
        return self.responder.refine(text=text, query=query, intent=intent)

    def _compile(self):
        workflow = StateGraph(WorkflowState)
        workflow.add_node("detect_intent", self._detect_intent)
        workflow.add_node("retrieve_context", self._retrieve_context)
        workflow.add_node("modify_schedule", self._modify_schedule)
        workflow.add_node("generate_schedule", self._generate_schedule)
        workflow.add_node("validate_schedule", self._validate_schedule)
        workflow.add_node("compose_response", self._compose_response)

        workflow.add_edge(START, "detect_intent")
        workflow.add_edge("detect_intent", "retrieve_context")
        workflow.add_conditional_edges(
            "retrieve_context",
            self._route_after_retrieval,
            {
                "modify_schedule": "modify_schedule",
                "generate_schedule": "generate_schedule",
                "compose_response": "compose_response",
            },
        )
        workflow.add_conditional_edges(
            "modify_schedule",
            self._route_after_modify,
            {"validate_schedule": "validate_schedule", "compose_response": "compose_response"},
        )
        workflow.add_conditional_edges(
            "generate_schedule",
            self._route_after_schedule,
            {"validate_schedule": "validate_schedule", "compose_response": "compose_response"},
        )
        workflow.add_edge("validate_schedule", "compose_response")
        workflow.add_edge("compose_response", END)
        return workflow.compile()

    def _section_context(self, section_key: str) -> SectionContext:
        return build_section_context(self.pack, section_key)

    def _detect_section_key(self, query: str) -> str | None:
        normalized_query = _normalize_section_token(query)
        for normalized_key, section_key in self.section_key_index.items():
            if normalized_key and normalized_key in normalized_query:
                return section_key

        match = re.search(r"\b([A-Z]{2,})\s*[- ]\s*(\d+)\s*[- ]\s*([A-Z])\b", query.upper())
        if not match:
            return None
        candidate = f"{match.group(1)}-{int(match.group(2))}-{match.group(3)}"
        return candidate if candidate in self.section_key_set else None

    def _resolve_section_key(self, state: dict[str, Any]) -> str | None:
        explicit_section_key = state.get("section_key")
        if explicit_section_key:
            return str(explicit_section_key)

        detected = self._detect_section_key(state["query"])
        if detected:
            return detected

        schedule = state.get("schedule")
        if schedule is not None and state["intent"] in {"generate_schedule", "validate_schedule"}:
            return schedule.section_key

        lowered = state["query"].lower()
        if schedule is not None and any(
            phrase in lowered for phrase in ["current schedule", "current routine", "current timetable"]
        ):
            return schedule.section_key
        return None

    def _extract_entity_ids(self, query: str) -> dict[str, list[str]]:
        upper_query = query.upper()
        patterns = {
            "subject_ids": r"\bS\d{3,}\b",
            "teacher_ids": r"\bT\d{3,}\b",
            "room_ids": r"\b(?:R|L)\d{2,3}\b",
        }
        extracted: dict[str, list[str]] = {}
        for key, pattern in patterns.items():
            matches = re.findall(pattern, upper_query)
            extracted[key] = _unique_nonempty(matches)
        return extracted

    def _row_to_context(
        self,
        table_name: str,
        row_id: str,
        row_dict: dict[str, Any],
        score: float = 100.0,
    ) -> dict[str, Any]:
        text_parts = [f"table: {table_name}", f"row_id: {row_id}"]
        for column, value in row_dict.items():
            text_parts.append(f"{column}: {value}")
        return {
            "table": table_name,
            "row_id": row_id,
            "distance": round(score, 4),
            "text": " | ".join(text_parts),
        }

    def _matched_subject_name(self, query: str, section_key: str | None = None) -> str | None:
        frame = self._section_context(section_key).subject_rows if section_key else self.pack.subjects
        names = self._match_names(query, frame["subject_name"].astype(str).tolist())
        return names[0] if names else None

    def _matched_subject_rows(self, query: str, section_key: str | None = None) -> pd.DataFrame:
        matched_name = self._matched_subject_name(query, section_key)
        if not matched_name:
            return pd.DataFrame()
        frame = self._section_context(section_key).subject_rows if section_key else self.pack.subjects
        return frame[frame["subject_name"].astype(str) == matched_name].copy()

    def _exact_context_search(self, query: str, section_key: str | None) -> list[dict[str, Any]]:
        entity_ids = self._extract_entity_ids(query)
        lowered = query.lower()
        exact_rows: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        section_context = self._section_context(section_key) if section_key else None

        def add_row(table_name: str, row_id: str, row_dict: dict[str, Any], score: float = 100.0) -> None:
            key = (table_name, row_id)
            if key in seen:
                return
            seen.add(key)
            exact_rows.append(self._row_to_context(table_name, row_id, row_dict, score))

        if entity_ids["subject_ids"]:
            for subject_id in entity_ids["subject_ids"]:
                subject_match = self.pack.subjects[self.pack.subjects["subject_id"].astype(str) == subject_id]
                if subject_match.empty:
                    continue
                subject_row = subject_match.iloc[0].to_dict()
                add_row("subjects", subject_id, subject_row, 200.0)

                mappings = self.pack.teacher_subject_map[
                    self.pack.teacher_subject_map["subject_id"].astype(str) == subject_id
                ].copy()
                if section_context is not None:
                    mappings = mappings[mappings["section"].astype(str) == section_context.section]
                for _, mapping in mappings.iterrows():
                    mapping_row = mapping.to_dict()
                    mapping_row_id = f"{subject_id}:{mapping_row['teacher_id']}:{mapping_row['section']}"
                    add_row("teacher_subject_map", mapping_row_id, mapping_row, 180.0)

                if any(token in lowered for token in ["who", "teach", "teacher", "faculty", "mapped"]):
                    teacher_ids = mappings["teacher_id"].astype(str).unique().tolist()
                    teacher_rows = self.pack.teachers[self.pack.teachers["teacher_id"].astype(str).isin(teacher_ids)]
                    for _, teacher in teacher_rows.iterrows():
                        teacher_row = teacher.to_dict()
                        add_row("teachers", str(teacher_row["teacher_id"]), teacher_row, 170.0)

        if not entity_ids["subject_ids"]:
            matched_subject_rows = self._matched_subject_rows(query, section_key)
            for _, subject in matched_subject_rows.iterrows():
                subject_row = subject.to_dict()
                subject_id = str(subject_row["subject_id"])
                add_row("subjects", subject_id, subject_row, 195.0)

                mappings = self.pack.teacher_subject_map[
                    self.pack.teacher_subject_map["subject_id"].astype(str) == subject_id
                ].copy()
                if section_context is not None:
                    mappings = mappings[mappings["section"].astype(str) == section_context.section]
                for _, mapping in mappings.iterrows():
                    mapping_row = mapping.to_dict()
                    mapping_row_id = f"{subject_id}:{mapping_row['teacher_id']}:{mapping_row['section']}"
                    add_row("teacher_subject_map", mapping_row_id, mapping_row, 175.0)

                if _is_teacher_query(lowered):
                    teacher_ids = mappings["teacher_id"].astype(str).unique().tolist()
                    teacher_rows = self.pack.teachers[self.pack.teachers["teacher_id"].astype(str).isin(teacher_ids)]
                    for _, teacher in teacher_rows.iterrows():
                        teacher_row = teacher.to_dict()
                        add_row("teachers", str(teacher_row["teacher_id"]), teacher_row, 165.0)

        if entity_ids["teacher_ids"]:
            for teacher_id in entity_ids["teacher_ids"]:
                teacher_match = self.pack.teachers[self.pack.teachers["teacher_id"].astype(str) == teacher_id]
                if teacher_match.empty:
                    continue
                teacher_row = teacher_match.iloc[0].to_dict()
                add_row("teachers", teacher_id, teacher_row, 200.0)

                mappings = self.pack.teacher_subject_map[
                    self.pack.teacher_subject_map["teacher_id"].astype(str) == teacher_id
                ].copy()
                if section_context is not None:
                    mappings = mappings[mappings["section"].astype(str) == section_context.section]
                for _, mapping in mappings.iterrows():
                    mapping_row = mapping.to_dict()
                    mapping_row_id = f"{teacher_id}:{mapping_row['subject_id']}:{mapping_row['section']}"
                    add_row("teacher_subject_map", mapping_row_id, mapping_row, 180.0)

        if entity_ids["room_ids"]:
            for room_id in entity_ids["room_ids"]:
                room_match = self.pack.rooms[self.pack.rooms["room_id"].astype(str) == room_id]
                if room_match.empty:
                    continue
                room_row = room_match.iloc[0].to_dict()
                add_row("rooms", room_id, room_row, 200.0)

                occupied_rows = self.pack.generated_routine_sample[
                    self.pack.generated_routine_sample["room_id"].astype(str) == room_id
                ].head(4)
                for _, occupied in occupied_rows.iterrows():
                    occupied_row = occupied.to_dict()
                    occupied_row_id = f"{room_id}:{occupied_row['day']}:{occupied_row['slot_id']}"
                    add_row("generated_routine_sample", occupied_row_id, occupied_row, 165.0)

        return exact_rows[: self.config.retrieval_limit]

    def _preferred_tables(self, query: str, intent: str) -> set[str]:
        lowered = query.lower()
        if intent == "constraints":
            return {"sections", "subjects", "teacher_subject_map", "teachers", "timeslots", "other_routines", "validation_report"}
        if intent == "generate_schedule":
            return {"sections", "subjects", "teacher_subject_map", "teachers", "rooms", "timeslots", "other_routines"}
        if intent == "validate_schedule":
            return {"validation_report", "generated_routine_sample", "other_routines", "teachers", "rooms", "timeslots"}
        if "teacher" in lowered or "faculty" in lowered:
            return {"teachers", "teacher_subject_map", "sections"}
        if "subject" in lowered or "course" in lowered:
            return {"subjects", "teacher_subject_map", "sections"}
        if "room" in lowered:
            return {"rooms", "other_routines", "generated_routine_sample"}
        return {"sections", "subjects", "teacher_subject_map", "teachers"}

    def _local_context_search(self, query: str, section_key: str | None, intent: str) -> list[dict[str, Any]]:
        context = self._section_context(section_key) if section_key else None
        query_tokens = _tokenize(query)
        preferred_tables = self._preferred_tables(query, intent)
        relevant_subject_ids = set(context.subject_rows["subject_id"].astype(str).tolist()) if context else set()
        relevant_teacher_ids = set(context.teacher_rows["teacher_id"].astype(str).tolist()) if context else set()

        candidates: list[dict[str, Any]] = []
        for table_name, frame in self.pack.tables.items():
            key_column = str(frame.columns[0])
            for row_number, (_, row) in enumerate(frame.iterrows(), start=2):
                row_dict = row.to_dict()
                row_id = str(
                    row_dict.get("section_key")
                    or row_dict.get(key_column)
                    or f"{table_name}-{row_number}"
                )
                text_parts = [f"table: {table_name}", f"row_id: {row_id}"]
                for column, value in row_dict.items():
                    text_parts.append(f"{column}: {value}")
                text = " | ".join(text_parts)
                lower_text = text.lower()

                score = 0.0
                if table_name in preferred_tables:
                    score += 1.6
                if not query_tokens:
                    score += 0.2
                score += sum(1.3 for token in query_tokens if token in lower_text)

                if context is not None:
                    if context.section_key.lower() in lower_text:
                        score += 3.0
                    if context.department.lower() in lower_text:
                        score += 1.7
                    if str(context.semester) in lower_text:
                        score += 1.0
                    if str(context.section).lower() in lower_text:
                        score += 0.6
                    if str(row_dict.get("subject_id") or "") in relevant_subject_ids:
                        score += 2.0
                    if str(row_dict.get("teacher_id") or "") in relevant_teacher_ids:
                        score += 2.0
                    if (
                        str(row_dict.get("department") or "") == context.department
                        and str(row_dict.get("semester") or "") == str(context.semester)
                    ):
                        score += 1.5
                    if str(row_dict.get("section") or "") == context.section:
                        score += 0.8

                if score <= 0:
                    continue

                candidates.append(
                    {
                        "table": table_name,
                        "row_id": row_id,
                        "distance": round(score, 4),
                        "text": text,
                        "_score": score,
                    }
                )

        candidates.sort(key=lambda item: (-item["_score"], item["table"], item["row_id"]))
        deduped: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for item in candidates:
            key = (item["table"], item["row_id"])
            if key in seen:
                continue
            seen.add(key)
            deduped.append({k: v for k, v in item.items() if k != "_score"})
            if len(deduped) >= self.config.retrieval_limit:
                break
        return deduped

    def _detect_intent(self, state: dict[str, Any]) -> dict[str, Any]:
        return {"intent": _infer_intent(state["query"])}

    def _retrieve_context(self, state: dict[str, Any]) -> dict[str, Any]:
        section_key = self._resolve_section_key(state)
        context_rows = self._exact_context_search(state["query"], section_key)
        if not context_rows:
            context_rows = self._local_context_search(state["query"], section_key, state["intent"])
        if len(context_rows) < max(2, self.config.retrieval_limit // 2):
            vector_query = state["query"] if not section_key else f"{state['query']} section {section_key}"
            vector_rows = self.vector_index.query(vector_query, self.config.retrieval_limit)
            seen = {(row["table"], row["row_id"]) for row in context_rows}
            for row in vector_rows:
                key = (row["table"], row["row_id"])
                if key in seen:
                    continue
                seen.add(key)
                context_rows.append(row)
                if len(context_rows) >= self.config.retrieval_limit:
                    break
        return {
            "section_key": section_key,
            "context_rows": context_rows[: self.config.retrieval_limit],
        }

    def _subject_section_key(self, subject_row: dict[str, Any], section_value: str) -> str:
        return f"{subject_row['department']}-{int(subject_row['semester'])}-{str(section_value).strip()}"

    def _current_schedule_subject_rows(
        self,
        schedule: ScheduleArtifacts | None,
        subject_id: str | None = None,
        subject_name: str | None = None,
        section_key: str | None = None,
    ) -> pd.DataFrame:
        if schedule is None or schedule.schedule_df.empty:
            return pd.DataFrame()
        if section_key and schedule.section_key != section_key:
            return schedule.schedule_df.iloc[0:0].copy()

        rows = schedule.schedule_df.copy()
        if subject_id:
            rows = rows[rows["subject_id"].astype(str) == str(subject_id)].copy()
        elif subject_name:
            rows = rows[rows["subject_name"].astype(str) == str(subject_name)].copy()
        return rows

    def _current_schedule_teacher_rows(
        self,
        schedule: ScheduleArtifacts | None,
        teacher_id: str,
        section_key: str | None = None,
    ) -> pd.DataFrame:
        if schedule is None or schedule.schedule_df.empty:
            return pd.DataFrame()
        if section_key and schedule.section_key != section_key:
            return schedule.schedule_df.iloc[0:0].copy()
        return schedule.schedule_df[schedule.schedule_df["teacher_id"].astype(str) == str(teacher_id)].copy()

    def _current_schedule_room_rows(
        self,
        schedule: ScheduleArtifacts | None,
        room_id: str,
        section_key: str | None = None,
    ) -> pd.DataFrame:
        if schedule is None or schedule.schedule_df.empty:
            return pd.DataFrame()
        if section_key and schedule.section_key != section_key:
            return schedule.schedule_df.iloc[0:0].copy()
        return schedule.schedule_df[schedule.schedule_df["room_id"].astype(str) == str(room_id)].copy()

    def _format_schedule_subject_labels(self, rows: pd.DataFrame) -> list[str]:
        if rows.empty:
            return []
        return _unique_nonempty(
            [
                f"{row['subject_name']} ({row['subject_id']})"
                for _, row in rows[["subject_id", "subject_name"]].drop_duplicates().iterrows()
            ]
        )

    def _format_room_usage_lines(
        self,
        rows: pd.DataFrame,
        include_section: bool = False,
    ) -> list[str]:
        if rows.empty:
            return []
        ordered = rows.copy()
        if "section_key" not in ordered.columns and {"department", "semester", "section"}.issubset(ordered.columns):
            ordered["section_key"] = ordered.apply(
                lambda row: f"{row['department']}-{int(row['semester'])}-{row['section']}",
                axis=1,
            )
        if "slot_number" not in ordered.columns or ordered["slot_number"].isna().all():
            slot_number_lookup = self.pack.timeslots.set_index("slot_id")["slot_number"].to_dict()
            ordered["slot_number"] = ordered["slot_id"].map(slot_number_lookup)
        if "day_order" not in ordered.columns:
            ordered["day_order"] = ordered["day"].map({day: index for index, day in enumerate(DAY_ORDER, start=1)})
        ordered = ordered.sort_values(["day_order", "slot_number", "section_key", "subject_name"], kind="stable")
        lines: list[str] = []
        for _, row in ordered.iterrows():
            prefix = f"{row['section_key']}: " if include_section and str(row.get("section_key") or "").strip() else ""
            slot_number = int(row["slot_number"]) if pd.notna(row.get("slot_number")) else "?"
            teacher_name = str(row.get("teacher_name") or "").strip()
            teacher_part = f" with {teacher_name}" if teacher_name else ""
            lines.append(
                f"- {prefix}{row['day']} slot {slot_number} -> {row['subject_name']}{teacher_part}"
            )
        return lines

    def _exact_subject_answer(
        self,
        subject_id: str,
        query: str,
        section_key: str | None,
        schedule: ScheduleArtifacts | None = None,
    ) -> str:
        subject_match = self.pack.subjects[self.pack.subjects["subject_id"].astype(str) == subject_id]
        if subject_match.empty:
            return f"No subject with id `{subject_id}` was found."

        subject_row = subject_match.iloc[0].to_dict()
        section_context = self._section_context(section_key) if section_key else None
        current_schedule_rows = self._current_schedule_subject_rows(
            schedule,
            subject_id=subject_id,
            section_key=section_key,
        )
        current_schedule_teachers = []
        if not current_schedule_rows.empty:
            current_schedule_teachers = _unique_nonempty(
                [
                    f"{row['teacher_name']} ({row['teacher_id']})"
                    for _, row in current_schedule_rows[["teacher_id", "teacher_name"]].drop_duplicates().iterrows()
                ]
            )
        mappings = self.pack.teacher_subject_map[
            self.pack.teacher_subject_map["subject_id"].astype(str) == subject_id
        ].copy()
        if section_context is not None:
            mappings = mappings[mappings["section"].astype(str) == section_context.section]

        teacher_lookup = self.pack.teachers.set_index("teacher_id")["teacher_name"].to_dict()
        ask_teachers = _is_teacher_query(query)
        broad_scope = _wants_broad_scope(query)

        lines = [f"Subject `{subject_id}`:"]
        lines.append(f"- Name: {subject_row['subject_name']}")
        lines.append(f"- Department: {subject_row['department']}")
        lines.append(f"- Semester: {int(subject_row['semester'])}")
        lines.append(f"- Type: {subject_row['type']}")
        lines.append(f"- Hours per week: {int(subject_row['hours_per_week'])}")
        lines.append(f"- Duration: {int(subject_row['duration'])} slot(s)")

        if mappings.empty and not current_schedule_teachers:
            if section_context is not None:
                lines.append(f"- Mapped teachers in `{section_context.section_key}`: none found")
            else:
                lines.append("- Mapped teachers: none found")
            return "\n".join(lines)

        if ask_teachers:
            lines = [f"Teachers for `{subject_id}` ({subject_row['subject_name']}):"]
            if current_schedule_teachers and schedule is not None:
                lines.append(
                    f"- Current loaded schedule `{schedule.section_key}`: {', '.join(current_schedule_teachers)}"
                )
                if section_context is None and not broad_scope:
                    return "\n".join(lines)

        if section_context is not None:
            teachers = _unique_nonempty(
                [f"{teacher_lookup.get(str(row['teacher_id']), row['teacher_id'])} ({row['teacher_id']})" for _, row in mappings.iterrows()]
            )
            if ask_teachers:
                if current_schedule_teachers and schedule is not None and schedule.section_key == section_context.section_key:
                    return "\n".join(lines)
                else:
                    lines.append(f"- In `{section_context.section_key}`: {', '.join(teachers) if teachers else 'none found'}")
            else:
                lines.append(
                    f"- Mapped teachers in `{section_context.section_key}`: {', '.join(teachers) if teachers else 'none found'}"
                )
        else:
            grouped = mappings.groupby("section")
            header = "- Teacher mappings by section:" if not ask_teachers else "- Static source mappings by section:"
            if not mappings.empty:
                lines.append(header)
            for section_value, group in grouped:
                derived_section_key = self._subject_section_key(subject_row, str(section_value))
                teachers = _unique_nonempty(
                    [f"{teacher_lookup.get(str(row['teacher_id']), row['teacher_id'])} ({row['teacher_id']})" for _, row in group.iterrows()]
                )
                lines.append(f"- {derived_section_key}: {', '.join(teachers)}")
        return "\n".join(lines)

    def _exact_subject_name_answer(
        self,
        subject_name: str,
        query: str,
        section_key: str | None,
        schedule: ScheduleArtifacts | None = None,
    ) -> str:
        matched_rows = self._matched_subject_rows(query, section_key)
        if matched_rows.empty:
            return f"No subject named `{subject_name}` was found."

        if section_key and len(matched_rows) == 1:
            return self._exact_subject_answer(str(matched_rows.iloc[0]["subject_id"]), query, section_key, schedule)

        teacher_lookup = self.pack.teachers.set_index("teacher_id")["teacher_name"].to_dict()
        ask_teachers = _is_teacher_query(query)
        broad_scope = _wants_broad_scope(query)
        current_schedule_rows = self._current_schedule_subject_rows(
            schedule,
            subject_name=subject_name,
            section_key=section_key,
        )

        lines = [f"Matches for `{subject_name}`:"]
        if ask_teachers and schedule is not None and not current_schedule_rows.empty:
            current_subject_ids = _unique_nonempty(current_schedule_rows["subject_id"].astype(str).tolist())
            current_teachers = _unique_nonempty(
                [
                    f"{row['teacher_name']} ({row['teacher_id']})"
                    for _, row in current_schedule_rows[["teacher_id", "teacher_name"]].drop_duplicates().iterrows()
                ]
            )
            lines.append(
                f"- Current loaded schedule `{schedule.section_key}`: "
                f"{', '.join(current_subject_ids)} -> {', '.join(current_teachers)}"
            )
            if not broad_scope:
                return "\n".join(lines)
        for _, subject in matched_rows.sort_values(["department", "semester", "subject_id"]).iterrows():
            subject_row = subject.to_dict()
            subject_id = str(subject_row["subject_id"])
            lines.append(
                f"- {subject_id} | {subject_row['department']} semester {int(subject_row['semester'])} | {subject_row['type']}"
            )
            mappings = self.pack.teacher_subject_map[
                self.pack.teacher_subject_map["subject_id"].astype(str) == subject_id
            ].copy()
            if section_key:
                context = self._section_context(section_key)
                mappings = mappings[mappings["section"].astype(str) == context.section]
            if mappings.empty:
                lines.append("- No mapped teachers found.")
                continue
            label = "- Sections and mapped teachers:" if ask_teachers else "- Teacher mappings by section:"
            lines.append(label)
            for section_value, group in mappings.groupby("section"):
                derived_section_key = self._subject_section_key(subject_row, str(section_value))
                teachers = _unique_nonempty(
                    [f"{teacher_lookup.get(str(row['teacher_id']), row['teacher_id'])} ({row['teacher_id']})" for _, row in group.iterrows()]
                )
                lines.append(f"- {derived_section_key}: {', '.join(teachers)}")
        return "\n".join(lines)

    def _exact_teacher_answer(
        self,
        teacher_id: str,
        section_key: str | None,
        schedule: ScheduleArtifacts | None = None,
    ) -> str:
        teacher_match = self.pack.teachers[self.pack.teachers["teacher_id"].astype(str) == teacher_id]
        if teacher_match.empty:
            return f"No teacher with id `{teacher_id}` was found."

        teacher_row = teacher_match.iloc[0].to_dict()
        current_schedule_rows = self._current_schedule_teacher_rows(schedule, teacher_id, section_key)
        mappings = self.pack.teacher_subject_map[
            self.pack.teacher_subject_map["teacher_id"].astype(str) == teacher_id
        ].copy()
        subject_lookup = self.pack.subjects.set_index("subject_id").to_dict("index")

        if section_key:
            context = self._section_context(section_key)
            mappings = mappings[mappings["section"].astype(str) == context.section]

        lines = [f"Teacher `{teacher_id}`:"]
        lines.append(f"- Name: {teacher_row['teacher_name']}")
        lines.append(f"- Department: {teacher_row['department']}")
        lines.append(f"- Max hours per day: {int(teacher_row['max_hours_per_day'])}")
        if not current_schedule_rows.empty and schedule is not None:
            current_subjects = self._format_schedule_subject_labels(current_schedule_rows)
            lines.append(f"- Current loaded schedule `{schedule.section_key}`: {', '.join(current_subjects)}")
        elif section_key and schedule is not None and schedule.section_key == section_key:
            lines.append(f"- Current loaded schedule `{schedule.section_key}`: no classes assigned.")

        if section_key and schedule is not None and schedule.section_key == section_key:
            return "\n".join(lines)

        if mappings.empty:
            if section_key:
                lines.append(f"- Mapped subjects in `{section_key}`: none found")
            else:
                lines.append("- Mapped subjects: none found")
            return "\n".join(lines)

        lines.append("- Mapped subjects:")
        for _, mapping in mappings.iterrows():
            subject_id = str(mapping["subject_id"])
            subject_row = subject_lookup.get(subject_id, {})
            derived_section_key = (
                f"{subject_row.get('department', '')}-{int(subject_row.get('semester', 0))}-{str(mapping['section']).strip()}"
                if subject_row else str(mapping["section"])
            )
            lines.append(
                f"- {subject_row.get('subject_name', subject_id)} ({subject_id}) in `{derived_section_key}`"
            )
        return "\n".join(lines)

    def _exact_room_answer(
        self,
        room_id: str,
        section_key: str | None,
        schedule: ScheduleArtifacts | None = None,
    ) -> str:
        room_match = self.pack.rooms[self.pack.rooms["room_id"].astype(str) == room_id]
        if room_match.empty:
            return f"No room with id `{room_id}` was found."

        room_row = room_match.iloc[0].to_dict()
        current_schedule_rows = self._current_schedule_room_rows(schedule, room_id, section_key)
        sample_rows = self.pack.generated_routine_sample[
            self.pack.generated_routine_sample["room_id"].astype(str) == room_id
        ].copy()
        if section_key:
            if sample_rows.empty:
                sample_rows["section_key"] = pd.Series(dtype=str)
            else:
                sample_rows["section_key"] = sample_rows.apply(
                    lambda row: f"{row['department']}-{int(row['semester'])}-{row['section']}",
                    axis=1,
                )
            sample_rows = sample_rows[sample_rows["section_key"].astype(str) == str(section_key)].copy()
        blocked_rows = self.pack.other_routines[
            self.pack.other_routines["room_id"].astype(str) == room_id
        ]

        lines = [f"Room `{room_id}`:"]
        lines.append(f"- Name: {room_row['room_name']}")
        lines.append(f"- Type: {room_row['type']}")
        if not current_schedule_rows.empty and schedule is not None:
            lines.append(f"- Current loaded schedule `{schedule.section_key}` rows: {len(current_schedule_rows)}")
            lines.extend(self._format_room_usage_lines(current_schedule_rows))
        elif section_key and schedule is not None and schedule.section_key == section_key:
            lines.append(f"- Current loaded schedule `{schedule.section_key}` rows: 0")
        if section_key and schedule is not None and schedule.section_key == section_key:
            lines.append(f"- External blocked slots for this room: {len(blocked_rows)}")
            return "\n".join(lines)

        lines.append(f"- Sample routine rows using this room: {len(sample_rows)}")
        lines.append(f"- External blocked slots for this room: {len(blocked_rows)}")
        if not sample_rows.empty:
            lines.append("- Sample usage:")
            lines.extend(self._format_room_usage_lines(sample_rows.head(6), include_section=section_key is None))
        return "\n".join(lines)

    def _normalize_day_name(self, value: Any) -> str:
        text = str(value or "").strip().lower()
        lookup = {
            "monday": "Monday",
            "mon": "Monday",
            "tuesday": "Tuesday",
            "tue": "Tuesday",
            "wednesday": "Wednesday",
            "wed": "Wednesday",
            "thursday": "Thursday",
            "thu": "Thursday",
            "friday": "Friday",
            "fri": "Friday",
            "saturday": "Saturday",
            "sat": "Saturday",
        }
        return lookup.get(text, str(value or "").title())

    def _slot_lookups(self) -> tuple[dict[str, dict[str, Any]], dict[tuple[str, int], dict[str, Any]]]:
        slot_by_id = {
            str(row["slot_id"]): row.to_dict() for _, row in self.pack.timeslots.iterrows()
        }
        slot_by_day_number = {
            (self._normalize_day_name(row["day"]), int(row["slot_number"])): row.to_dict()
            for _, row in self.pack.timeslots.iterrows()
        }
        return slot_by_id, slot_by_day_number

    def _extract_slot_refs(self, query: str) -> list[dict[str, Any]]:
        refs: list[dict[str, Any]] = []
        for match in re.finditer(r"\b(?:MON|TUE|WED|THU|FRI|SAT)_TS\d+\b", query.upper()):
            refs.append({"kind": "slot_id", "slot_id": match.group(0), "position": match.start()})
        day_pattern = re.compile(
            r"(?i)\b(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday)\b\s*(?:slot|period)\s*(\d{1,2})"
        )
        for match in day_pattern.finditer(query):
            refs.append(
                {
                    "kind": "day_slot",
                    "day": self._normalize_day_name(match.group(1)),
                    "slot_number": int(match.group(2)),
                    "position": match.start(),
                }
            )
        refs.sort(key=lambda item: item["position"])
        deduped: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for ref in refs:
            if ref["kind"] == "slot_id":
                key = ("slot_id", str(ref["slot_id"]))
            else:
                key = ("day_slot", f"{ref['day']}:{ref['slot_number']}")
            if key in seen:
                continue
            seen.add(key)
            deduped.append(ref)
        return deduped

    def _resolve_slot_meta(self, ref: dict[str, Any]) -> dict[str, Any] | None:
        slot_by_id, slot_by_day_number = self._slot_lookups()
        if ref["kind"] == "slot_id":
            return slot_by_id.get(str(ref["slot_id"]))
        return slot_by_day_number.get((str(ref["day"]), int(ref["slot_number"])))

    def _match_names(self, query: str, values: list[str]) -> list[str]:
        lowered = query.lower()
        matches: list[str] = []
        for value in sorted({str(item).strip() for item in values if str(item).strip()}, key=len, reverse=True):
            if value.lower() in lowered:
                matches.append(value)
        return matches

    def _resolve_subject_row(self, query: str, section_key: str) -> dict[str, Any] | None:
        context = self._section_context(section_key)
        subject_ids = self._extract_entity_ids(query)["subject_ids"]
        if subject_ids:
            match = context.subject_rows[context.subject_rows["subject_id"].astype(str) == subject_ids[0]]
            if not match.empty:
                return match.iloc[0].to_dict()
        names = self._match_names(query, context.subject_rows["subject_name"].astype(str).tolist())
        if names:
            match = context.subject_rows[context.subject_rows["subject_name"] == names[0]]
            if not match.empty:
                return match.iloc[0].to_dict()
        return None

    def _resolve_teacher_row(
        self,
        query: str,
        section_key: str,
        subject_id: str | None = None,
    ) -> dict[str, Any] | None:
        context = self._section_context(section_key)
        candidate_teachers = context.teacher_rows.copy()
        if subject_id:
            mapped_teacher_ids = context.mapping_rows[
                context.mapping_rows["subject_id"].astype(str) == str(subject_id)
            ]["teacher_id"].astype(str).tolist()
            if mapped_teacher_ids:
                candidate_teachers = candidate_teachers[
                    candidate_teachers["teacher_id"].astype(str).isin(mapped_teacher_ids)
                ].copy()
        if candidate_teachers.empty:
            candidate_teachers = self.pack.teachers.copy()

        teacher_ids = self._extract_entity_ids(query)["teacher_ids"]
        if teacher_ids:
            explicit_match = self.pack.teachers[self.pack.teachers["teacher_id"].astype(str) == teacher_ids[0]]
            if not explicit_match.empty:
                return explicit_match.iloc[0].to_dict()
            match = candidate_teachers[candidate_teachers["teacher_id"].astype(str) == teacher_ids[0]]
            if not match.empty:
                return match.iloc[0].to_dict()
        names = self._match_names(query, candidate_teachers["teacher_name"].astype(str).tolist())
        if names:
            match = candidate_teachers[candidate_teachers["teacher_name"] == names[0]]
            if not match.empty:
                return match.iloc[0].to_dict()
        explicit_names = self._match_names(query, self.pack.teachers["teacher_name"].astype(str).tolist())
        if explicit_names:
            explicit_match = self.pack.teachers[self.pack.teachers["teacher_name"] == explicit_names[0]]
            if not explicit_match.empty:
                return explicit_match.iloc[0].to_dict()
        if subject_id and not candidate_teachers.empty:
            return candidate_teachers.iloc[0].to_dict()
        return None

    def _resolve_room_row(self, query: str, subject_type: str | None = None) -> dict[str, Any] | None:
        candidate_rooms = self.pack.rooms.copy()
        if subject_type:
            wanted_type = "Lab" if str(subject_type).lower() == "lab" else "Classroom"
            typed = candidate_rooms[candidate_rooms["type"].astype(str) == wanted_type].copy()
            if not typed.empty:
                candidate_rooms = typed

        room_ids = self._extract_entity_ids(query)["room_ids"]
        if room_ids:
            match = self.pack.rooms[self.pack.rooms["room_id"].astype(str) == room_ids[0]]
            if not match.empty:
                return match.iloc[0].to_dict()
        names = self._match_names(query, self.pack.rooms["room_name"].astype(str).tolist())
        if names:
            match = self.pack.rooms[self.pack.rooms["room_name"] == names[0]]
            if not match.empty:
                return match.iloc[0].to_dict()
        if not candidate_rooms.empty:
            return candidate_rooms.iloc[0].to_dict()
        return None

    def _sort_schedule_rows(self, schedule_df: pd.DataFrame) -> pd.DataFrame:
        if schedule_df.empty:
            return schedule_df.copy()
        sorted_df = schedule_df.copy()
        sorted_df["day_order"] = sorted_df["day"].map({day: index for index, day in enumerate(DAY_ORDER, start=1)})
        sorted_df = sorted_df.sort_values(["day_order", "slot_number", "subject_name"]).reset_index(drop=True)
        return sorted_df

    def _rebuild_schedule_artifact(
        self,
        schedule: ScheduleArtifacts,
        schedule_df: pd.DataFrame,
        edit_summary: str,
    ) -> ScheduleArtifacts:
        new_run_id = datetime.utcnow().strftime("EDIT%Y%m%d%H%M%S")
        rebuilt_df = self._sort_schedule_rows(schedule_df)
        if not rebuilt_df.empty:
            rebuilt_df = rebuilt_df.copy()
            rebuilt_df["run_id"] = new_run_id
        validation_df = validate_schedule(
            pack=self.pack,
            section_key=schedule.section_key,
            schedule_df=rebuilt_df,
            run_id=new_run_id,
        )
        return ScheduleArtifacts(
            run_id=new_run_id,
            section_key=schedule.section_key,
            section_label=schedule.section_label,
            schedule_df=rebuilt_df,
            validation_df=validation_df,
            constraint_summary=build_constraint_summary(self.pack, schedule.section_key),
            stats={
                **schedule.stats,
                "scheduled_rows": len(rebuilt_df),
                "issues": len(validation_df),
                "last_edit": edit_summary,
            },
        )

    def _ensure_schedule_for_edit(
        self,
        state: dict[str, Any],
    ) -> tuple[ScheduleArtifacts | None, str | None]:
        schedule: ScheduleArtifacts | None = state.get("schedule")
        requested_section_key = state.get("section_key")

        if schedule is None:
            if not requested_section_key:
                return None, "No current schedule is loaded. Mention a section like `CE-1-A`, or generate or upload a schedule before editing it."
            generated = generate_dummy_schedule(self.pack, requested_section_key)
            note = f"No schedule was loaded, so I generated a working schedule for `{requested_section_key}` first."
            return generated, note

        if requested_section_key and requested_section_key != schedule.section_key:
            generated = generate_dummy_schedule(self.pack, requested_section_key)
            note = (
                f"The current schedule belongs to `{schedule.section_key}`, so I switched to a generated working schedule "
                f"for `{requested_section_key}` before applying the edit."
            )
            return generated, note

        return schedule, None

    def _resolve_teacher_rows_for_swap(
        self,
        query: str,
        section_key: str,
    ) -> tuple[dict[str, Any], dict[str, Any]] | None:
        between_match = re.search(r"(?is)\bbetween\b(.+?)\band\b(.+)$", query)
        target_chunks: list[str] = []
        if between_match:
            target_chunks = [between_match.group(1).strip(" :"), between_match.group(2).strip(" .")]

        resolved_rows: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for chunk in target_chunks:
            teacher_row = self._resolve_teacher_row(chunk, section_key)
            if teacher_row is None:
                continue
            teacher_id = str(teacher_row["teacher_id"])
            if teacher_id in seen_ids:
                continue
            seen_ids.add(teacher_id)
            resolved_rows.append(teacher_row)

        if len(resolved_rows) >= 2:
            return resolved_rows[0], resolved_rows[1]

        teacher_ids = self._extract_entity_ids(query)["teacher_ids"]
        if len(teacher_ids) >= 2:
            rows: list[dict[str, Any]] = []
            for teacher_id in teacher_ids[:2]:
                match = self.pack.teachers[self.pack.teachers["teacher_id"].astype(str) == teacher_id]
                if match.empty:
                    return None
                rows.append(match.iloc[0].to_dict())
            return rows[0], rows[1]

        teacher_names = self._match_names(query, self.pack.teachers["teacher_name"].astype(str).tolist())
        if len(teacher_names) >= 2:
            rows = []
            for teacher_name in teacher_names[:2]:
                match = self.pack.teachers[self.pack.teachers["teacher_name"].astype(str) == teacher_name]
                if match.empty:
                    return None
                rows.append(match.iloc[0].to_dict())
            return rows[0], rows[1]

        return None

    def _swap_all_classes_between_teachers(
        self,
        schedule: ScheduleArtifacts,
        first_teacher: dict[str, Any],
        second_teacher: dict[str, Any],
    ) -> tuple[pd.DataFrame, str]:
        first_teacher_id = str(first_teacher["teacher_id"])
        second_teacher_id = str(second_teacher["teacher_id"])
        if first_teacher_id == second_teacher_id:
            raise ValueError("Teacher swap needs two different teachers.")

        updated_df = schedule.schedule_df.copy()
        first_mask = updated_df["teacher_id"].astype(str) == first_teacher_id
        second_mask = updated_df["teacher_id"].astype(str) == second_teacher_id

        first_rows = int(first_mask.sum())
        second_rows = int(second_mask.sum())
        if first_rows == 0 and second_rows == 0:
            raise ValueError(
                f"Neither `{first_teacher['teacher_name']}` nor `{second_teacher['teacher_name']}` has classes in `{schedule.section_key}`."
            )
        if first_rows == 0:
            raise ValueError(f"`{first_teacher['teacher_name']}` has no classes in `{schedule.section_key}` to swap.")
        if second_rows == 0:
            raise ValueError(f"`{second_teacher['teacher_name']}` has no classes in `{schedule.section_key}` to swap.")

        updated_df.loc[first_mask, ["teacher_id", "teacher_name"]] = [second_teacher_id, str(second_teacher["teacher_name"])]
        updated_df.loc[second_mask, ["teacher_id", "teacher_name"]] = [first_teacher_id, str(first_teacher["teacher_name"])]

        first_sessions = updated_df.loc[second_mask, "session_id"].astype(str).nunique()
        second_sessions = updated_df.loc[first_mask, "session_id"].astype(str).nunique()
        summary = (
            f"Swapped all class assignments between `{first_teacher['teacher_name']}` ({first_teacher_id}) "
            f"and `{second_teacher['teacher_name']}` ({second_teacher_id}) in `{schedule.section_key}`. "
            f"Moved {first_rows} row(s) across {second_sessions} session(s) from the first teacher and "
            f"{second_rows} row(s) across {first_sessions} session(s) from the second teacher."
        )
        return updated_df, summary

    def _resolve_target_session_ids(
        self,
        schedule: ScheduleArtifacts,
        text: str,
        allow_multiple: bool = False,
    ) -> list[str]:
        schedule_df = schedule.schedule_df.copy()
        slot_refs = self._extract_slot_refs(text)
        if slot_refs:
            session_ids: list[str] = []
            for ref in slot_refs:
                slot_meta = self._resolve_slot_meta(ref)
                if slot_meta is None:
                    continue
                matches = schedule_df[schedule_df["slot_id"].astype(str) == str(slot_meta["slot_id"])]
                if not matches.empty:
                    session_ids.append(str(matches.iloc[0]["session_id"]))
            return _unique_nonempty(session_ids)

        subject_ids = self._extract_entity_ids(text)["subject_ids"]
        for subject_id in subject_ids:
            matches = schedule_df[schedule_df["subject_id"].astype(str) == subject_id]
            unique_sessions = _unique_nonempty(matches["session_id"].astype(str).tolist())
            if not unique_sessions:
                continue
            if allow_multiple and any(token in text.lower() for token in ["all", "every"]):
                return unique_sessions
            if len(unique_sessions) > 1:
                raise ValueError(f"Multiple sessions matched `{subject_id}`. Please specify day/slot.")
            return unique_sessions

        names = self._match_names(text, schedule_df["subject_name"].astype(str).tolist())
        for name in names:
            matches = schedule_df[schedule_df["subject_name"].astype(str) == name]
            unique_sessions = _unique_nonempty(matches["session_id"].astype(str).tolist())
            if not unique_sessions:
                continue
            if allow_multiple and any(token in text.lower() for token in ["all", "every"]):
                return unique_sessions
            if len(unique_sessions) > 1:
                raise ValueError(f"Multiple sessions matched `{name}`. Please specify day/slot.")
            return unique_sessions

        raise ValueError("Could not identify which class to edit. Mention the subject or day/slot.")

    def _session_frame(self, schedule: ScheduleArtifacts, session_id: str) -> pd.DataFrame:
        frame = schedule.schedule_df[schedule.schedule_df["session_id"].astype(str) == str(session_id)].copy()
        return frame.sort_values(["day_order", "slot_number"]).reset_index(drop=True)

    def _slot_block(self, start_slot_meta: dict[str, Any], duration: int) -> list[dict[str, Any]]:
        day = self._normalize_day_name(start_slot_meta["day"])
        day_slots = self.pack.timeslots[self.pack.timeslots["day"].astype(str) == day].sort_values("slot_number")
        start_number = int(start_slot_meta["slot_number"])
        block = day_slots[
            (day_slots["slot_number"].astype(int) >= start_number)
            & (day_slots["slot_number"].astype(int) < start_number + duration)
        ]
        if len(block) != duration:
            raise ValueError(f"Could not fit a {duration}-slot class starting at {day} slot {start_number}.")
        expected = list(range(start_number, start_number + duration))
        actual = block["slot_number"].astype(int).tolist()
        if actual != expected:
            raise ValueError("Target slots are not consecutive enough for the requested class duration.")
        return block.to_dict("records")

    def _apply_session_to_block(
        self,
        schedule_df: pd.DataFrame,
        session_id: str,
        block: list[dict[str, Any]],
    ) -> pd.DataFrame:
        updated = schedule_df.copy()
        session_rows = updated[updated["session_id"].astype(str) == str(session_id)].sort_values(["day_order", "slot_number"])
        if len(session_rows) != len(block):
            raise ValueError("The target block length does not match the class duration.")
        for (row_index, _row), slot_meta in zip(session_rows.iterrows(), block, strict=False):
            updated.at[row_index, "day"] = self._normalize_day_name(slot_meta["day"])
            updated.at[row_index, "slot_id"] = str(slot_meta["slot_id"])
            updated.at[row_index, "slot_number"] = int(slot_meta["slot_number"])
            updated.at[row_index, "start_time"] = str(slot_meta["start_time"])
            updated.at[row_index, "end_time"] = str(slot_meta["end_time"])
            updated.at[row_index, "day_order"] = DAY_ORDER.index(self._normalize_day_name(slot_meta["day"])) + 1
        return updated

    def _change_room_for_session(
        self,
        schedule_df: pd.DataFrame,
        session_id: str,
        room_row: dict[str, Any],
    ) -> pd.DataFrame:
        updated = schedule_df.copy()
        session_mask = updated["session_id"].astype(str) == str(session_id)
        updated.loc[session_mask, "room_id"] = str(room_row["room_id"])
        updated.loc[session_mask, "room_name"] = str(room_row["room_name"])
        updated.loc[session_mask, "room_type"] = str(room_row["type"])
        return updated

    def _change_teacher_for_session(
        self,
        schedule_df: pd.DataFrame,
        session_id: str,
        teacher_row: dict[str, Any],
    ) -> pd.DataFrame:
        updated = schedule_df.copy()
        session_mask = updated["session_id"].astype(str) == str(session_id)
        updated.loc[session_mask, "teacher_id"] = str(teacher_row["teacher_id"])
        updated.loc[session_mask, "teacher_name"] = str(teacher_row["teacher_name"])
        return updated

    def _build_added_session_rows(
        self,
        schedule: ScheduleArtifacts,
        subject_row: dict[str, Any],
        start_slot_meta: dict[str, Any],
        teacher_row: dict[str, Any],
        room_row: dict[str, Any],
    ) -> pd.DataFrame:
        duration = int(subject_row["duration"])
        block = self._slot_block(start_slot_meta, duration)
        base_id = datetime.utcnow().strftime("CHAT%Y%m%d%H%M%S")
        rows: list[dict[str, Any]] = []
        for index, slot_meta in enumerate(block, start=1):
            rows.append(
                {
                    "entry_id": f"{base_id}-R{index}",
                    "run_id": schedule.run_id,
                    "section_key": schedule.section_key,
                    "department": schedule.schedule_df.iloc[0]["department"],
                    "semester": int(schedule.schedule_df.iloc[0]["semester"]),
                    "section": schedule.schedule_df.iloc[0]["section"],
                    "day": self._normalize_day_name(slot_meta["day"]),
                    "slot_id": str(slot_meta["slot_id"]),
                    "slot_number": int(slot_meta["slot_number"]),
                    "start_time": str(slot_meta["start_time"]),
                    "end_time": str(slot_meta["end_time"]),
                    "subject_id": str(subject_row["subject_id"]),
                    "subject_name": str(subject_row["subject_name"]),
                    "subject_type": str(subject_row["type"]),
                    "teacher_id": str(teacher_row["teacher_id"]),
                    "teacher_name": str(teacher_row["teacher_name"]),
                    "room_id": str(room_row["room_id"]),
                    "room_name": str(room_row["room_name"]),
                    "room_type": str(room_row["type"]),
                    "duration": duration,
                    "session_id": f"{base_id}-S1",
                    "source": "chat edit",
                    "status": "assigned",
                    "day_order": DAY_ORDER.index(self._normalize_day_name(slot_meta["day"])) + 1,
                }
            )
        return pd.DataFrame(rows)

    def _modify_schedule(self, state: dict[str, Any]) -> dict[str, Any]:
        schedule, bootstrap_note = self._ensure_schedule_for_edit(state)
        if schedule is None:
            return {"schedule_error": state.get("schedule_error") or bootstrap_note}

        section_key = schedule.section_key

        query = state["query"]
        lowered = query.lower()

        try:
            if any(token in lowered for token in ["swap", "interchange"]):
                teacher_pair = None
                if any(token in lowered for token in ["all class", "all classes", "every class", "between"]):
                    teacher_pair = self._resolve_teacher_rows_for_swap(query, section_key)
                if teacher_pair is not None:
                    updated_df, summary = self._swap_all_classes_between_teachers(schedule, teacher_pair[0], teacher_pair[1])
                else:
                    slot_refs = self._extract_slot_refs(query)
                    if len(slot_refs) < 2:
                        raise ValueError(
                            "Swap needs either two slot references like `swap Monday slot 1 with Tuesday slot 3`, "
                            "or two teachers like `swap all classes between CE-1-A: T045 and T042`."
                        )
                    first_slot = self._resolve_slot_meta(slot_refs[0])
                    second_slot = self._resolve_slot_meta(slot_refs[1])
                    if first_slot is None or second_slot is None:
                        raise ValueError("One of the swap targets could not be matched to a valid slot.")
                    first_matches = schedule.schedule_df[schedule.schedule_df["slot_id"].astype(str) == str(first_slot["slot_id"])]
                    second_matches = schedule.schedule_df[schedule.schedule_df["slot_id"].astype(str) == str(second_slot["slot_id"])]
                    if first_matches.empty or second_matches.empty:
                        raise ValueError("Both swap targets must already contain a class.")
                    first_session = str(first_matches.iloc[0]["session_id"])
                    second_session = str(second_matches.iloc[0]["session_id"])
                    if first_session == second_session:
                        raise ValueError("Both swap targets point to the same class.")
                    first_frame = self._session_frame(schedule, first_session)
                    second_frame = self._session_frame(schedule, second_session)
                    updated_df = self._apply_session_to_block(
                        schedule.schedule_df,
                        first_session,
                        self._slot_block(second_slot, len(first_frame)),
                    )
                    updated_df = self._apply_session_to_block(
                        updated_df,
                        second_session,
                        self._slot_block(first_slot, len(second_frame)),
                    )
                    summary = (
                        f"Swapped `{first_frame.iloc[0]['subject_name']}` at {first_frame.iloc[0]['day']} slot {first_frame.iloc[0]['slot_number']} "
                        f"with `{second_frame.iloc[0]['subject_name']}` at {second_frame.iloc[0]['day']} slot {second_frame.iloc[0]['slot_number']}."
                    )
            elif any(token in lowered for token in ["remove", "delete", "drop"]):
                session_ids = self._resolve_target_session_ids(schedule, query, allow_multiple=True)
                updated_df = schedule.schedule_df[~schedule.schedule_df["session_id"].astype(str).isin(session_ids)].copy()
                removed_rows = schedule.schedule_df[schedule.schedule_df["session_id"].astype(str).isin(session_ids)]
                removed_subjects = _unique_nonempty(removed_rows["subject_name"].astype(str).tolist())
                summary = f"Removed {len(session_ids)} class session(s): {', '.join(removed_subjects)}."
            elif any(token in lowered for token in ["change room", "replace room"]):
                target_text, _, room_text = query.partition(" to ")
                session_ids = self._resolve_target_session_ids(schedule, target_text)
                room_row = self._resolve_room_row(room_text or query)
                if room_row is None:
                    raise ValueError("Could not identify the target room.")
                updated_df = self._change_room_for_session(schedule.schedule_df, session_ids[0], room_row)
                session_frame = self._session_frame(schedule, session_ids[0])
                summary = f"Changed room for `{session_frame.iloc[0]['subject_name']}` to `{room_row['room_name']}` ({room_row['room_id']})."
            elif any(token in lowered for token in ["change teacher", "replace teacher"]):
                target_text, _, teacher_text = query.partition(" to ")
                session_ids = self._resolve_target_session_ids(schedule, target_text)
                session_frame = self._session_frame(schedule, session_ids[0])
                teacher_row = self._resolve_teacher_row(teacher_text or query, section_key, str(session_frame.iloc[0]["subject_id"]))
                if teacher_row is None:
                    raise ValueError("Could not identify the target teacher.")
                updated_df = self._change_teacher_for_session(schedule.schedule_df, session_ids[0], teacher_row)
                summary = f"Changed teacher for `{session_frame.iloc[0]['subject_name']}` to `{teacher_row['teacher_name']}` ({teacher_row['teacher_id']})."
            elif any(token in lowered for token in ["add class", "add subject", "add session"]) or lowered.startswith("add "):
                subject_row = self._resolve_subject_row(query, section_key)
                if subject_row is None:
                    raise ValueError("Could not identify which subject to add.")
                slot_refs = self._extract_slot_refs(query)
                if not slot_refs:
                    raise ValueError("Add needs a target slot, for example `add S025 on Monday slot 2`.")
                start_slot = self._resolve_slot_meta(slot_refs[-1])
                if start_slot is None:
                    raise ValueError("The target slot could not be matched.")
                teacher_row = self._resolve_teacher_row(query, section_key, str(subject_row["subject_id"]))
                if teacher_row is None:
                    raise ValueError("Could not identify a teacher for the new class.")
                room_row = self._resolve_room_row(query, str(subject_row["type"]))
                if room_row is None:
                    raise ValueError("Could not identify a room for the new class.")
                added_rows = self._build_added_session_rows(schedule, subject_row, start_slot, teacher_row, room_row)
                updated_df = pd.concat([schedule.schedule_df.copy(), added_rows], ignore_index=True)
                summary = (
                    f"Added `{subject_row['subject_name']}` on {start_slot['day']} slot {start_slot['slot_number']} "
                    f"with `{teacher_row['teacher_name']}` in `{room_row['room_name']}`."
                )
            elif any(token in lowered for token in ["move ", "reschedule", "shift "]):
                before_to, separator, after_to = query.partition(" to ")
                slot_refs = self._extract_slot_refs(query)
                if separator and after_to.strip():
                    destination_refs = self._extract_slot_refs(after_to)
                    source_text = before_to
                elif len(slot_refs) >= 2:
                    destination_refs = [slot_refs[-1]]
                    source_text = query[: query.rfind(str(slot_refs[-1].get("slot_id", "")))] if slot_refs[-1]["kind"] == "slot_id" else query
                else:
                    raise ValueError("Move needs a source class and a destination slot.")
                if not destination_refs:
                    raise ValueError("Could not identify the destination slot.")
                destination_slot = self._resolve_slot_meta(destination_refs[0])
                if destination_slot is None:
                    raise ValueError("The destination slot is not valid.")
                session_ids = self._resolve_target_session_ids(schedule, source_text)
                session_frame = self._session_frame(schedule, session_ids[0])
                updated_df = self._apply_session_to_block(
                    schedule.schedule_df,
                    session_ids[0],
                    self._slot_block(destination_slot, len(session_frame)),
                )
                summary = (
                    f"Moved `{session_frame.iloc[0]['subject_name']}` to {destination_slot['day']} "
                    f"slot {destination_slot['slot_number']}."
                )
            else:
                raise ValueError(
                    "Supported chat edits are: move, swap/interchange, add, remove, change room, and change teacher."
                )
        except ValueError as exc:
            return {"schedule_error": str(exc)}

        if bootstrap_note:
            summary = f"{bootstrap_note} {summary}"
        rebuilt = self._rebuild_schedule_artifact(schedule, updated_df, summary)
        return {"schedule": rebuilt, "edit_summary": summary}

    def _generate_schedule(self, state: dict[str, Any]) -> dict[str, Any]:
        current_schedule = state.get("schedule")
        if current_schedule is not None and state["intent"] == "validate_schedule":
            return {"schedule": current_schedule}

        section_key = state.get("section_key")
        if not section_key:
            return {
                "schedule_error": (
                    "Schedule generation needs a section key such as `CSE-1-A`. "
                    "Mention the section in chat, for example `Generate a dummy weekly routine for CSE-1-A`."
                )
            }

        schedule = generate_dummy_schedule(self.pack, section_key)
        return {"schedule": schedule}

    def _validate_schedule(self, state: dict[str, Any]) -> dict[str, Any]:
        schedule: ScheduleArtifacts | None = state.get("schedule")
        if schedule is None:
            return {}
        validation_df = validate_schedule(
            pack=self.pack,
            section_key=schedule.section_key,
            schedule_df=schedule.schedule_df,
            run_id=schedule.run_id,
        )
        refreshed_schedule = ScheduleArtifacts(
            run_id=schedule.run_id,
            section_key=schedule.section_key,
            section_label=schedule.section_label,
            schedule_df=schedule.schedule_df,
            validation_df=validation_df,
            constraint_summary=schedule.constraint_summary,
            stats={**schedule.stats, "issues": len(validation_df)},
        )
        return {"schedule": refreshed_schedule}

    def _constraints_answer(self, context: SectionContext, constraint_summary: dict[str, Any]) -> str:
        facts = constraint_summary["facts"]
        slots_per_day = int(context.timeslot_rows.groupby("day").size().max()) if not context.timeslot_rows.empty else 0
        lines = [f"Constraints for `{context.section_key}`:"]
        lines.append(
            f"- Working window: {len(DAY_ORDER)} days, {slots_per_day} slots per day, "
            f"{facts['timeslot_count']} total slots."
        )
        lines.append(f"- Section size: {context.student_count} students")
        lines.append(f"- Subject load: {facts['subject_count']} subjects and {facts['total_hours_per_week']} teaching hours per week")
        lines.append(f"- Available rooms: {facts['classroom_count']} classrooms and {facts['lab_room_count']} labs")
        lines.append(f"- Other department room blocks: {facts['external_room_blocks']}")
        for rule in constraint_summary["hard_rules"][:5]:
            lines.append(f"- {rule}")
        return "\n".join(lines)

    def _global_constraints_answer(self) -> str:
        slots_per_day = int(self.pack.timeslots.groupby("day").size().max()) if not self.pack.timeslots.empty else 0
        classroom_count = int(self.pack.rooms[self.pack.rooms["type"] == "Classroom"].shape[0])
        lab_count = int(self.pack.rooms[self.pack.rooms["type"] == "Lab"].shape[0])
        lines = ["System-wide scheduling constraints:"]
        lines.append(
            f"- Working window: {len(DAY_ORDER)} days, {slots_per_day} slots per day, {len(self.pack.timeslots)} total slots."
        )
        lines.append(
            f"- Inventory: {len(self.pack.sections)} sections, {len(self.pack.subjects)} subjects, "
            f"{len(self.pack.teachers)} teachers, {classroom_count} classrooms, {lab_count} labs."
        )
        lines.append(f"- External room blocks from other routines: {len(self.pack.other_routines)}")
        for rule in HARD_RULES[:5]:
            lines.append(f"- {rule}")
        return "\n".join(lines)

    def _teachers_subjects_answer(self, context: SectionContext) -> str:
        subject_labels = _unique_nonempty(
            [f"{row['subject_name']} ({row['subject_id']})" for _, row in context.subject_rows.iterrows()]
        )
        teacher_labels = _unique_nonempty(
            [f"{row['teacher_name']} ({row['teacher_id']})" for _, row in context.teacher_rows.iterrows()]
        )
        lines = [f"Relevant teachers and subjects for `{context.section_key}`:"]
        lines.append(f"- Subjects ({len(subject_labels)}): {_short_list(subject_labels, 10)}")
        lines.append(f"- Mapped teachers ({len(teacher_labels)}): {_short_list(teacher_labels, 10)}")
        if not context.mapping_rows.empty:
            lines.append("- Map examples:")
            teacher_by_id = {
                str(row["teacher_id"]): str(row["teacher_name"]) for _, row in context.teacher_rows.iterrows()
            }
            subject_by_id = {
                str(row["subject_id"]): str(row["subject_name"]) for _, row in context.subject_rows.iterrows()
            }
            for _, row in context.mapping_rows.head(6).iterrows():
                lines.append(
                    f"- {subject_by_id.get(str(row['subject_id']), row['subject_id'])} "
                    f"-> {teacher_by_id.get(str(row['teacher_id']), row['teacher_id'])}"
                )
        return "\n".join(lines)

    def _global_teachers_subjects_answer(self, context_rows: list[dict[str, Any]]) -> str:
        subject_labels = _unique_nonempty(
            [f"{row['subject_name']} ({row['subject_id']})" for _, row in self.pack.subjects.iterrows()]
        )
        teacher_labels = _unique_nonempty(
            [f"{row['teacher_name']} ({row['teacher_id']})" for _, row in self.pack.teachers.iterrows()]
        )
        lines = ["System-wide teachers and subjects:"]
        lines.append(f"- Subjects ({len(subject_labels)} total): {_short_list(subject_labels, 12)}")
        lines.append(f"- Teachers ({len(teacher_labels)} total): {_short_list(teacher_labels, 12)}")
        lines.append(f"- Teacher-subject mappings: {len(self.pack.teacher_subject_map)}")
        if context_rows:
            lines.append("- Closest rows:")
            for row in context_rows[:4]:
                lines.append(f"- [{row['table']}/{row['row_id']}] {row['text'][:160]}")
        return "\n".join(lines)

    def _counts_answer(self, query: str, context: SectionContext, schedule: ScheduleArtifacts | None) -> str:
        lowered = query.lower()
        lines = [f"Counts for `{context.section_key}`:"]
        if "subject" in lowered:
            lines.append(f"- Subjects: {len(context.subject_rows)}")
        if "teacher" in lowered or "faculty" in lowered:
            lines.append(f"- Mapped teachers: {len(context.teacher_rows)}")
        if "room" in lowered:
            lines.append(f"- Rooms: {len(context.room_rows)}")
        if "slot" in lowered or "time" in lowered:
            lines.append(f"- Total weekly slots: {len(context.timeslot_rows)}")
        if "mapping" in lowered:
            lines.append(f"- Teacher-subject mappings: {len(context.mapping_rows)}")
        if len(lines) == 1:
            lines.extend(
                [
                    f"- Subjects: {len(context.subject_rows)}",
                    f"- Mapped teachers: {len(context.teacher_rows)}",
                    f"- Total weekly slots: {len(context.timeslot_rows)}",
                ]
            )
        if schedule is not None:
            lines.append(f"- Current schedule rows: {len(schedule.schedule_df)}")
        return "\n".join(lines)

    def _global_counts_answer(self, query: str, schedule: ScheduleArtifacts | None) -> str:
        lowered = query.lower()
        lines = ["System-wide counts:"]
        if "section" in lowered:
            lines.append(f"- Sections: {len(self.pack.sections)}")
        if "subject" in lowered:
            lines.append(f"- Subjects: {len(self.pack.subjects)}")
        if "teacher" in lowered or "faculty" in lowered:
            lines.append(f"- Teachers: {len(self.pack.teachers)}")
        if "room" in lowered:
            lines.append(f"- Rooms: {len(self.pack.rooms)}")
        if "slot" in lowered or "time" in lowered:
            lines.append(f"- Weekly slots: {len(self.pack.timeslots)}")
        if "mapping" in lowered:
            lines.append(f"- Teacher-subject mappings: {len(self.pack.teacher_subject_map)}")
        if len(lines) == 1:
            lines.extend(
                [
                    f"- Sections: {len(self.pack.sections)}",
                    f"- Subjects: {len(self.pack.subjects)}",
                    f"- Teachers: {len(self.pack.teachers)}",
                    f"- Rooms: {len(self.pack.rooms)}",
                    f"- Teacher-subject mappings: {len(self.pack.teacher_subject_map)}",
                ]
            )
        if schedule is not None:
            lines.append(f"- Current schedule rows: {len(schedule.schedule_df)}")
            lines.append(f"- Current schedule section: {schedule.section_key}")
        return "\n".join(lines)

    def _schedule_answer(self, schedule: ScheduleArtifacts | None) -> str:
        if schedule is None:
            return "No current schedule is loaded."
        day_counts = schedule.schedule_df["day"].value_counts().to_dict()
        subject_counts = schedule.schedule_df["subject_name"].value_counts().to_dict()
        teacher_names = _unique_nonempty(schedule.schedule_df["teacher_name"].astype(str).tolist())
        lines = [f"Schedule summary for `{schedule.section_key}`:"]
        lines.append(f"- Run ID: `{schedule.run_id}`")
        lines.append(f"- Scheduled rows: {len(schedule.schedule_df)}")
        lines.append("- Daily load: " + ", ".join(f"{day} {day_counts[day]}" for day in DAY_ORDER if day in day_counts))
        lines.append("- Subject coverage: " + ", ".join(f"{subject} {count}" for subject, count in subject_counts.items()))
        lines.append(f"- Teachers used: {_short_list(teacher_names, 10)}")
        if schedule.validation_df.empty:
            lines.append("- Validation: no issues found.")
        else:
            lines.append(f"- Validation issues: {len(schedule.validation_df)}")
        return "\n".join(lines)

    def _validation_answer(self, schedule: ScheduleArtifacts | None) -> str:
        if schedule is None:
            return "No current schedule is loaded, so there is nothing to validate."
        if schedule.validation_df.empty:
            return (
                f"Validation summary for `{schedule.section_key}`:\n"
                f"- Rows checked: {len(schedule.schedule_df)}\n"
                "- Result: no issues found."
            )
        severity_counts = schedule.validation_df["severity"].value_counts().to_dict()
        lines = [f"Validation summary for `{schedule.section_key}`:"]
        lines.append(f"- Rows checked: {len(schedule.schedule_df)}")
        lines.append(f"- Total issues: {len(schedule.validation_df)}")
        lines.append(f"- Severity split: {severity_counts}")
        lines.append("- Top issues:")
        for _, row in schedule.validation_df.head(5).iterrows():
                    lines.append(f"- {row['issue_type']}: {row['description']}")
        return "\n".join(lines)

    def _section_day_schedule_answer(
        self,
        context: SectionContext,
        schedule: ScheduleArtifacts | None,
        query: str,
    ) -> str:
        requested_days = _extract_days(query)
        if not requested_days:
            return self._generic_answer(context, schedule, [])

        slot_lookup = self.pack.timeslots.set_index("slot_id").to_dict("index")
        use_current_schedule = schedule is not None and schedule.section_key == context.section_key
        if use_current_schedule:
            source_name = "current schedule"
            source_df = schedule.schedule_df.copy()
        else:
            source_name = "sample CSV rows"
            source_df = context.sample_schedule_rows.copy()
            if not source_df.empty:
                source_df["slot_number"] = source_df["slot_id"].map(
                    {str(slot_id): int(meta["slot_number"]) for slot_id, meta in slot_lookup.items()}
                )
                source_df["start_time"] = source_df["slot_id"].map(
                    {str(slot_id): str(meta["start_time"]) for slot_id, meta in slot_lookup.items()}
                )
                source_df["end_time"] = source_df["slot_id"].map(
                    {str(slot_id): str(meta["end_time"]) for slot_id, meta in slot_lookup.items()}
                )
                room_lookup = self.pack.rooms.set_index("room_id")["room_name"].to_dict()
                if "room_name" not in source_df.columns:
                    source_df["room_name"] = source_df["room_id"].map(room_lookup).fillna(source_df["room_id"])

        lines = [f"Classes for `{context.section_key}`:"]
        lines.append(f"- Source: {source_name}")
        if source_df.empty:
            lines.append("- No schedule rows are available for this section yet.")
            return "\n".join(lines)

        for day in requested_days:
            day_rows = source_df[source_df["day"].astype(str).str.lower() == day.lower()].copy()
            if day_rows.empty:
                available_days = _unique_nonempty(source_df["day"].astype(str).tolist())
                lines.append(f"- {day}: no classes found.")
                if available_days:
                    lines.append(f"- Available days in {source_name}: {', '.join(available_days)}")
                continue

            if "slot_number" in day_rows.columns:
                day_rows["slot_number"] = pd.to_numeric(day_rows["slot_number"], errors="coerce")
                day_rows = day_rows.sort_values(["slot_number", "slot_id", "subject_name"])
            elif "slot_id" in day_rows.columns:
                day_rows = day_rows.sort_values(["slot_id", "subject_name"])

            lines.append(f"- {day}:")
            for _, row in day_rows.iterrows():
                slot_number = row.get("slot_number")
                slot_label = f"slot {int(slot_number)}" if pd.notna(slot_number) else str(row.get("slot_id", "slot"))
                time_bits = []
                if str(row.get("start_time") or "").strip():
                    time_bits.append(str(row["start_time"]))
                if str(row.get("end_time") or "").strip():
                    time_bits.append(str(row["end_time"]))
                time_label = f" ({'-'.join(time_bits)})" if time_bits else ""
                room_name = str(row.get("room_name") or row.get("room_id") or "")
                lines.append(
                    f"- {slot_label}{time_label}: {row['subject_name']} | {row['teacher_name']} | {room_name}"
                )
        return "\n".join(lines)

    def _generic_answer(
        self,
        context: SectionContext,
        schedule: ScheduleArtifacts | None,
        context_rows: list[dict[str, Any]],
    ) -> str:
        sample_count = len(context.sample_schedule_rows)
        lines = [f"Overview for `{context.section_key}`:"]
        lines.append(f"- Department and semester: {context.department}, semester {context.semester}")
        lines.append(f"- Section size: {context.student_count}")
        lines.append(f"- Subject count: {len(context.subject_rows)}")
        lines.append(f"- Mapped teacher count: {len(context.teacher_rows)}")
        lines.append(f"- Sample schedule rows in the CSV pack: {sample_count}")
        if schedule is not None:
            lines.append(f"- Current schedule rows: {len(schedule.schedule_df)}")
            lines.append(f"- Current validation issues: {len(schedule.validation_df)}")
        if context_rows:
            lines.append("- Closest rows:")
            for row in context_rows[:4]:
                lines.append(f"- [{row['table']}/{row['row_id']}] {row['text'][:160]}")
        return "\n".join(lines)

    def _global_generic_answer(
        self,
        schedule: ScheduleArtifacts | None,
        context_rows: list[dict[str, Any]],
    ) -> str:
        lines = ["System overview:"]
        lines.append(f"- Sections: {len(self.pack.sections)}")
        lines.append(f"- Subjects: {len(self.pack.subjects)}")
        lines.append(f"- Teachers: {len(self.pack.teachers)}")
        lines.append(f"- Rooms: {len(self.pack.rooms)}")
        lines.append(f"- Weekly slots: {len(self.pack.timeslots)}")
        lines.append(f"- Teacher-subject mappings: {len(self.pack.teacher_subject_map)}")
        lines.append(f"- Sample schedule rows: {len(self.pack.generated_routine_sample)}")
        lines.append(f"- Validation sample rows: {len(self.pack.validation_report)}")
        if schedule is not None:
            lines.append(f"- Current schedule section: {schedule.section_key}")
            lines.append(f"- Current schedule rows: {len(schedule.schedule_df)}")
            lines.append(f"- Current validation issues: {len(schedule.validation_df)}")
        if context_rows:
            lines.append("- Closest rows:")
            for row in context_rows[:4]:
                lines.append(f"- [{row['table']}/{row['row_id']}] {row['text'][:160]}")
        return "\n".join(lines)

    def _build_grounded_answer(
        self,
        state: dict[str, Any],
        constraint_summary: dict[str, Any] | None,
    ) -> str:
        query = state["query"]
        lowered = query.lower()
        section_key = state.get("section_key")
        schedule: ScheduleArtifacts | None = state.get("schedule")
        context_rows = state.get("context_rows", [])
        intent = state["intent"]
        entity_ids = self._extract_entity_ids(query)
        requested_days = _extract_days(query)
        matched_subject_name = self._matched_subject_name(query, section_key)

        if state.get("schedule_error"):
            return str(state["schedule_error"])

        if intent == "edit_schedule":
            if schedule is None:
                return "No current schedule is loaded."
            lines = [str(state.get("edit_summary") or "Schedule updated.")]
            lines.append(f"- Current section: `{schedule.section_key}`")
            lines.append(f"- Total schedule rows: {len(schedule.schedule_df)}")
            if schedule.validation_df.empty:
                lines.append("- Validation after edit: no issues found.")
            else:
                lines.append(f"- Validation after edit: {len(schedule.validation_df)} issue(s).")
                for _, row in schedule.validation_df.head(4).iterrows():
                    lines.append(f"- {row['issue_type']}: {row['description']}")
            return "\n".join(lines)

        if intent == "generate_schedule":
            return self._schedule_answer(schedule)
        if intent == "validate_schedule":
            return self._validation_answer(schedule)
        if schedule is not None and any(
            phrase in lowered for phrase in ["current schedule", "current routine", "current timetable"]
        ):
            return self._schedule_answer(schedule)

        if entity_ids["subject_ids"]:
            return self._exact_subject_answer(entity_ids["subject_ids"][0], query, section_key, schedule)
        if matched_subject_name:
            return self._exact_subject_name_answer(matched_subject_name, query, section_key, schedule)
        if entity_ids["teacher_ids"]:
            return self._exact_teacher_answer(entity_ids["teacher_ids"][0], section_key, schedule)
        if entity_ids["room_ids"]:
            return self._exact_room_answer(entity_ids["room_ids"][0], section_key, schedule)

        if section_key:
            context = self._section_context(section_key)
            if requested_days and any(
                token in lowered
                for token in ["class", "classes", "schedule", "routine", "timetable", "subject", "subjects"]
            ):
                return self._section_day_schedule_answer(context, schedule, query)
            if intent == "constraints" or any(
                token in lowered for token in ["constraint", "rule", "availability", "preference"]
            ):
                return self._constraints_answer(context, constraint_summary or build_constraint_summary(self.pack, section_key))
            if (
                ("teacher" in lowered or "faculty" in lowered)
                and ("subject" in lowered or "course" in lowered)
            ) or any(
                phrase in lowered for phrase in ["mapped teacher", "mapped subject", "relevant teacher", "relevant subject"]
            ):
                return self._teachers_subjects_answer(context)
            if any(token in lowered for token in ["how many", "count", "number of"]):
                return self._counts_answer(query, context, schedule)
            return self._generic_answer(context, schedule, context_rows)

        if intent == "constraints" or any(
            token in lowered for token in ["constraint", "rule", "availability", "preference"]
        ):
            return self._global_constraints_answer()
        if (
            ("teacher" in lowered or "faculty" in lowered)
            and ("subject" in lowered or "course" in lowered)
        ) or any(
            phrase in lowered for phrase in ["mapped teacher", "mapped subject", "relevant teacher", "relevant subject"]
        ):
            return self._global_teachers_subjects_answer(context_rows)
        if any(token in lowered for token in ["how many", "count", "number of"]):
            return self._global_counts_answer(query, schedule)
        return self._global_generic_answer(schedule, context_rows)

    def _compose_response(self, state: dict[str, Any]) -> dict[str, Any]:
        schedule: ScheduleArtifacts | None = state.get("schedule")
        summary_section_key = state.get("section_key") or (schedule.section_key if schedule is not None else None)
        constraint_summary = build_constraint_summary(self.pack, summary_section_key) if summary_section_key else None
        grounded_answer = self._build_grounded_answer(state, constraint_summary)
        response = self.responder.respond(
            query=state["query"],
            intent=state["intent"],
            grounded_answer=grounded_answer,
        )
        return {"constraint_summary": constraint_summary, "response": response}

    def _route_after_retrieval(self, state: dict[str, Any]) -> str:
        if state["intent"] == "edit_schedule":
            return "modify_schedule"
        if state["intent"] in {"generate_schedule", "validate_schedule"}:
            return "generate_schedule"
        return "compose_response"

    def _route_after_modify(self, state: dict[str, Any]) -> str:
        if state.get("schedule_error"):
            return "compose_response"
        if state.get("schedule") is not None:
            return "validate_schedule"
        return "compose_response"

    def _route_after_schedule(self, state: dict[str, Any]) -> str:
        if state.get("schedule_error"):
            return "compose_response"
        if state["intent"] in {"generate_schedule", "validate_schedule"} and state.get("schedule") is not None:
            return "validate_schedule"
        return "compose_response"

    def invoke(
        self,
        query: str,
        section_key: str | None = None,
        schedule: ScheduleArtifacts | None = None,
    ) -> dict[str, Any]:
        initial_state = {
            "query": query,
            "section_key": section_key,
            "schedule": schedule,
        }
        return self.graph.invoke(initial_state)
