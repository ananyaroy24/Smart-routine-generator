from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import pandas as pd

from data_loader import DAY_ORDER, CSVPack, SectionContext, build_section_context, build_section_key


@dataclass
class ScheduleArtifacts:
    run_id: str
    section_key: str
    section_label: str
    schedule_df: pd.DataFrame
    validation_df: pd.DataFrame
    constraint_summary: dict[str, Any]
    stats: dict[str, Any]


def _safe_int(value: Any, default: int = 0) -> int:
    if value is None or value == "":
        return default
    try:
        return int(value)
    except Exception:
        try:
            return int(float(value))
        except Exception:
            return default


def _normalize_day_name(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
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
    return lookup.get(text.lower(), text.title())


def _slug_token(value: Any, prefix: str) -> str:
    text = re.sub(r"[^a-z0-9]+", "_", str(value or "").strip().lower()).strip("_")
    return f"{prefix}_{text or 'value'}"


def build_constraint_summary(pack: CSVPack, section_key: str) -> dict[str, Any]:
    context = build_section_context(pack, section_key)
    total_hours = int(context.subject_rows["hours_per_week"].sum()) if not context.subject_rows.empty else 0
    lab_subjects = context.subject_rows[context.subject_rows["type"].astype(str).str.lower() == "lab"]
    classroom_count = int(context.room_rows[context.room_rows["type"] == "Classroom"].shape[0])
    lab_room_count = int(context.room_rows[context.room_rows["type"] == "Lab"].shape[0])
    hard_rules = [
        "A teacher cannot be assigned to two classes in the same slot.",
        "A room cannot host more than one class in the same slot.",
        "A section cannot have overlapping classes.",
        "Lab subjects must occupy consecutive slots matching their duration.",
        "Room blocks from other_routines.csv are unavailable.",
        "Teacher daily load cannot exceed max_hours_per_day.",
    ]
    soft_rules = [
        "Spread the same subject across the week before repeating it on one day.",
        "Place multi-slot labs before theory where possible.",
        "Prefer keeping the day load balanced.",
    ]
    return {
        "section": {
            "section_key": context.section_key,
            "department": context.department,
            "semester": context.semester,
            "section": context.section,
            "student_count": context.student_count,
        },
        "facts": {
            "subject_count": len(context.subject_rows),
            "teacher_count": len(context.teacher_rows),
            "total_hours_per_week": total_hours,
            "lab_subject_count": len(lab_subjects),
            "classroom_count": classroom_count,
            "lab_room_count": lab_room_count,
            "timeslot_count": len(context.timeslot_rows),
            "external_room_blocks": len(context.external_room_blocks),
        },
        "hard_rules": hard_rules,
        "soft_rules": soft_rules,
        "sample_schedule_rows": context.sample_schedule_rows.head(12).to_dict("records"),
        "sample_validation_rows": pack.validation_report.head(12).to_dict("records"),
    }


def _build_slot_lookup(context: SectionContext) -> tuple[dict[str, dict[str, Any]], dict[tuple[str, int], dict[str, Any]]]:
    slot_id_lookup = {
        str(row["slot_id"]).strip(): row.to_dict() for _, row in context.timeslot_rows.iterrows()
    }
    slot_key_lookup = {
        (_normalize_day_name(row["day"]), _safe_int(row["slot_number"], 0)): row.to_dict()
        for _, row in context.timeslot_rows.iterrows()
    }
    return slot_id_lookup, slot_key_lookup


def _normalize_schedule_columns(frame: pd.DataFrame) -> pd.DataFrame:
    aliases = {
        "day_name": "day",
        "weekday": "day",
        "timeslot": "slot_id",
        "time_slot": "slot_id",
        "slot": "slot_id",
        "period": "slot_number",
        "room": "room_id",
        "classroom": "room_id",
        "teacher": "teacher_name",
        "faculty": "teacher_name",
        "subject": "subject_name",
        "course": "subject_name",
        "type": "subject_type",
        "hours": "duration",
    }
    rename_map: dict[str, str] = {}
    for column in frame.columns:
        normalized = re.sub(r"[^a-z0-9]+", "_", str(column).strip().lower()).strip("_")
        rename_map[column] = aliases.get(normalized, normalized)
    return frame.rename(columns=rename_map)


def _resolve_schedule_section_key(
    pack: CSVPack,
    frame: pd.DataFrame,
    fallback_section_key: str | None = None,
) -> str:
    normalized = _normalize_schedule_columns(frame)
    section_keys: set[str] = set()

    if "section_key" in normalized.columns:
        section_keys.update(
            {
                str(value).strip()
                for value in normalized["section_key"].tolist()
                if str(value or "").strip()
            }
        )

    if not section_keys and {"department", "semester", "section"}.issubset(normalized.columns):
        for _, row in normalized.iterrows():
            department = str(row.get("department") or "").strip()
            semester = row.get("semester")
            section = str(row.get("section") or "").strip()
            if department and section and semester not in {None, ""}:
                section_keys.add(build_section_key(department, semester, section))

    if len(section_keys) > 1:
        raise ValueError(
            "The uploaded schedule contains multiple section identifiers. Upload one section per file."
        )

    resolved = next(iter(section_keys), fallback_section_key)
    if not resolved:
        raise ValueError(
            "Could not determine the section for the uploaded schedule. "
            "Include `section_key` or `department` + `semester` + `section`, or choose a schedule section in Tools."
        )

    resolved = str(resolved).strip()
    known_sections = set(pack.sections["section_key"].astype(str).tolist())
    if resolved not in known_sections:
        raise ValueError(f"Unknown section key in uploaded schedule: {resolved}")
    return resolved


def _prepare_schedule_frame(
    pack: CSVPack,
    context: SectionContext,
    frame: pd.DataFrame,
    run_id: str,
    source_name: str,
) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame()

    normalized = _normalize_schedule_columns(frame).copy()
    normalized = normalized.where(pd.notna(normalized), None)
    slot_id_lookup, slot_key_lookup = _build_slot_lookup(context)
    subjects_by_id = {
        str(row["subject_id"]): row.to_dict() for _, row in context.subject_rows.iterrows()
    }
    subjects_by_name = {
        str(row["subject_name"]).strip().lower(): row.to_dict() for _, row in context.subject_rows.iterrows()
    }
    teachers_by_id = {
        str(row["teacher_id"]): row.to_dict() for _, row in pack.teachers.iterrows()
    }
    teachers_by_name = {
        str(row["teacher_name"]).strip().lower(): row.to_dict() for _, row in pack.teachers.iterrows()
    }
    rooms_by_id = {
        str(row["room_id"]): row.to_dict() for _, row in pack.rooms.iterrows()
    }
    rooms_by_name = {
        str(row["room_name"]).strip().lower(): row.to_dict() for _, row in pack.rooms.iterrows()
    }

    prepared_rows: list[dict[str, Any]] = []
    for row_number, (_, raw_row) in enumerate(normalized.iterrows(), start=1):
        row = raw_row.to_dict()
        day = _normalize_day_name(row.get("day"))
        slot_id = str(row.get("slot_id") or "").strip()
        slot_number = _safe_int(row.get("slot_number"), 0)

        slot_meta = slot_id_lookup.get(slot_id)
        if slot_meta is None and day and slot_number:
            slot_meta = slot_key_lookup.get((day, slot_number))
        if slot_meta is None:
            raise ValueError(
                f"Row {row_number} could not be matched to a valid slot. Provide `slot_id` or `day` + `slot_number`."
            )

        subject_info = None
        subject_id = str(row.get("subject_id") or "").strip()
        subject_name = str(row.get("subject_name") or "").strip()
        if subject_id:
            subject_info = subjects_by_id.get(subject_id)
        if subject_info is None and subject_name:
            subject_info = subjects_by_name.get(subject_name.lower())

        teacher_info = None
        teacher_id = str(row.get("teacher_id") or "").strip()
        teacher_name = str(row.get("teacher_name") or "").strip()
        if teacher_id:
            teacher_info = teachers_by_id.get(teacher_id)
        if teacher_info is None and teacher_name:
            teacher_info = teachers_by_name.get(teacher_name.lower())

        room_info = None
        room_id = str(row.get("room_id") or "").strip()
        room_name = str(row.get("room_name") or "").strip()
        if room_id:
            room_info = rooms_by_id.get(room_id)
        if room_info is None and room_name:
            room_info = rooms_by_name.get(room_name.lower())

        prepared_rows.append(
            {
                "entry_id": str(row.get("entry_id") or f"{run_id}-R{row_number}"),
                "run_id": str(row.get("run_id") or run_id),
                "section_key": context.section_key,
                "department": str(row.get("department") or context.department),
                "semester": _safe_int(row.get("semester"), context.semester),
                "section": str(row.get("section") or context.section),
                "day": _normalize_day_name(slot_meta["day"]),
                "slot_id": str(slot_meta["slot_id"]),
                "slot_number": _safe_int(slot_meta["slot_number"], 0),
                "start_time": str(row.get("start_time") or slot_meta["start_time"]),
                "end_time": str(row.get("end_time") or slot_meta["end_time"]),
                "subject_id": subject_id or (subject_info or {}).get("subject_id") or _slug_token(subject_name or row_number, "subject"),
                "subject_name": subject_name or (subject_info or {}).get("subject_name") or f"Custom Subject {row_number}",
                "subject_type": str(row.get("subject_type") or (subject_info or {}).get("type") or "Theory"),
                "teacher_id": teacher_id or (teacher_info or {}).get("teacher_id") or _slug_token(teacher_name or row_number, "teacher"),
                "teacher_name": teacher_name or (teacher_info or {}).get("teacher_name") or f"Custom Teacher {row_number}",
                "room_id": room_id or (room_info or {}).get("room_id") or _slug_token(room_name or row_number, "room"),
                "room_name": room_name or (room_info or {}).get("room_name") or f"Custom Room {row_number}",
                "room_type": str(row.get("room_type") or (room_info or {}).get("type") or "Classroom"),
                "duration": _safe_int(row.get("duration"), _safe_int((subject_info or {}).get("duration"), 1)),
                "session_id": str(row.get("session_id") or f"{run_id}-S{row_number}"),
                "source": source_name,
                "status": str(row.get("status") or "assigned"),
            }
        )

    schedule_df = pd.DataFrame(prepared_rows)
    schedule_df["day_order"] = schedule_df["day"].map({day: index for index, day in enumerate(DAY_ORDER, start=1)})
    schedule_df = schedule_df.sort_values(["day_order", "slot_number", "subject_name"]).reset_index(drop=True)
    return schedule_df


def _choose_room_candidates(context: SectionContext, subject_type: str) -> list[dict[str, Any]]:
    wanted_type = "Lab" if str(subject_type).lower() == "lab" else "Classroom"
    matching = context.room_rows[context.room_rows["type"] == wanted_type]
    if matching.empty:
        matching = context.room_rows
    return matching.to_dict("records")


def _build_requests(context: SectionContext) -> list[dict[str, Any]]:
    teacher_lookup = {
        str(row["teacher_id"]): row.to_dict() for _, row in context.teacher_rows.iterrows()
    }
    fallback_teachers = context.teacher_rows.to_dict("records")
    requests: list[dict[str, Any]] = []

    for _, subject in context.subject_rows.iterrows():
        mappings = context.mapping_rows[context.mapping_rows["subject_id"] == subject["subject_id"]]
        teacher_candidates = [
            teacher_lookup[str(row["teacher_id"])]
            for _, row in mappings.iterrows()
            if str(row["teacher_id"]) in teacher_lookup
        ]
        if not teacher_candidates and fallback_teachers:
            teacher_candidates = fallback_teachers

        duration = max(1, _safe_int(subject.get("duration"), 1))
        sessions_needed = max(1, math.ceil(_safe_int(subject.get("hours_per_week"), duration) / duration))
        teacher_count = len(teacher_candidates) or 1

        for session_index in range(sessions_needed):
            teacher = teacher_candidates[session_index % teacher_count] if teacher_candidates else {}
            requests.append(
                {
                    "subject": subject.to_dict(),
                    "teacher": teacher,
                    "duration": duration,
                    "session_index": session_index + 1,
                }
            )

    requests.sort(
        key=lambda item: (
            -item["duration"],
            str(item["subject"].get("type")).lower() != "lab",
            -_safe_int(item["subject"].get("hours_per_week"), 0),
            str(item["subject"].get("subject_id")),
        )
    )
    return requests


def _block_is_consecutive(block_rows: list[dict[str, Any]]) -> bool:
    numbers = [_safe_int(row["slot_number"], 0) for row in block_rows]
    return numbers == list(range(numbers[0], numbers[0] + len(numbers)))


def generate_dummy_schedule(pack: CSVPack, section_key: str) -> ScheduleArtifacts:
    context = build_section_context(pack, section_key)
    slot_groups = {
        day: group.sort_values("slot_number").to_dict("records")
        for day, group in context.timeslot_rows.groupby("day")
    }
    room_blocks = {
        (str(row["day"]), str(row["slot_id"]), str(row["room_id"]))
        for _, row in context.external_room_blocks.iterrows()
    }
    requests = _build_requests(context)
    run_id = datetime.utcnow().strftime("RUN%Y%m%d%H%M%S")

    section_usage: set[tuple[str, str]] = set()
    teacher_usage: set[tuple[str, str, str]] = set()
    room_usage: set[tuple[str, str, str]] = set()
    teacher_daily_hours: dict[tuple[str, str], int] = defaultdict(int)
    subject_day_counts: dict[tuple[str, str], int] = defaultdict(int)
    schedule_rows: list[dict[str, Any]] = []
    unscheduled: list[dict[str, Any]] = []

    for request_index, request in enumerate(requests, start=1):
        subject = request["subject"]
        teacher = request["teacher"]
        duration = request["duration"]
        teacher_id = str(teacher.get("teacher_id") or _slug_token(request_index, "teacher"))
        teacher_name = str(teacher.get("teacher_name") or "Unassigned Teacher")
        teacher_limit = _safe_int(teacher.get("max_hours_per_day"), 8)
        room_candidates = _choose_room_candidates(context, str(subject.get("type")))

        candidates: list[tuple[float, str, list[dict[str, Any]], dict[str, Any]]] = []
        for day in DAY_ORDER:
            day_slots = slot_groups.get(day, [])
            if not day_slots:
                continue
            for start_index in range(0, len(day_slots) - duration + 1):
                slot_block = day_slots[start_index : start_index + duration]
                if not _block_is_consecutive(slot_block):
                    continue
                slot_ids = [str(slot["slot_id"]) for slot in slot_block]
                if any((day, slot_id) in section_usage for slot_id in slot_ids):
                    continue
                if any((teacher_id, day, slot_id) in teacher_usage for slot_id in slot_ids):
                    continue
                if teacher_daily_hours[(teacher_id, day)] + duration > teacher_limit:
                    continue

                chosen_room = None
                for room in room_candidates:
                    room_id = str(room["room_id"])
                    if any((day, slot_id, room_id) in room_usage for slot_id in slot_ids):
                        continue
                    if any((day, slot_id, room_id) in room_blocks for slot_id in slot_ids):
                        continue
                    chosen_room = room
                    break

                if chosen_room is None:
                    continue

                score = 10.0
                score -= start_index * 0.15
                score -= subject_day_counts[(str(subject["subject_id"]), day)] * 3.0
                score -= teacher_daily_hours[(teacher_id, day)] * 0.5
                if str(subject.get("type")).lower() == "lab":
                    score += 2.0
                candidates.append((score, day, slot_block, chosen_room))

        if not candidates:
            unscheduled.append(
                {
                    "subject_name": subject["subject_name"],
                    "teacher_name": teacher_name,
                    "reason": "No feasible day-slot-room combination satisfied the current rules.",
                }
            )
            continue

        candidates.sort(key=lambda item: (-item[0], DAY_ORDER.index(item[1]), item[2][0]["slot_number"]))
        _, day, slot_block, room = candidates[0]
        session_id = f"{run_id}-S{request_index}"

        for slot in slot_block:
            slot_id = str(slot["slot_id"])
            section_usage.add((day, slot_id))
            teacher_usage.add((teacher_id, day, slot_id))
            room_usage.add((day, slot_id, str(room["room_id"])))
            teacher_daily_hours[(teacher_id, day)] += 1

            schedule_rows.append(
                {
                    "entry_id": f"{run_id}-R{len(schedule_rows) + 1}",
                    "run_id": run_id,
                    "section_key": context.section_key,
                    "department": context.department,
                    "semester": context.semester,
                    "section": context.section,
                    "day": day,
                    "slot_id": slot_id,
                    "slot_number": _safe_int(slot["slot_number"], 0),
                    "start_time": slot["start_time"],
                    "end_time": slot["end_time"],
                    "subject_id": subject["subject_id"],
                    "subject_name": subject["subject_name"],
                    "subject_type": subject["type"],
                    "teacher_id": teacher_id,
                    "teacher_name": teacher_name,
                    "room_id": room["room_id"],
                    "room_name": room["room_name"],
                    "room_type": room["type"],
                    "duration": duration,
                    "session_id": session_id,
                    "source": "generated",
                    "status": "assigned",
                }
            )

        subject_day_counts[(str(subject["subject_id"]), day)] += 1

    schedule_df = pd.DataFrame(schedule_rows)
    if not schedule_df.empty:
        schedule_df["day_order"] = schedule_df["day"].map({day: index for index, day in enumerate(DAY_ORDER, start=1)})
        schedule_df = schedule_df.sort_values(["day_order", "slot_number", "subject_name"]).reset_index(drop=True)

    constraint_summary = build_constraint_summary(pack, section_key)
    validation_df = validate_schedule(
        pack=pack,
        section_key=section_key,
        schedule_df=schedule_df,
        run_id=run_id,
        unscheduled=unscheduled,
    )
    return ScheduleArtifacts(
        run_id=run_id,
        section_key=section_key,
        section_label=context.label,
        schedule_df=schedule_df,
        validation_df=validation_df,
        constraint_summary=constraint_summary,
        stats={
            "requested_sessions": len(requests),
            "scheduled_rows": len(schedule_df),
            "issues": len(validation_df),
            "unscheduled_requests": len(unscheduled),
        },
    )


def validate_schedule(
    pack: CSVPack,
    section_key: str,
    schedule_df: pd.DataFrame,
    run_id: str = "RUN",
    unscheduled: list[dict[str, Any]] | None = None,
) -> pd.DataFrame:
    context = build_section_context(pack, section_key)
    issues: list[dict[str, Any]] = []
    unscheduled = unscheduled or []
    if schedule_df.empty:
        for missing in unscheduled:
            issues.append(
                {
                    "validation_id": f"V{len(issues) + 1}",
                    "run_id": run_id,
                    "issue_type": "unscheduled_session",
                    "severity": "high",
                    "entity_1": f"subject:{missing['subject_name']}",
                    "entity_2": f"teacher:{missing['teacher_name']}",
                    "day": "",
                    "slot_id": "",
                    "description": missing["reason"],
                    "suggested_fix": "Add capacity or move blocking assignments.",
                    "resolved": False,
                }
            )
        return pd.DataFrame(issues)

    teacher_limits = {
        str(row["teacher_id"]): _safe_int(row["max_hours_per_day"], 8) for _, row in pack.teachers.iterrows()
    }
    subject_meta = {
        str(row["subject_id"]): row.to_dict() for _, row in context.subject_rows.iterrows()
    }
    room_meta = {
        str(row["room_id"]): row.to_dict() for _, row in pack.rooms.iterrows()
    }
    external_blocks = {
        (str(row["day"]), str(row["slot_id"]), str(row["room_id"]))
        for _, row in context.external_room_blocks.iterrows()
    }

    key_sets = [
        ("teacher_conflict", ["day", "slot_id", "teacher_id"], "teacher", "subject"),
        ("room_conflict", ["day", "slot_id", "room_id"], "room", "subject"),
        ("section_conflict", ["day", "slot_id", "section_key"], "section", "subject"),
    ]
    for issue_type, columns, left_label, right_label in key_sets:
        for group_key, group in schedule_df.groupby(columns):
            if len(group) <= 1:
                continue
            first = group.iloc[0]
            left_value = group_key[2]
            issues.append(
                {
                    "validation_id": f"V{len(issues) + 1}",
                    "run_id": run_id,
                    "issue_type": issue_type,
                    "severity": "high",
                    "entity_1": f"{left_label}:{left_value}",
                    "entity_2": f"{right_label}:{first['subject_name']}",
                    "day": group_key[0],
                    "slot_id": group_key[1],
                    "description": f"{issue_type.replace('_', ' ').title()} detected in {group_key[0]} {group_key[1]}.",
                    "suggested_fix": "Move one of the colliding assignments.",
                    "resolved": False,
                }
            )

    for _, row in schedule_df.iterrows():
        room_id = str(row["room_id"])
        if (str(row["day"]), str(row["slot_id"]), room_id) in external_blocks:
            issues.append(
                {
                    "validation_id": f"V{len(issues) + 1}",
                    "run_id": run_id,
                    "issue_type": "room_conflict",
                    "severity": "high",
                    "entity_1": f"room:{row['room_name']}",
                    "entity_2": f"section:{section_key}",
                    "day": row["day"],
                    "slot_id": row["slot_id"],
                    "description": f"{row['room_name']} is already occupied by another department.",
                    "suggested_fix": "Pick a different room or slot.",
                    "resolved": False,
                }
            )

        meta = subject_meta.get(str(row["subject_id"]))
        expected_type = str((meta or {}).get("type") or row.get("subject_type") or "Theory")
        actual_room_type = str(room_meta.get(room_id, {}).get("type") or row.get("room_type") or "")
        if expected_type.lower() == "lab" and actual_room_type.lower() != "lab":
            issues.append(
                {
                    "validation_id": f"V{len(issues) + 1}",
                    "run_id": run_id,
                    "issue_type": "room_type_mismatch",
                    "severity": "medium",
                    "entity_1": f"subject:{row['subject_name']}",
                    "entity_2": f"room:{row['room_name']}",
                    "day": row["day"],
                    "slot_id": row["slot_id"],
                    "description": "Lab subject is assigned to a non-lab room.",
                    "suggested_fix": "Move the session to a lab room.",
                    "resolved": False,
                }
            )
        if expected_type.lower() == "theory" and actual_room_type.lower() == "lab":
            issues.append(
                {
                    "validation_id": f"V{len(issues) + 1}",
                    "run_id": run_id,
                    "issue_type": "room_type_mismatch",
                    "severity": "low",
                    "entity_1": f"subject:{row['subject_name']}",
                    "entity_2": f"room:{row['room_name']}",
                    "day": row["day"],
                    "slot_id": row["slot_id"],
                    "description": "Theory subject is using a lab room.",
                    "suggested_fix": "Use a classroom if one is available.",
                    "resolved": False,
                }
            )

    for (teacher_id, day), group in schedule_df.groupby(["teacher_id", "day"]):
        limit = teacher_limits.get(str(teacher_id), 8)
        if len(group) > limit:
            teacher_name = group.iloc[0]["teacher_name"]
            issues.append(
                {
                    "validation_id": f"V{len(issues) + 1}",
                    "run_id": run_id,
                    "issue_type": "workload_violation",
                    "severity": "medium",
                    "entity_1": f"teacher:{teacher_name}",
                    "entity_2": f"hours:{len(group)}",
                    "day": day,
                    "slot_id": "",
                    "description": "Faculty exceeds maximum teaching load for the day.",
                    "suggested_fix": "Redistribute classes across the week.",
                    "resolved": False,
                }
            )

    for subject_id, meta in subject_meta.items():
        required_hours = _safe_int(meta.get("hours_per_week"), 0)
        actual_hours = len(schedule_df[schedule_df["subject_id"].astype(str) == str(subject_id)])
        if actual_hours < required_hours:
            issues.append(
                {
                    "validation_id": f"V{len(issues) + 1}",
                    "run_id": run_id,
                    "issue_type": "insufficient_sessions",
                    "severity": "medium",
                    "entity_1": f"subject:{meta['subject_name']}",
                    "entity_2": f"assigned:{actual_hours} required:{required_hours}",
                    "day": "",
                    "slot_id": "",
                    "description": "Subject has fewer sessions than required per week.",
                    "suggested_fix": "Add more slots for the subject.",
                    "resolved": False,
                }
            )

    lab_rows = schedule_df[schedule_df["subject_type"].astype(str).str.lower() == "lab"].copy()
    if not lab_rows.empty:
        for (_, day, subject_id, teacher_id, room_id), group in lab_rows.groupby(
            ["section_key", "day", "subject_id", "teacher_id", "room_id"]
        ):
            required_duration = _safe_int(subject_meta.get(str(subject_id), {}).get("duration"), 2)
            slot_numbers = sorted(group["slot_number"].astype(int).tolist())
            block: list[int] = []
            blocks: list[list[int]] = []
            for number in slot_numbers:
                if not block or number == block[-1] + 1:
                    block.append(number)
                else:
                    blocks.append(block)
                    block = [number]
            if block:
                blocks.append(block)
            for block_numbers in blocks:
                if len(block_numbers) % required_duration != 0:
                    first_row = group[group["slot_number"] == block_numbers[0]].iloc[0]
                    issues.append(
                        {
                            "validation_id": f"V{len(issues) + 1}",
                            "run_id": run_id,
                            "issue_type": "lab_duration_violation",
                            "severity": "medium",
                            "entity_1": f"subject:{first_row['subject_name']}",
                            "entity_2": f"duration:{len(block_numbers)} slot(s)",
                            "day": day,
                            "slot_id": first_row["slot_id"],
                            "description": f"Lab sessions must be scheduled in {required_duration} consecutive slot(s).",
                            "suggested_fix": "Make the lab occupy consecutive slots.",
                            "resolved": False,
                        }
                    )

    for missing in unscheduled:
        issues.append(
            {
                "validation_id": f"V{len(issues) + 1}",
                "run_id": run_id,
                "issue_type": "unscheduled_session",
                "severity": "high",
                "entity_1": f"subject:{missing['subject_name']}",
                "entity_2": f"teacher:{missing['teacher_name']}",
                "day": "",
                "slot_id": "",
                "description": missing["reason"],
                "suggested_fix": "Add capacity or move blocking assignments.",
                "resolved": False,
            }
        )

    validation_df = pd.DataFrame(issues)
    if not validation_df.empty:
        severity_rank = {"high": 0, "medium": 1, "low": 2}
        validation_df["severity_rank"] = validation_df["severity"].map(severity_rank).fillna(3)
        validation_df = validation_df.sort_values(["severity_rank", "issue_type", "day", "slot_id"]).reset_index(drop=True)
        validation_df = validation_df.drop(columns=["severity_rank"])
    return validation_df


def import_schedule_dataframe(
    pack: CSVPack,
    section_key: str | None,
    schedule_df: pd.DataFrame,
    source_name: str = "uploaded schedule",
) -> ScheduleArtifacts:
    if schedule_df.empty:
        raise ValueError("The uploaded schedule is empty.")

    section_key = _resolve_schedule_section_key(pack, schedule_df, fallback_section_key=section_key)
    context = build_section_context(pack, section_key)
    run_id = datetime.utcnow().strftime("UPLOAD%Y%m%d%H%M%S")
    prepared_df = _prepare_schedule_frame(pack, context, schedule_df, run_id=run_id, source_name=source_name)
    constraint_summary = build_constraint_summary(pack, section_key)
    validation_df = validate_schedule(pack=pack, section_key=section_key, schedule_df=prepared_df, run_id=run_id)
    return ScheduleArtifacts(
        run_id=run_id,
        section_key=section_key,
        section_label=context.label,
        schedule_df=prepared_df,
        validation_df=validation_df,
        constraint_summary=constraint_summary,
        stats={
            "scheduled_rows": len(prepared_df),
            "issues": len(validation_df),
            "source": source_name,
        },
    )
