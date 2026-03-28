from __future__ import annotations

import hashlib
from io import BytesIO
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]

REQUIRED_PACK_TABLES = [
    "sections",
    "subjects",
    "teacher_subject_map",
    "teachers",
    "rooms",
    "timeslots",
]

OPTIONAL_PACK_TABLE_DEFAULTS: dict[str, list[str]] = {
    "other_routines": ["day", "slot_id", "room_id"],
    "generated_routine_sample": [
        "day",
        "slot_id",
        "department",
        "semester",
        "section",
        "subject_name",
        "teacher_name",
        "room_id",
    ],
    "validation_report": [],
}


@dataclass
class CSVPack:
    data_path: Path
    fingerprint: str
    tables: dict[str, pd.DataFrame]
    default_section_key: str

    @property
    def sections(self) -> pd.DataFrame:
        return self.tables["sections"]

    @property
    def subjects(self) -> pd.DataFrame:
        return self.tables["subjects"]

    @property
    def teacher_subject_map(self) -> pd.DataFrame:
        return self.tables["teacher_subject_map"]

    @property
    def teachers(self) -> pd.DataFrame:
        return self.tables["teachers"]

    @property
    def rooms(self) -> pd.DataFrame:
        return self.tables["rooms"]

    @property
    def timeslots(self) -> pd.DataFrame:
        return self.tables["timeslots"]

    @property
    def other_routines(self) -> pd.DataFrame:
        return self.tables["other_routines"]

    @property
    def generated_routine_sample(self) -> pd.DataFrame:
        return self.tables["generated_routine_sample"]

    @property
    def validation_report(self) -> pd.DataFrame:
        return self.tables["validation_report"]


@dataclass
class SectionContext:
    section_key: str
    label: str
    department: str
    semester: int
    section: str
    student_count: int
    section_row: dict[str, Any]
    subject_rows: pd.DataFrame
    mapping_rows: pd.DataFrame
    teacher_rows: pd.DataFrame
    timeslot_rows: pd.DataFrame
    room_rows: pd.DataFrame
    external_room_blocks: pd.DataFrame
    sample_schedule_rows: pd.DataFrame


def build_section_key(department: str, semester: int | str, section: str) -> str:
    return f"{str(department).strip()}-{int(semester)}-{str(section).strip()}"


def _clean_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            return value
    return value


def _clean_frame(frame: pd.DataFrame) -> pd.DataFrame:
    cleaned = frame.copy()
    for column in cleaned.columns:
        cleaned[column] = cleaned[column].map(_clean_value)
    return cleaned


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


def _compute_fingerprint(data_path: Path) -> str:
    digest = hashlib.md5()
    for file_path in sorted(data_path.glob("*.csv")):
        digest.update(file_path.name.encode("utf-8"))
        digest.update(file_path.read_bytes())
    return digest.hexdigest()


def _compute_tables_fingerprint(tables: dict[str, pd.DataFrame]) -> str:
    digest = hashlib.md5()
    for table_name in sorted(tables):
        digest.update(table_name.encode("utf-8"))
        csv_bytes = tables[table_name].fillna("").to_csv(index=False).encode("utf-8")
        digest.update(csv_bytes)
    return digest.hexdigest()


def _load_csv(name: str, data_path: Path) -> pd.DataFrame:
    path = data_path / name
    if not path.exists():
        raise FileNotFoundError(f"Missing required CSV file: {path}")
    return _clean_frame(pd.read_csv(path))


def _empty_table(columns: list[str]) -> pd.DataFrame:
    return _clean_frame(pd.DataFrame(columns=columns))


def _normalize_sheet_name(name: str) -> str:
    return str(name or "").strip().lower()


def build_csv_pack_from_tables(
    tables: dict[str, pd.DataFrame],
    source_name: str = "uploaded workbook",
) -> CSVPack:
    normalized_tables: dict[str, pd.DataFrame] = {}
    for table_name in REQUIRED_PACK_TABLES:
        frame = tables.get(table_name)
        if frame is None:
            raise FileNotFoundError(f"Missing required table: {table_name}")
        normalized_tables[table_name] = _clean_frame(frame)

    for table_name, columns in OPTIONAL_PACK_TABLE_DEFAULTS.items():
        frame = tables.get(table_name)
        normalized_tables[table_name] = _clean_frame(frame) if frame is not None else _empty_table(columns)

    sections = normalized_tables["sections"].copy()
    sections["semester"] = sections["semester"].map(lambda value: _safe_int(value, 0))
    sections["student_count"] = sections["student_count"].map(lambda value: _safe_int(value, 0))
    sections["section_key"] = sections.apply(
        lambda row: build_section_key(row["department"], row["semester"], row["section"]),
        axis=1,
    )
    normalized_tables["sections"] = sections

    subjects = normalized_tables["subjects"].copy()
    subjects["semester"] = subjects["semester"].map(lambda value: _safe_int(value, 0))
    subjects["hours_per_week"] = subjects["hours_per_week"].map(lambda value: _safe_int(value, 0))
    subjects["duration"] = subjects["duration"].map(lambda value: _safe_int(value, 1))
    normalized_tables["subjects"] = subjects

    teachers = normalized_tables["teachers"].copy()
    teachers["max_hours_per_day"] = teachers["max_hours_per_day"].map(lambda value: _safe_int(value, 8))
    normalized_tables["teachers"] = teachers

    timeslots = normalized_tables["timeslots"].copy()
    timeslots["day_order"] = timeslots["day"].map({day: index for index, day in enumerate(DAY_ORDER, start=1)})
    timeslots = timeslots.sort_values(["day_order", "slot_id"]).reset_index(drop=True)
    timeslots["slot_number"] = timeslots.groupby("day").cumcount() + 1
    normalized_tables["timeslots"] = timeslots

    sample_schedule = normalized_tables["generated_routine_sample"].copy()
    if not sample_schedule.empty:
        sample_schedule["semester"] = sample_schedule["semester"].map(lambda value: _safe_int(value, 0))
        sample_schedule["section_key"] = sample_schedule.apply(
            lambda row: build_section_key(row["department"], row["semester"], row["section"]),
            axis=1,
        )
    else:
        sample_schedule["section_key"] = pd.Series(dtype=str)
    normalized_tables["generated_routine_sample"] = sample_schedule

    if not sample_schedule.empty:
        default_section_key = sample_schedule["section_key"].iloc[0]
    else:
        sorted_sections = sections.sort_values(["department", "semester", "section"]).reset_index(drop=True)
        default_section_key = sorted_sections.iloc[0]["section_key"] if not sorted_sections.empty else ""

    return CSVPack(
        data_path=Path(source_name),
        fingerprint=_compute_tables_fingerprint(normalized_tables),
        tables=normalized_tables,
        default_section_key=str(default_section_key),
    )


def load_csv_pack(data_path: str | Path) -> CSVPack:
    resolved_path = Path(data_path).resolve()
    if not resolved_path.exists() or not resolved_path.is_dir():
        raise FileNotFoundError(f"CSV pack folder not found: {resolved_path}")

    tables = {
        "sections": _load_csv("sections.csv", resolved_path),
        "subjects": _load_csv("subjects.csv", resolved_path),
        "teacher_subject_map": _load_csv("teacher_subject_map.csv", resolved_path),
        "teachers": _load_csv("teachers.csv", resolved_path),
        "rooms": _load_csv("rooms.csv", resolved_path),
        "timeslots": _load_csv("timeslots.csv", resolved_path),
        "other_routines": _load_csv("other_routines.csv", resolved_path),
        "generated_routine_sample": _load_csv("generated_routine_sample.csv", resolved_path),
        "validation_report": _load_csv("validation_report.csv", resolved_path),
    }

    pack = build_csv_pack_from_tables(tables, source_name=str(resolved_path))
    return CSVPack(
        data_path=resolved_path,
        fingerprint=_compute_fingerprint(resolved_path),
        tables=pack.tables,
        default_section_key=pack.default_section_key,
    )


def load_excel_pack(file_bytes: bytes, source_name: str = "uploaded workbook.xlsx") -> CSVPack:
    workbook = pd.read_excel(BytesIO(file_bytes), sheet_name=None)
    normalized_workbook = {
        _normalize_sheet_name(sheet_name): _clean_frame(frame)
        for sheet_name, frame in workbook.items()
    }
    tables: dict[str, pd.DataFrame] = {}
    for table_name in REQUIRED_PACK_TABLES + list(OPTIONAL_PACK_TABLE_DEFAULTS):
        frame = normalized_workbook.get(table_name)
        if frame is not None:
            tables[table_name] = frame
    missing = [table_name for table_name in REQUIRED_PACK_TABLES if table_name not in tables]
    if missing:
        raise FileNotFoundError(
            "The uploaded workbook is missing required sheets: "
            + ", ".join(missing)
        )
    return build_csv_pack_from_tables(tables, source_name=source_name)


def build_section_context(pack: CSVPack, section_key: str) -> SectionContext:
    section_match = pack.sections[pack.sections["section_key"] == section_key]
    if section_match.empty:
        raise KeyError(f"Unknown section key: {section_key}")

    section_row = section_match.iloc[0].to_dict()
    department = str(section_row["department"])
    semester = _safe_int(section_row["semester"], 0)
    section = str(section_row["section"])
    student_count = _safe_int(section_row.get("student_count"), 0)

    subject_rows = pack.subjects[
        (pack.subjects["department"] == department) & (pack.subjects["semester"] == semester)
    ].copy()
    mapping_rows = pack.teacher_subject_map[
        (pack.teacher_subject_map["section"].astype(str) == section)
        & (pack.teacher_subject_map["subject_id"].astype(str).isin(subject_rows["subject_id"].astype(str)))
    ].copy()
    teacher_rows = pack.teachers[
        pack.teachers["teacher_id"].astype(str).isin(mapping_rows["teacher_id"].astype(str))
    ].copy()
    timeslot_rows = pack.timeslots.copy()
    room_rows = pack.rooms.copy()
    external_room_blocks = pack.other_routines.copy()
    sample_schedule_rows = pack.generated_routine_sample[
        pack.generated_routine_sample["section_key"] == section_key
    ].copy()

    label = (
        f"{section_key} | {student_count} students | "
        f"{len(subject_rows)} subjects | {len(teacher_rows)} mapped teachers"
    )
    return SectionContext(
        section_key=section_key,
        label=label,
        department=department,
        semester=semester,
        section=section,
        student_count=student_count,
        section_row=section_row,
        subject_rows=subject_rows,
        mapping_rows=mapping_rows,
        teacher_rows=teacher_rows,
        timeslot_rows=timeslot_rows,
        room_rows=room_rows,
        external_room_blocks=external_room_blocks,
        sample_schedule_rows=sample_schedule_rows,
    )


def build_section_options(pack: CSVPack) -> list[dict[str, str]]:
    options: list[dict[str, str]] = []
    for _, row in pack.sections.sort_values(["department", "semester", "section"]).iterrows():
        section_key = str(row["section_key"])
        context = build_section_context(pack, section_key)
        label = (
            f"{section_key} | {context.student_count} students | "
            f"{len(context.subject_rows)} subjects | {len(context.teacher_rows)} teachers"
        )
        options.append({"label": label, "value": section_key})
    return options
