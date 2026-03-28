from __future__ import annotations

import hashlib
from io import BytesIO, StringIO
from pathlib import Path

import pandas as pd
import streamlit as st

from app_config import AppConfig, load_config
from data_loader import DAY_ORDER, CSVPack, load_excel_pack
from scheduler import ScheduleArtifacts, import_schedule_dataframe
from vector_index import VectorIndex
from workflow import RoutineChatWorkflow


st.set_page_config(
    page_title="Routine Canvas",
    page_icon="R",
    layout="centered",
    initial_sidebar_state="collapsed",
)


def apply_styles() -> None:
    st.markdown(
        """
<style>
    :root {
        --bg: #f4efe8;
        --surface: rgba(255, 252, 247, 0.96);
        --surface-2: #fffaf4;
        --line: rgba(24, 34, 47, 0.12);
        --ink: #18222f;
        --muted: #667381;
        --accent: #b85d2e;
        --accent-2: #0d7767;
    }
    .stApp {
        background:
            radial-gradient(circle at 0% 0%, rgba(184, 93, 46, 0.10), transparent 24%),
            radial-gradient(circle at 100% 0%, rgba(13, 119, 103, 0.08), transparent 20%),
            linear-gradient(180deg, #fbf7f1 0%, var(--bg) 100%);
        color: var(--ink);
    }
    .stApp, .stApp * {
        color: var(--ink);
    }
    .main .block-container {
        max-width: 940px;
        padding-top: 1.1rem;
        padding-bottom: 2rem;
    }
    .hero {
        background: linear-gradient(180deg, rgba(255,252,247,0.98) 0%, rgba(252,247,240,0.96) 100%);
        border: 1px solid var(--line);
        border-radius: 24px;
        padding: 1.15rem 1.2rem 1rem;
        box-shadow: 0 18px 42px rgba(24, 34, 47, 0.06);
        margin-bottom: 0.7rem;
    }
    .hero-kicker {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.14em;
        font-weight: 700;
        color: var(--accent);
    }
    .hero-title {
        margin: 0.28rem 0 0.3rem;
        font-size: 2rem;
        font-family: "Palatino Linotype", "Book Antiqua", serif;
    }
    .hero-copy {
        color: var(--muted);
        line-height: 1.5;
        font-size: 0.96rem;
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin: 0.78rem 0 0.15rem;
    }
    .pill {
        display: inline-block;
        padding: 0.28rem 0.7rem;
        border-radius: 999px;
        border: 1px solid var(--line);
        background: rgba(255, 252, 247, 0.92);
        font-size: 0.76rem;
        font-weight: 700;
    }
    .pill-accent {
        background: rgba(13, 119, 103, 0.10);
        color: var(--accent-2);
    }
    .section-note {
        font-size: 0.9rem;
        color: var(--muted);
        margin-bottom: 0.55rem;
    }
    .chat-panel-title {
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: var(--accent);
        margin-bottom: 0.35rem;
    }
    .tools-copy {
        color: var(--muted);
        font-size: 0.9rem;
        line-height: 1.5;
    }
    code {
        background: rgba(24, 34, 47, 0.08);
        color: var(--accent-2) !important;
        border-radius: 8px;
        padding: 0.08rem 0.38rem;
        font-size: 0.92em;
    }
    [data-testid="stChatMessage"] {
        background: rgba(255, 252, 247, 0.90);
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 0.24rem 0.72rem;
        margin-bottom: 0.55rem;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: var(--surface);
        border-color: var(--line) !important;
        border-radius: 24px;
        box-shadow: 0 18px 42px rgba(24, 34, 47, 0.06);
    }
    [data-testid="stExpander"] {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 18px;
    }
    div[data-baseweb="select"] > div,
    div[data-baseweb="base-input"] > div,
    div[data-baseweb="textarea"] > div,
    [data-testid="stFileUploaderDropzone"] {
        background: var(--surface-2) !important;
        border-color: var(--line) !important;
    }
    button[kind] {
        background: linear-gradient(135deg, #b85d2e 0%, #8f4f2f 100%) !important;
        border: none !important;
    }
    button[kind], button[kind] * {
        color: #fffdf9 !important;
    }
    button[kind="secondary"] {
        background: var(--surface-2) !important;
        border: 1px solid var(--line) !important;
    }
    button[kind="secondary"], button[kind="secondary"] * {
        color: var(--ink) !important;
    }
    [data-testid="stDataFrame"], [data-testid="stTable"] {
        background: var(--surface-2);
        border-radius: 14px;
    }
    [data-testid="stForm"] {
        background: rgba(255, 252, 247, 0.84);
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 0.65rem 0.7rem 0.3rem;
    }
    [data-testid="stTextArea"] textarea {
        min-height: 84px !important;
        color: var(--ink) !important;
        -webkit-text-fill-color: var(--ink) !important;
    }
    [data-testid="stTextArea"] div[data-baseweb="textarea"] {
        background: var(--surface-2) !important;
        border-color: var(--line) !important;
    }
</style>
        """,
        unsafe_allow_html=True,
    )


def dataset_signature(data_path: str | Path) -> str:
    resolved = Path(data_path).resolve()
    parts = [
        f"{file_path.name}:{file_path.stat().st_size}:{file_path.stat().st_mtime_ns}"
        for file_path in sorted(resolved.glob("*.csv"))
    ]
    return "|".join(parts)


def build_runtime_for_pack(
    base_config: AppConfig,
    pack: CSVPack,
) -> tuple[AppConfig, VectorIndex, dict, RoutineChatWorkflow]:
    config = AppConfig(
        data_path=pack.data_path,
        chroma_path=base_config.chroma_path,
        collection_name=f"{base_config.collection_name}_{pack.fingerprint[:12]}",
        gemini_model=base_config.gemini_model,
        retrieval_limit=base_config.retrieval_limit,
    )
    index = VectorIndex(config)
    index_state = index.ensure_index(pack)
    workflow = RoutineChatWorkflow(config, pack, index)
    return config, index, index_state, workflow


def initialize_global_session() -> None:
    defaults = {
        "active_pack": None,
        "active_workflow": None,
        "active_index": None,
        "active_config": None,
        "source_pack_name": None,
        "source_pack_key": None,
        "messages": None,
        "current_schedule": None,
        "context_rows": [],
        "constraint_summary": None,
        "last_uploaded_key": None,
        "index_doc_count": 0,
    }
    for key, default_value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default_value


def activate_uploaded_pack(
    base_config: AppConfig,
    pack: CSVPack,
    source_name: str,
    source_key: str,
) -> None:
    config, index, index_state, workflow = build_runtime_for_pack(base_config, pack)
    st.session_state.active_config = config
    st.session_state.active_pack = pack
    st.session_state.active_index = index
    st.session_state.active_workflow = workflow
    st.session_state.source_pack_name = source_name
    st.session_state.source_pack_key = source_key
    st.session_state.messages = []
    st.session_state.current_schedule = None
    st.session_state.context_rows = []
    st.session_state.constraint_summary = None
    st.session_state.last_uploaded_key = None
    st.session_state.index_doc_count = index_state.get("doc_count", 0)
    initialize_session(pack, index_state, workflow)


def initialize_session(pack: CSVPack, index_state: dict, workflow: RoutineChatWorkflow) -> None:
    if not st.session_state.get("messages"):
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": refine_assistant_message(
                    workflow,
                    (
                        "The uploaded workbook is now the only active data source. Ask about any section, teacher, subject, room, or current schedule in that workbook. "
                        "Mention a section like `CSE-1-A` when you want section-specific generation or answers. "
                        "You can also edit a schedule in chat. If no schedule is loaded and you mention a section, "
                        "the app will generate a working schedule for that section first. Examples: "
                        "`move Tuesday slot 1 to Saturday slot 5`, `swap Tuesday slot 2 with Thursday slot 2`, "
                        "`swap all classes between CE-1-A: T045 and T042`, `add S025 on Friday slot 6`, "
                        "`remove Thursday slot 3`, `change room Tuesday slot 2 to R113`, or "
                        "`change teacher Thursday slot 2 to T005`."
                    ),
                    query="Show the initial app help.",
                    intent="status",
                ),
            }
        ]
    if "current_schedule" not in st.session_state:
        st.session_state.current_schedule = None
    if "context_rows" not in st.session_state:
        st.session_state.context_rows = []
    if "constraint_summary" not in st.session_state:
        st.session_state.constraint_summary = None
    if "last_uploaded_key" not in st.session_state:
        st.session_state.last_uploaded_key = None
    if "index_doc_count" not in st.session_state:
        st.session_state.index_doc_count = index_state.get("doc_count", 0)


def schedule_grid(schedule_df: pd.DataFrame) -> pd.DataFrame:
    if schedule_df.empty:
        return pd.DataFrame()

    rows: list[dict[str, str]] = []
    for slot_number in sorted(schedule_df["slot_number"].dropna().astype(int).unique().tolist()):
        slot_rows = schedule_df[schedule_df["slot_number"].astype(int) == slot_number]
        first = slot_rows.iloc[0]
        row = {"Slot": f"{slot_number} ({first['start_time']}-{first['end_time']})"}
        for day in DAY_ORDER:
            day_matches = slot_rows[slot_rows["day"] == day]
            if day_matches.empty:
                row[day] = ""
                continue
            entries = [
                f"{entry['subject_name']}\n{entry['teacher_name']}\n{entry['room_name']}"
                for _, entry in day_matches.iterrows()
            ]
            row[day] = "\n\n".join(entries)
        rows.append(row)
    return pd.DataFrame(rows)


def to_csv_text(frame: pd.DataFrame) -> str:
    buffer = StringIO()
    frame.to_csv(buffer, index=False)
    return buffer.getvalue()


def read_uploaded_schedule(name: str, file_bytes: bytes) -> pd.DataFrame:
    suffix = Path(name).suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(BytesIO(file_bytes))
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(BytesIO(file_bytes))
    raise ValueError("Upload a CSV or Excel file.")


def build_source_workbook_template() -> bytes:
    sections_df = pd.DataFrame(
        [
            {"section": "A", "department": "CSE", "semester": 1, "student_count": 60},
            {"section": "B", "department": "CSE", "semester": 1, "student_count": 58},
        ]
    )
    subjects_df = pd.DataFrame(
        [
            {"subject_id": "S001", "subject_name": "Engineering Mathematics I", "department": "CSE", "semester": 1, "type": "Theory", "hours_per_week": 4, "duration": 1},
            {"subject_id": "S002", "subject_name": "Programming in C", "department": "CSE", "semester": 1, "type": "Theory", "hours_per_week": 3, "duration": 1},
            {"subject_id": "S003", "subject_name": "Programming in C Lab", "department": "CSE", "semester": 1, "type": "Lab", "hours_per_week": 2, "duration": 2},
        ]
    )
    teacher_subject_map_df = pd.DataFrame(
        [
            {"teacher_id": "T001", "subject_id": "S001", "section": "A"},
            {"teacher_id": "T002", "subject_id": "S002", "section": "A"},
            {"teacher_id": "T003", "subject_id": "S003", "section": "A"},
            {"teacher_id": "T004", "subject_id": "S001", "section": "B"},
            {"teacher_id": "T005", "subject_id": "S002", "section": "B"},
        ]
    )
    teachers_df = pd.DataFrame(
        [
            {"teacher_id": "T001", "teacher_name": "Dr. A. Sen", "department": "CSE", "max_hours_per_day": 4},
            {"teacher_id": "T002", "teacher_name": "Prof. B. Das", "department": "CSE", "max_hours_per_day": 4},
            {"teacher_id": "T003", "teacher_name": "Prof. C. Roy", "department": "CSE", "max_hours_per_day": 4},
            {"teacher_id": "T004", "teacher_name": "Dr. D. Ghosh", "department": "CSE", "max_hours_per_day": 4},
            {"teacher_id": "T005", "teacher_name": "Prof. E. Dutta", "department": "CSE", "max_hours_per_day": 4},
        ]
    )
    rooms_df = pd.DataFrame(
        [
            {"room_id": "R101", "room_name": "Room 101", "type": "Classroom"},
            {"room_id": "R102", "room_name": "Room 102", "type": "Classroom"},
            {"room_id": "L201", "room_name": "Lab 201", "type": "Lab"},
        ]
    )
    timeslot_rows = []
    for day in DAY_ORDER:
        timeslot_rows.extend(
            [
                {"slot_id": f"{day[:3].upper()}_TS1", "day": day, "start_time": "09:00", "end_time": "10:00"},
                {"slot_id": f"{day[:3].upper()}_TS2", "day": day, "start_time": "10:00", "end_time": "11:00"},
                {"slot_id": f"{day[:3].upper()}_TS3", "day": day, "start_time": "11:15", "end_time": "12:15"},
                {"slot_id": f"{day[:3].upper()}_TS4", "day": day, "start_time": "12:15", "end_time": "13:15"},
            ]
        )
    timeslots_df = pd.DataFrame(timeslot_rows)
    other_routines_df = pd.DataFrame(columns=["day", "slot_id", "room_id"])
    generated_routine_sample_df = pd.DataFrame(
        [
            {"day": "Monday", "slot_id": "MON_TS1", "department": "CSE", "semester": 1, "section": "A", "subject_name": "Engineering Mathematics I", "teacher_name": "Dr. A. Sen", "room_id": "R101"},
            {"day": "Monday", "slot_id": "MON_TS2", "department": "CSE", "semester": 1, "section": "A", "subject_name": "Programming in C", "teacher_name": "Prof. B. Das", "room_id": "R102"},
        ]
    )
    validation_report_df = pd.DataFrame(columns=["issue_type", "entity_1", "entity_2", "day", "slot_id", "description"])
    instructions_df = pd.DataFrame(
        [
            {"sheet": "sections", "required": "yes", "columns": "section, department, semester, student_count", "notes": "One row per class section."},
            {"sheet": "subjects", "required": "yes", "columns": "subject_id, subject_name, department, semester, type, hours_per_week, duration", "notes": "Use type Theory or Lab."},
            {"sheet": "teacher_subject_map", "required": "yes", "columns": "teacher_id, subject_id, section", "notes": "Map each subject to a section letter like A or B."},
            {"sheet": "teachers", "required": "yes", "columns": "teacher_id, teacher_name, department, max_hours_per_day", "notes": "Teacher ids should stay stable."},
            {"sheet": "rooms", "required": "yes", "columns": "room_id, room_name, type", "notes": "Use type Classroom or Lab."},
            {"sheet": "timeslots", "required": "yes", "columns": "slot_id, day, start_time, end_time", "notes": "Keep slot_id unique per day/period."},
            {"sheet": "other_routines", "required": "optional", "columns": "day, slot_id, room_id", "notes": "Blocks rooms already used elsewhere."},
            {"sheet": "generated_routine_sample", "required": "optional", "columns": "day, slot_id, department, semester, section, subject_name, teacher_name, room_id", "notes": "Helpful for sample answers before generation."},
            {"sheet": "validation_report", "required": "optional", "columns": "issue_type, entity_1, entity_2, day, slot_id, description", "notes": "Optional historical validation rows."},
        ]
    )

    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        instructions_df.to_excel(writer, sheet_name="instructions", index=False)
        sections_df.to_excel(writer, sheet_name="sections", index=False)
        subjects_df.to_excel(writer, sheet_name="subjects", index=False)
        teacher_subject_map_df.to_excel(writer, sheet_name="teacher_subject_map", index=False)
        teachers_df.to_excel(writer, sheet_name="teachers", index=False)
        rooms_df.to_excel(writer, sheet_name="rooms", index=False)
        timeslots_df.to_excel(writer, sheet_name="timeslots", index=False)
        other_routines_df.to_excel(writer, sheet_name="other_routines", index=False)
        generated_routine_sample_df.to_excel(writer, sheet_name="generated_routine_sample", index=False)
        validation_report_df.to_excel(writer, sheet_name="validation_report", index=False)
    return buffer.getvalue()


def build_upload_template(pack: CSVPack) -> bytes:
    mapping_reference = pack.teacher_subject_map.merge(
        pack.teachers[["teacher_id", "teacher_name", "max_hours_per_day"]],
        on="teacher_id",
        how="left",
    )
    mapping_reference = mapping_reference.merge(
        pack.subjects[["subject_id", "subject_name", "department", "semester", "type", "duration"]],
        on="subject_id",
        how="left",
    )

    template_columns = [
        "section_key",
        "department",
        "semester",
        "section",
        "day",
        "slot_id",
        "slot_number",
        "subject_id",
        "subject_name",
        "teacher_id",
        "teacher_name",
        "room_id",
        "room_name",
        "duration",
    ]
    template_rows = []
    for _ in range(12):
        template_rows.append(
            {
                "section_key": "",
                "department": "",
                "semester": "",
                "section": "",
                "day": "",
                "slot_id": "",
                "slot_number": "",
                "subject_id": "",
                "subject_name": "",
                "teacher_id": "",
                "teacher_name": "",
                "room_id": "",
                "room_name": "",
                "duration": "",
            }
        )
    template_df = pd.DataFrame(template_rows, columns=template_columns)

    example_df = pack.generated_routine_sample.head(12).copy()
    if example_df.empty:
        example_df = pd.DataFrame(columns=template_columns)
    else:
        example_df["section_key"] = example_df.apply(
            lambda row: f"{row['department']}-{int(row['semester'])}-{row['section']}",
            axis=1,
        )
        example_df["slot_number"] = example_df["slot_id"].map(
            pack.timeslots.set_index("slot_id")["slot_number"].to_dict()
        )
        room_lookup = pack.rooms.set_index("room_id")["room_name"].to_dict()
        example_df["room_name"] = example_df["room_id"].map(room_lookup).fillna("")
        subject_lookup = pack.subjects.groupby("subject_name")["duration"].first().to_dict()
        example_df["duration"] = example_df["subject_name"].map(subject_lookup).fillna("")
        example_df["subject_id"] = ""
        example_df["teacher_id"] = ""
        example_df = example_df[
            [
                "section_key",
                "department",
                "semester",
                "section",
                "day",
                "slot_id",
                "slot_number",
                "subject_id",
                "subject_name",
                "teacher_id",
                "teacher_name",
                "room_id",
                "room_name",
                "duration",
            ]
        ]

    instructions_df = pd.DataFrame(
        [
            {"field": "section_key", "notes": "Recommended. Keep this filled for the whole file."},
            {"field": "day", "notes": "Use Monday to Saturday."},
            {"field": "slot_id", "notes": "Preferred over slot_number. Use values from valid_timeslots."},
            {"field": "slot_number", "notes": "Optional if slot_id is given."},
            {"field": "subject_id / subject_name", "notes": "Provide either id or exact name. Exact ids are safer."},
            {"field": "teacher_id / teacher_name", "notes": "Provide either id or exact name."},
            {"field": "room_id / room_name", "notes": "Provide either id or exact name."},
            {"field": "department / semester / section", "notes": "Use these if section_key is not provided."},
            {"field": "duration", "notes": "Optional. Defaults from subject metadata when matched."},
        ]
    )

    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        template_df.to_excel(writer, sheet_name="schedule_template", index=False)
        example_df.to_excel(writer, sheet_name="example_rows", index=False)
        instructions_df.to_excel(writer, sheet_name="instructions", index=False)
        pack.timeslots[["day", "slot_id", "slot_number", "start_time", "end_time"]].to_excel(
            writer, sheet_name="valid_timeslots", index=False
        )
        pack.subjects[["subject_id", "subject_name", "department", "semester", "type", "hours_per_week", "duration"]].to_excel(
            writer, sheet_name="valid_subjects", index=False
        )
        mapping_reference[
            ["teacher_id", "teacher_name", "subject_id", "subject_name", "department", "semester", "section", "type", "duration", "max_hours_per_day"]
        ].drop_duplicates().to_excel(writer, sheet_name="valid_teachers", index=False)
        pack.rooms[["room_id", "room_name", "type"]].to_excel(writer, sheet_name="valid_rooms", index=False)
        pack.sections[["section_key", "department", "semester", "section", "student_count"]].to_excel(
            writer, sheet_name="valid_sections", index=False
        )
    return buffer.getvalue()


def schedule_message(artifact: ScheduleArtifacts, prefix: str) -> str:
    if artifact.validation_df.empty:
        validation_line = "Validation found no issues."
    else:
        validation_line = f"Validation found {len(artifact.validation_df)} issue(s)."
    return (
        f"{prefix}\n\n"
        f"- Section: `{artifact.section_key}`\n"
        f"- Rows: `{len(artifact.schedule_df)}`\n"
        f"- Run ID: `{artifact.run_id}`\n"
        f"- {validation_line}"
    )


def refine_assistant_message(
    workflow: RoutineChatWorkflow,
    message: str,
    *,
    query: str = "",
    intent: str = "status",
) -> str:
    return workflow.refine_text(text=message, query=query, intent=intent)


def append_assistant_message(
    workflow: RoutineChatWorkflow,
    message: str,
    *,
    query: str = "",
    intent: str = "status",
) -> None:
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": refine_assistant_message(workflow, message, query=query, intent=intent),
        }
    )


def update_schedule(
    workflow: RoutineChatWorkflow,
    artifact: ScheduleArtifacts,
    assistant_message: str,
    *,
    query: str = "",
    intent: str = "status",
) -> None:
    st.session_state.current_schedule = artifact
    st.session_state.constraint_summary = artifact.constraint_summary
    append_assistant_message(workflow, assistant_message, query=query, intent=intent)


def run_workflow_prompt(
    workflow: RoutineChatWorkflow,
    prompt: str,
    section_key: str | None = None,
) -> None:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.spinner("Running LangGraph workflow..."):
        result = workflow.invoke(
            query=prompt,
            section_key=section_key,
            schedule=st.session_state.current_schedule,
        )
    st.session_state.current_schedule = result.get("schedule")
    st.session_state.context_rows = result.get("context_rows", [])
    if "constraint_summary" in result:
        st.session_state.constraint_summary = result.get("constraint_summary")
    st.session_state.messages.append({"role": "assistant", "content": result["response"]})


def render_result_panels(pack: CSVPack, workflow: RoutineChatWorkflow) -> None:
    schedule = st.session_state.current_schedule
    if schedule is not None:
        with st.expander(f"Current Schedule - {len(schedule.schedule_df)} rows", expanded=False):
            st.dataframe(schedule_grid(schedule.schedule_df), width="stretch", hide_index=True)
            st.dataframe(
                schedule.schedule_df.drop(columns=["day_order"], errors="ignore"),
                width="stretch",
                hide_index=True,
            )
            st.download_button(
                "Download schedule CSV",
                data=to_csv_text(schedule.schedule_df.drop(columns=["day_order"], errors="ignore")),
                file_name=f"{schedule.section_key}_schedule.csv",
                mime="text/csv",
            )

        with st.expander(f"Validation Report - {len(schedule.validation_df)} issues", expanded=False):
            if schedule.validation_df.empty:
                st.success("No validation issues were found.")
            else:
                st.dataframe(schedule.validation_df, width="stretch", hide_index=True)
                st.download_button(
                    "Download validation CSV",
                    data=to_csv_text(schedule.validation_df),
                    file_name=f"{schedule.section_key}_validation_report.csv",
                    mime="text/csv",
                )

        with st.expander("Edit Current Schedule", expanded=False):
            editable_df = schedule.schedule_df.drop(columns=["day_order"], errors="ignore").copy()
            edited_df = st.data_editor(
                editable_df,
                num_rows="dynamic",
                width="stretch",
                key=f"schedule_editor_{schedule.run_id}",
            )
            if st.button("Save edits and revalidate", width="stretch"):
                try:
                    edited_artifact = import_schedule_dataframe(
                        pack=pack,
                        section_key=schedule.section_key,
                        schedule_df=edited_df,
                        source_name="manual edit",
                    )
                except Exception as exc:
                    st.error(str(exc))
                else:
                    update_schedule(
                        workflow,
                        edited_artifact,
                        schedule_message(edited_artifact, "Manual edits saved and revalidated."),
                        query="Manual schedule edits saved and revalidated.",
                        intent="status",
                    )
                    st.rerun()

    if st.session_state.context_rows:
        with st.expander("Grounding Rows", expanded=False):
            st.dataframe(pd.DataFrame(st.session_state.context_rows), width="stretch", hide_index=True)


def main() -> None:
    apply_styles()
    base_config = load_config()
    initialize_global_session()

    if (
        st.session_state.active_pack is None
        or st.session_state.active_workflow is None
        or st.session_state.active_index is None
    ):
        st.markdown(
            """
<div class="hero">
    <div class="hero-kicker">Upload-First Routine Copilot</div>
    <div class="hero-title">Routine Canvas</div>
    <div class="hero-copy">
        No CSV pack or RAG context is loaded by default. Upload your Excel workbook first, and the app will use only that workbook
        as the session source of truth for chat, generation, edits, and validation.
    </div>
</div>
            """,
            unsafe_allow_html=True,
        )
        source_template_bytes = build_source_workbook_template()
        st.download_button(
            "Download Sample Source Workbook",
            data=source_template_bytes,
            file_name="routine_source_workbook_template.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        )
        workbook = st.file_uploader(
            "Upload source workbook to start",
            type=["xlsx", "xls"],
            key="source_workbook_landing",
            help=(
                "Required sheets: sections, subjects, teacher_subject_map, teachers, rooms, timeslots. "
                "Optional sheets: other_routines, generated_routine_sample, validation_report."
            ),
        )
        if workbook is not None:
            file_bytes = workbook.getvalue()
            source_key = f"{workbook.name}:{hashlib.md5(file_bytes).hexdigest()}"
            if source_key != st.session_state.source_pack_key:
                try:
                    pack = load_excel_pack(file_bytes, source_name=workbook.name)
                except Exception as exc:
                    st.error(str(exc))
                else:
                    activate_uploaded_pack(base_config, pack, workbook.name, source_key)
                    st.rerun()
        return

    pack: CSVPack = st.session_state.active_pack
    workflow: RoutineChatWorkflow = st.session_state.active_workflow
    index: VectorIndex = st.session_state.active_index
    current_schedule = st.session_state.current_schedule

    st.markdown(
        f"""
<div class="hero">
    <div class="hero-kicker">Upload-First Routine Copilot</div>
    <div class="hero-title">Routine Canvas</div>
    <div class="hero-copy">
        The active source is <code>{st.session_state.source_pack_name}</code>. Chat, indexing, generation, edits, and validation
        now use only this uploaded workbook. There is no preloaded RAG context underneath it.
    </div>
</div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
<div class="pill-row">
    <span class="pill">Sections {len(pack.sections)}</span>
    <span class="pill">Subjects {len(pack.subjects)}</span>
    <span class="pill">Teachers {len(pack.teachers)}</span>
    <span class="pill">Indexed rows {st.session_state.index_doc_count}</span>
    <span class="pill pill-accent">Current issues {len(current_schedule.validation_df) if current_schedule else 0}</span>
</div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Tools", expanded=False):
        st.markdown(
            """
<div class="tools-copy">
Chat search only uses the currently uploaded workbook. You can replace the workbook at any time below.
Schedule uploads should include <code>section_key</code> or <code>department + semester + section</code>.
To generate a timetable, mention the section in chat, for example: <code>Generate a dummy weekly routine for CSE-1-A</code>.
To edit the loaded schedule in chat, use commands like:
<code>move Tuesday slot 1 to Saturday slot 5</code>,
<code>swap Tuesday slot 2 with Thursday slot 2</code>,
<code>add S025 on Friday slot 6</code>,
<code>remove Thursday slot 3</code>,
<code>change room Tuesday slot 2 to R113</code>,
or <code>change teacher Thursday slot 2 to T005</code>.
</div>
            """,
            unsafe_allow_html=True,
        )

        source_workbook = st.file_uploader(
            "Upload or replace source workbook",
            type=["xlsx", "xls"],
            key="source_workbook_tools",
            help=(
                "Required sheets: sections, subjects, teacher_subject_map, teachers, rooms, timeslots. "
                "Optional sheets: other_routines, generated_routine_sample, validation_report."
            ),
        )
        if source_workbook is not None:
            source_bytes = source_workbook.getvalue()
            source_key = f"{source_workbook.name}:{hashlib.md5(source_bytes).hexdigest()}"
            if source_key != st.session_state.source_pack_key:
                try:
                    uploaded_pack = load_excel_pack(source_bytes, source_name=source_workbook.name)
                except Exception as exc:
                    st.error(str(exc))
                else:
                    activate_uploaded_pack(base_config, uploaded_pack, source_workbook.name, source_key)
                    st.rerun()

        source_template_bytes = build_source_workbook_template()
        st.download_button(
            "Download Sample Source Workbook",
            data=source_template_bytes,
            file_name="routine_source_workbook_template.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        )
        template_bytes = build_upload_template(pack)
        st.download_button(
            "Download Excel upload template",
            data=template_bytes,
            file_name="routine_upload_template.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        )

        uploaded_file = st.file_uploader(
            "Upload your own schedule",
            type=["csv", "xlsx", "xls"],
            help=(
                "One section per file is supported. Include section_key or department + semester + section in the file."
            ),
        )
        if uploaded_file is not None:
            file_bytes = uploaded_file.getvalue()
            upload_key = f"{uploaded_file.name}:{hashlib.md5(file_bytes).hexdigest()}"
            if upload_key != st.session_state.last_uploaded_key:
                try:
                    uploaded_df = read_uploaded_schedule(uploaded_file.name, file_bytes)
                    uploaded_artifact = import_schedule_dataframe(
                        pack=pack,
                        section_key=None,
                        schedule_df=uploaded_df,
                        source_name=uploaded_file.name,
                    )
                except Exception as exc:
                    st.error(str(exc))
                else:
                    st.session_state.last_uploaded_key = upload_key
                    update_schedule(
                        workflow,
                        uploaded_artifact,
                        schedule_message(uploaded_artifact, f"Uploaded `{uploaded_file.name}` and validated it."),
                        query=f"Uploaded {uploaded_file.name} and validated it.",
                        intent="status",
                    )
                    st.rerun()

        tool_cols = st.columns(4)
        if tool_cols[0].button("Generate", width="stretch"):
            run_workflow_prompt(workflow, "Generate a dummy weekly routine.", section_key=None)
            st.rerun()
        if tool_cols[1].button("Validate", width="stretch"):
            if st.session_state.current_schedule is None:
                append_assistant_message(
                    workflow,
                    "No current schedule is loaded yet. Upload one or generate one first.",
                    query="Validate the current schedule.",
                    intent="status",
                )
            else:
                run_workflow_prompt(workflow, "Validate the current schedule and summarize the conflict report.")
            st.rerun()
        if tool_cols[2].button("Reindex", width="stretch"):
            rebuilt_state = index.rebuild(pack)
            st.session_state.index_doc_count = rebuilt_state.get("doc_count", 0)
            append_assistant_message(
                workflow,
                f"Vector index rebuilt with `{st.session_state.index_doc_count}` workbook rows.",
                query="Rebuild the vector index.",
                intent="status",
            )
            st.rerun()
        if tool_cols[3].button("Reset Chat", width="stretch"):
            st.session_state.messages = [
                {
                    "role": "assistant",
                    "content": refine_assistant_message(
                        workflow,
                        "Chat reset. Search now stays inside the uploaded workbook. Use Tools when you want generation, upload, replacement, or template download.",
                        query="Reset chat.",
                        intent="status",
                    ),
                }
            ]
            st.session_state.context_rows = []
            st.rerun()

    quick_prompt = None
    quick_cols = st.columns(4)
    if quick_cols[0].button("System overview", width="stretch"):
        quick_prompt = "Give me an overview of the uploaded workbook: sections, subjects, rooms, and mappings."
    if quick_cols[1].button("Teachers & subjects", width="stretch"):
        quick_prompt = "Show teacher and subject coverage in the uploaded workbook."
    if quick_cols[2].button("Generate routine", width="stretch"):
        quick_prompt = "Generate a dummy weekly routine."
    if quick_cols[3].button("Show conflicts", width="stretch"):
        quick_prompt = "Validate the current routine and explain conflicts."

    status_text = f"Search mode: uploaded workbook `{st.session_state.source_pack_name}`."
    if current_schedule is not None:
        status_text += f" Current schedule: {current_schedule.section_key}."

    if quick_prompt:
        run_workflow_prompt(workflow, quick_prompt, section_key=None)
        st.rerun()

    chat_panel = st.container(border=True)
    with chat_panel:
        st.markdown('<div class="chat-panel-title">Conversation</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="section-note">{status_text}</div>', unsafe_allow_html=True)
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        with st.form("chat_form", clear_on_submit=True):
            user_prompt = st.text_area(
                "Message",
                placeholder="Ask across the system, generate a routine for a section, or edit a schedule with move / swap / add / remove / change room / change teacher",
                label_visibility="collapsed",
            )
            submitted = st.form_submit_button("Send", width="stretch")

        if submitted and user_prompt.strip():
            run_workflow_prompt(workflow, user_prompt.strip(), section_key=None)
            st.rerun()

    render_result_panels(pack, workflow)


if __name__ == "__main__":
    main()
