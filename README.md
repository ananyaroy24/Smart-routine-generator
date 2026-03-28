# Routine Canvas

Streamlit app for upload-first timetable analysis and editing.

It supports:

- uploading an Excel workbook as the active session data source
- indexing the uploaded workbook into ChromaDB
- querying the uploaded workbook through a chat interface
- running the LangGraph workflow
- generating a dummy schedule
- downloading an Excel upload template
- uploading your own schedule from CSV or Excel
- editing the current schedule inline
- validating conflicts and workload issues
- showing the schedule, grounding rows, and validation report in Streamlit

## Setup

Create or update `.env` from `.env.example` if you want Gemini formatting:

```env
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-2.5-flash
```

Install dependencies:

```powershell
venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run the app:

```powershell
venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

## Source Workbook

The app no longer preloads `simplified_routine_csvs_realistic` on startup.
Upload an Excel workbook first.

Required sheets:

- `sections`
- `subjects`
- `teacher_subject_map`
- `teachers`
- `rooms`
- `timeslots`

Optional sheets:

- `other_routines`
- `generated_routine_sample`
- `validation_report`

## Notes

- Chroma persists the vector index in `.chroma/`.
- Chat search is limited to the uploaded workbook.
- The app uses native section keys like `CSE-3-A`.
- There is no section dropdown in the UI. Mention a section like `CSE-3-A` in chat when you want section-specific generation or answers.
- If `GEMINI_API_KEY` is missing or Gemini fails, the workflow falls back to grounded local responses.
- The scheduler is deterministic and constraint-aware; it is a demo generator, not a full optimizer.
- The UI is intentionally chat-first, with workbook replacement, generation, template, and schedule upload actions tucked into the `Tools` expander.
