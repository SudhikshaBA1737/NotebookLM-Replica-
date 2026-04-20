from __future__ import annotations

from pathlib import Path

import streamlit as st

from utils.helpers import combine_markdown_files


def render_notes_panel(notes_dir: Path) -> None:
    st.subheader("Saved Notes")
    note_files = sorted(notes_dir.glob("*.md"), reverse=True)

    if not note_files:
        st.info("Saved notes will appear here.")
        return

    bundled_notes = combine_markdown_files(note_files)
    st.download_button(
        "Download All Notes",
        data=bundled_notes,
        file_name="all_notes.md",
        mime="text/markdown",
        use_container_width=True,
    )

    for note_file in note_files:
        with st.expander(note_file.stem, expanded=False):
            st.markdown(note_file.read_text(encoding="utf-8"))
