"""
main.py: the ONLY entry point. Two buttons; each one opens its own screen.

  study.py   -> study_page()  (summary / Q&A study guide GUI)
  chatbot.py -> chat_page()   (chatbot GUI)

Keep main.py, study.py and chatbot.py in the same folder.
Run: streamlit run main.py
"""
import streamlit as st

from chatbot import chat_page
from study import study_page

CHAT_GUIDE = (
    "**Choose Chatbot if you want a conversation:**\n"
    "- Talk back and forth: ask, follow up, and ask again (it remembers the recent conversation)\n"
    "- Ask anything, with no upload needed\n"
    "- Optionally add a PDF or an image and ask about it"
)

STUDY_GUIDE = (
    "**Choose Study guide if you want a one-shot result, not a conversation:**\n"
    "- Upload a lecture PDF and get a full summary\n"
    "- Or practice questions and answers, or both\n"
    "- Download the result as a Markdown file"
)


def main() -> None:
    st.set_page_config(page_title="AI Study Assistant", page_icon="📚", layout="centered")
    st.session_state.setdefault("page", None)   # no default: start on the home screen
    page = st.session_state["page"]

    col_chat, col_study = st.columns(2)
    with col_chat:
        if st.button("💬 Chatbot", use_container_width=True,
                     type="primary" if page == "chatbot" else "secondary"):
            st.session_state["page"] = "chatbot"
            st.rerun()
        st.markdown(CHAT_GUIDE)
    with col_study:
        if st.button("📚 Study guide", use_container_width=True,
                     type="primary" if page == "study" else "secondary"):
            st.session_state["page"] = "study"
            st.rerun()
        st.markdown(STUDY_GUIDE)

    if page is None:
        return                      # home screen: only the two buttons and their guides

    st.divider()
    if page == "chatbot":
        chat_page()
    else:
        study_page()

if __name__ == "__main__":
    main()