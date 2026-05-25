import os
import sys

# Dynamic path injection for imports inside the app
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Execute the streamlit_app.py dashboard directly
streamlit_app_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "streamlit_app.py")
if os.path.exists(streamlit_app_path):
    with open(streamlit_app_path, "r", encoding="utf-8") as f:
        code = compile(f.read(), "streamlit_app.py", "exec")
        exec(code, globals())
else:
    import streamlit as st
    st.error("streamlit_app.py not found in root directory.")
