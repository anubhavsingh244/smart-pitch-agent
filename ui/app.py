"""Streamlit Advisor UI.

Placeholder until task group 15: customer selection, pitch generation, source review, and
approval are added once the REST and GraphQL APIs exist.
"""

import os

import streamlit as st

st.set_page_config(page_title="Smart Pitch Agent", layout="wide")
st.title("Smart Pitch Agent")
st.info("The advisor workflow UI is not built yet (task group 15).")
st.caption(f"API: {os.environ.get('API_BASE_URL', 'http://localhost:8000')}")
