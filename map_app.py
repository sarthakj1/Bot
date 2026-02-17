import re
import time
from typing import Dict, Any, Optional

import streamlit as st
import folium
from streamlit_folium import st_folium
from geopy.geocoders import Nominatim

from groq import RateLimitError
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage

from langgraph.graph import StateGraph, START, END


# -----------------------------
# 1) Map function (NO tool calling)
# -----------------------------
geolocator = Nominatim(user_agent="langgraph-map-bot")


def show_map(place: str) -> Dict[str, Any]:
    """
    Geocode a place name and return cords for map display.
    """
    place = (place or "").strip()
    if not place:
        return {"ok": False, "error": "Place is empty."}

    try:
        loc = geolocator.geocode(place)
    except Exception as e:
        return {"ok": False, "error": f"Geocoding error: {e}"}

    if not loc:
        return {"ok": False, "error": f"Could not find: {place}"}

    return {
        "ok": True,
        "place": place,
        "lat": loc.latitude,
        "lon": loc.longitude,
        "display_name": loc.address,
    }


# -----------------------------
# 2) Groq LLM (normal chat)
# -----------------------------
# Use a lighter model to reduce rate-limit issues
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.3,
)


def invoke_llm_with_retry(messages, retries: int = 5):
    """
    Retry for Groq 429 rate limits.
    """
    delay = 1.0
    for attempt in range(retries):
        try:
            return llm.invoke(messages)
        except RateLimitError:
            if attempt == retries - 1:
                raise
            time.sleep(delay)
            delay = min(delay * 1.7, 8.0)


# -----------------------------
# 3) Simple map intent detection
# -----------------------------
MAP_PATTERNS = [
    r"\bshow\s+map\s+of\b",
    r"\bmap\s+of\b",
    r"\bshow\s+on\s+map\b",
    r"\bon\s+map\b",
    r"\bwhere\s+is\b",
]


def wants_map(text: str) -> bool:
    t = (text or "").lower().strip()
    if any(re.search(p, t) for p in MAP_PATTERNS):
        return True

    # Optional: if user types only a short place name like "Lucknow"
    # uncomment this if you want automatic map for short messages:
    # if 1 <= len(t.split()) <= 4 and len(t) >= 3:
    #     return True

    return False


def extract_place(text: str) -> Optional[str]:
    """
    Extract place from common prompts like:
    - "show map of Lucknow"
    - "map of Taj Mahal"
    - "where is Delhi show on map"
    """
    t = (text or "").strip()

    # remove typical prefixes
    t = re.sub(r"(?i)^\s*show\s+map\s+of\s+", "", t)
    t = re.sub(r"(?i)^\s*map\s+of\s+", "", t)
    t = re.sub(r"(?i)^\s*where\s+is\s+", "", t)

    # remove typical suffixes
    t = re.sub(r"(?i)\s*(show\s+on\s+map|on\s+map)\s*$", "", t)

    t = t.strip(" ?.\n\t")
    return t if t else None


# -----------------------------
# 4) LangGraph: single router node
# -----------------------------
def router_node(state: dict):
    """
    State keys:
      - messages: list of HumanMessage/AIMessage
      - map_data: optional dict returned by show_map()
    """
    messages = state.get("messages", [])
    last_user = next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)
    user_text = last_user.content if last_user else ""

    # If user wants map -> geocode and return map_data + assistant message
    if wants_map(user_text):
        place = extract_place(user_text) or user_text
        data = show_map(place)

        if data.get("ok"):
            assistant = AIMessage(content=f"🗺️ Showing map for **{data['place']}**")
        else:
            assistant = AIMessage(content=f"⚠️ {data.get('error', 'Could not show map.')}")

        return {"messages": [assistant], "map_data": data}

    # Otherwise normal chat
    response = invoke_llm_with_retry(messages)
    return {"messages": [response]}


graph = StateGraph(dict)
graph.add_node("router", router_node)
graph.add_edge(START, "router")
graph.add_edge("router", END)
app = graph.compile()


# -----------------------------
# 5) Streamlit UI
# -----------------------------
st.set_page_config(page_title="Chatbot", layout="wide")
st.title("🗺 Sarthak's Chatbot")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "map_data" not in st.session_state:
    st.session_state.map_data = None
if "last_user_text" not in st.session_state:
    st.session_state.last_user_text = None

with st.sidebar:
    st.markdown("### Try:")
    st.markdown("- **show map of Lucknow**")
    st.markdown("- **map of Taj Mahal**")
    st.markdown("- **where is Mumbai show on map**")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.session_state.map_data = None
        st.session_state.last_user_text = None
        st.rerun()

# Show chat history
for msg in st.session_state.messages:
    if isinstance(msg, HumanMessage):
        st.chat_message("user").write(msg.content)
    elif isinstance(msg, AIMessage):
        st.chat_message("assistant").write(msg.content)

# Input
user_text = st.chat_input("Type here… (e.g., 'show population of Delhi')")

if user_text:
    # prevent accidental duplicate submits on rerun
    if user_text == st.session_state.last_user_text:
        st.stop()
    st.session_state.last_user_text = user_text

    st.session_state.messages.append(HumanMessage(content=user_text))

    payload = {
        "messages": st.session_state.messages,
        "map_data": st.session_state.map_data,
    }

    try:
        result = app.i(payload)
    except RateLimitError:
        st.warning("Rate limit hit. Please wait a few seconds and try again.")
        st.stop()

    # Update session state
    st.session_state.messages = result.get("messages", st.session_state.messages)
    if result.get("map_data") is not None:
        st.session_state.map_data = result["map_data"]

    # Show latest assistant message
    last_ai = next((m for m in reversed(st.session_state.messages) if isinstance(m, AIMessage)), None)
    if last_ai:
        st.chat_message("assistant").write(last_ai.content)

# Map display
data = st.session_state.map_data
if isinstance(data, dict) and data.get("ok"):
    st.subheader("📍 Map")
    st.caption(data.get("display_name", data.get("place", "")))

    m = folium.Map(location=[data["lat"], data["lon"]], zoom_start=12)
    folium.Marker(
        [data["lat"], data["lon"]],
        tooltip=data.get("place", "Location")
    ).add_to(m)

    st_folium(m, width=900, height=500)
