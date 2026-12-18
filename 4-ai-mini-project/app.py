"""Cricket Player Stats Analyst - Streamlit + Pandas + Groq.

All statistics, filters and rankings are computed with pandas.
The AI only (a) turns a question into a filter and (b) writes short text
from numbers that pandas has already computed.
"""
import json
import os
import re

import pandas as pd
import streamlit as st
from groq import Groq

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
MODEL = "openai/gpt-oss-20b"
MIN_MATCHES = 5          # minimum matches to appear in a ranking
TOP_N_LEADERBOARD = 10
MAX_PREVIEW_WORDS = 150
SAMPLE_PATH = os.path.join("data", "player_stats.csv")
DATA_LABEL = "Data as per uploaded file"

TEXT_COLUMNS = ["player", "team", "format"]
NUMERIC_COLUMNS = ["matches", "runs", "strike_rate", "wickets", "economy"]
REQUIRED_COLUMNS = TEXT_COLUMNS + NUMERIC_COLUMNS
METRIC_COLUMNS = ["runs_per_match", "wickets_per_match"]
ALL_COLUMNS = REQUIRED_COLUMNS + METRIC_COLUMNS

ALLOWED_FORMATS = ["T20", "ODI", "Test"]
FORMAT_MAP = {"T20": "T20", "T20I": "T20", "ODI": "ODI", "TEST": "Test", "TESTS": "Test"}
ALLOWED_OPS = ["<", "<=", ">", ">=", "=="]
FILTER_KEYS = ["format", "team", "player", "conditions", "sort_by", "ascending", "top_n"]

NOT_FOUND_MESSAGE = "Player not found in the uploaded file"

# ----------------------------------------------------------------------------
# Prompts (all AI prompts live here)
# ----------------------------------------------------------------------------
FILTER_PROMPT = """You convert a cricket statistics question into a filter for a data table.
You do NOT answer the question. You NEVER give any statistic, ranking or player fact yourself.

Columns in the table: <<COLUMNS>>
Allowed values for the "format" column: <<FORMATS>>
runs_per_match = runs / matches (batting average proxy). wickets_per_match = wickets / matches.

Return ONLY raw JSON. No code fences, no explanation, no extra keys. Use exactly these keys:
{
  "format": "T20" | "ODI" | "Test" | null,
  "team": string | null,
  "player": string | null,
  "conditions": [{"column": <numeric column name>, "op": "<" | "<=" | ">" | ">=" | "==", "value": <number>}],
  "sort_by": <column name> | null,
  "ascending": true | false,
  "top_n": <integer, default 5>
}

Rules:
- Use only the column names listed above.
- "under" / "below" / "less than" means "<". "over" / "above" / "more than" means ">". "at least" means ">=". "at most" means "<=".
- If the question is about bowlers or bowling, always add {"column": "wickets", "op": ">", "value": 0}.
- "best bowler" means sort_by "wickets_per_match" with ascending false.
- "best batter" or "best batsman" means sort_by "runs_per_match" with ascending false.
- "most economical" means sort_by "economy" with ascending true.
- If the question names a player, copy the name into "player" exactly as typed. Do not correct it and do not add anything you know about the player.
- If the question names a team, copy the team name into "team".
- If the question asks for one player ("the best", "who is"), set "top_n" to 1. If it gives a number ("top 3"), use that number.
- If the question is not about this table, return all keys with null, an empty conditions list, ascending false and top_n 5."""

COMPARE_PROMPT = """You are a cricket analyst writing a short comparison of two players.

Use ONLY the numbers given in the user message. Do not use any statistic, record or fact from your own memory.
If something is not in the numbers given, write "not available in the uploaded file".
Do not calculate new numbers (no differences, sums, percentages or ratios). Quote numbers exactly as given.
Do not make personal remarks about the players (no comments on character, age, fitness, looks or private life).

Write 80 to 120 words in plain paragraphs. No bullet points, no numbered lists, no headings.
Cover batting first, then bowling, then one sentence on who has the stronger numbers in each area.
"runs per match" is a batting average proxy, so call it "runs per match"."""

PREVIEW_PROMPT = """You are a cricket writer producing a short match-preview note for two teams.

Use ONLY the facts given in the user message. Do not use any statistic, result, record or fact from your own memory.
If something is not in the facts given, write "not available in the uploaded file".
Do not calculate new numbers (no differences, sums, percentages or ratios). Quote numbers exactly as given.
Do not predict a winner and do not make personal remarks about players.

Write ONE paragraph of 100 to 130 words. Never go over 150 words. No bullet points, no numbered lists, no headings.
Mention each team's key batters and key bowlers by name with their numbers."""


# ----------------------------------------------------------------------------
# Helpers: API key and Groq call
# ----------------------------------------------------------------------------
def get_api_key():
    """Read the Groq key from Streamlit secrets or the environment."""
    try:
        key = st.secrets["GROQ_API_KEY"]  # fails if there is no secrets file
        if key:
            return str(key)
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY")


def call_groq(api_key, system_prompt, user_text, temperature=0.2):
    """Call the Groq model. Returns (text, error_message)."""
    try:
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text},
            ],
            temperature=temperature,
        )
        text = (response.choices[0].message.content or "").strip()
        if not text:
            return None, "The AI returned an empty reply. Please try again."
        return text, None
    except Exception as exc:  # network, key, rate limit, model errors
        return None, f"AI request failed: {exc}"


# ----------------------------------------------------------------------------
# Helpers: loading and cleaning the data
# ----------------------------------------------------------------------------
def load_csv(source):
    """Read a CSV. Returns (dataframe, error_message)."""
    try:
        return pd.read_csv(source), None
    except pd.errors.EmptyDataError:
        return None, "The file is empty."
    except Exception as exc:
        return None, f"The file could not be read as a CSV: {exc}"


def clean_data(raw):
    """Validate and clean the data. Returns (dataframe, warnings, error_message)."""
    warnings = []
    df = raw.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return None, warnings, "Missing required column(s): " + ", ".join(missing)
    df = df[REQUIRED_COLUMNS]
    if df.empty:
        return None, warnings, "The file has column names but no rows."

    # Text columns: strip spaces
    for col in TEXT_COLUMNS:
        df[col] = df[col].fillna("").astype(str).str.strip()
    df["player"] = df["player"].str.replace(r"\s+", " ", regex=True)
    df["team"] = df["team"].str.replace(r"\s+", " ", regex=True)

    # Standardise the format values to T20 / ODI / Test
    df["format"] = (
        df["format"].str.upper().str.replace(" ", "", regex=False).map(FORMAT_MAP)
    )

    # Numeric columns: convert safely
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    bad_format = df["format"].isna()
    bad_name = (df["player"] == "") | (df["team"] == "")
    bad_number = df[NUMERIC_COLUMNS].isna().any(axis=1) | (df[NUMERIC_COLUMNS] < 0).any(axis=1)

    if bad_format.any():
        warnings.append(f"{int(bad_format.sum())} row(s) dropped: unknown format (allowed: T20, ODI, Test).")
    if bad_name.any():
        warnings.append(f"{int(bad_name.sum())} row(s) dropped: blank player or team name.")
    if bad_number.any():
        warnings.append(f"{int(bad_number.sum())} row(s) dropped: missing, non-numeric or negative numbers.")

    df = df[~(bad_format | bad_name | bad_number)].copy()

    # One row = one player in one format
    duplicate = df.duplicated(subset=["player", "format"], keep="first")
    if duplicate.any():
        warnings.append(f"{int(duplicate.sum())} duplicate player/format row(s) dropped (first one kept).")
        df = df[~duplicate].copy()

    if df.empty:
        return None, warnings, "No valid rows are left after cleaning the file."

    # Whole-number columns shown as integers when possible
    for col in ["matches", "runs", "wickets"]:
        if (df[col] % 1 == 0).all():
            df[col] = df[col].astype(int)

    # Computed metrics (NaN = N/A when matches = 0)
    played = df["matches"].where(df["matches"] > 0)
    df["runs_per_match"] = (df["runs"] / played).round(2)
    df["wickets_per_match"] = (df["wickets"] / played).round(2)

    zero = int((df["matches"] == 0).sum())
    if zero:
        warnings.append(f"{zero} row(s) have matches = 0: per-match values are N/A and the rows are left out of rankings.")

    return df.reset_index(drop=True), warnings, None


# ----------------------------------------------------------------------------
# Helpers: rankings (pandas only)
# ----------------------------------------------------------------------------
def batting_rank(df, fmt=None):
    """Batting ranking: matches >= MIN_MATCHES, runs_per_match desc, strike_rate desc."""
    out = df if fmt is None else df[df["format"] == fmt]
    out = out[(out["matches"] >= MIN_MATCHES) & out["runs_per_match"].notna()]
    out = out.sort_values(["runs_per_match", "strike_rate"], ascending=[False, False]).reset_index(drop=True)
    out.insert(0, "rank", range(1, len(out) + 1))
    return out


def bowling_rank(df, fmt=None):
    """Bowling ranking: matches >= MIN_MATCHES and wickets > 0, wickets_per_match desc, economy asc."""
    out = df if fmt is None else df[df["format"] == fmt]
    out = out[(out["matches"] >= MIN_MATCHES) & (out["wickets"] > 0) & out["wickets_per_match"].notna()]
    out = out.sort_values(["wickets_per_match", "economy"], ascending=[False, True]).reset_index(drop=True)
    out.insert(0, "rank", range(1, len(out) + 1))
    return out


# ----------------------------------------------------------------------------
# Helpers: display
# ----------------------------------------------------------------------------
def fmt_num(value):
    """Format a number for text: N/A for missing, no trailing zeros."""
    if pd.isna(value):
        return "N/A"
    return ("%.2f" % float(value)).rstrip("0").rstrip(".")


def show_table(df, columns=None):
    """Show a table with N/A for missing metrics and the data label under it."""
    view = df[columns].copy() if columns else df.copy()
    for col in METRIC_COLUMNS:
        if col in view.columns:
            view[col] = view[col].map(lambda v: "N/A" if pd.isna(v) else f"{v:.2f}")
    st.dataframe(view, hide_index=True)
    st.caption(DATA_LABEL)


# ----------------------------------------------------------------------------
# Helpers: question -> filter JSON -> pandas
# ----------------------------------------------------------------------------
def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def match_name(value, options):
    """Match a name case-insensitively. Returns (matched_name, error_kind)."""
    wanted = re.sub(r"\s+", " ", value).strip().lower()
    exact = [o for o in options if o.lower() == wanted]
    if exact:
        return exact[0], None
    partial = [o for o in options if wanted and wanted in o.lower()]
    if len(partial) == 1:
        return partial[0], None
    if len(partial) > 1:
        return None, "More than one match: " + ", ".join(sorted(partial)[:8])
    return None, "not found"


def parse_filter_json(text, df):
    """Validate the AI's filter. Returns (filter_dict, error_message)."""
    cleaned = re.sub(r"```[a-zA-Z]*", "", text).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        return None, "The AI did not return JSON."
    try:
        data = json.loads(cleaned[start:end + 1])
    except (json.JSONDecodeError, ValueError):
        return None, "The AI returned JSON that could not be read."
    if not isinstance(data, dict):
        return None, "The AI filter is not a JSON object."

    result = {}

    # format
    fmt = data.get("format")
    if fmt is None:
        result["format"] = None
    elif isinstance(fmt, str) and fmt.upper().replace(" ", "") in FORMAT_MAP:
        result["format"] = FORMAT_MAP[fmt.upper().replace(" ", "")]
    else:
        return None, f"Invalid format in the AI filter: {fmt!r}"

    # team
    team = data.get("team")
    if team is None or team == "":
        result["team"] = None
    elif isinstance(team, str):
        matched, problem = match_name(team, sorted(df["team"].unique()))
        if problem == "not found":
            return None, f"Team not found in the uploaded file: {team}"
        if problem:
            return None, f"Team name is not clear. {problem}"
        result["team"] = matched
    else:
        return None, "Invalid team in the AI filter."

    # player
    player = data.get("player")
    if player is None or player == "":
        result["player"] = None
    elif isinstance(player, str):
        matched, problem = match_name(player, sorted(df["player"].unique()))
        if problem == "not found":
            return None, f"{NOT_FOUND_MESSAGE}: {player}"
        if problem:
            return None, f"Player name is not clear. {problem}"
        result["player"] = matched
    else:
        return None, "Invalid player in the AI filter."

    # conditions
    conditions = data.get("conditions") or []
    if not isinstance(conditions, list):
        return None, "Invalid conditions in the AI filter (must be a list)."
    checked = []
    for cond in conditions:
        if not isinstance(cond, dict):
            return None, "Invalid condition in the AI filter."
        column, op, value = cond.get("column"), cond.get("op"), cond.get("value")
        if column not in ALL_COLUMNS:
            return None, f"Unknown column in the AI filter: {column!r}"
        if op not in ALLOWED_OPS:
            return None, f"Operator not allowed in the AI filter: {op!r}"
        if column in TEXT_COLUMNS:
            if not isinstance(value, str) or op != "==":
                return None, f"Text column {column!r} only allows == with a text value."
        elif not is_number(value):
            return None, f"Value for {column!r} must be a number, got {value!r}"
        checked.append({"column": column, "op": op, "value": value})
    result["conditions"] = checked

    # sort_by
    sort_by = data.get("sort_by")
    if sort_by is not None and sort_by not in ALL_COLUMNS:
        return None, f"Unknown sort column in the AI filter: {sort_by!r}"
    result["sort_by"] = sort_by

    # ascending
    ascending = data.get("ascending", False)
    if ascending is None:
        ascending = False
    if not isinstance(ascending, bool):
        return None, "Invalid 'ascending' in the AI filter (must be true or false)."
    result["ascending"] = ascending

    # top_n
    top_n = data.get("top_n", 5)
    if top_n is None:
        top_n = 5
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
        return None, "Invalid 'top_n' in the AI filter (must be a whole number of 1 or more)."
    result["top_n"] = min(top_n, 50)

    if not any([result["format"], result["team"], result["player"], result["conditions"], result["sort_by"]]):
        return None, "The question could not be turned into a filter on this data. Please ask about players, teams, formats or the stats columns."

    return result, None


def apply_filter(df, flt, min_matches_only):
    """Apply a validated filter with pandas only."""
    out = df.copy()
    if min_matches_only:
        out = out[out["matches"] >= MIN_MATCHES]
    if flt["format"]:
        out = out[out["format"] == flt["format"]]
    if flt["team"]:
        out = out[out["team"] == flt["team"]]
    if flt["player"]:
        out = out[out["player"] == flt["player"]]
    for cond in flt["conditions"]:
        column, op, value = cond["column"], cond["op"], cond["value"]
        if column in TEXT_COLUMNS:
            out = out[out[column].str.lower() == str(value).strip().lower()]
        elif op == "<":
            out = out[out[column] < value]
        elif op == "<=":
            out = out[out[column] <= value]
        elif op == ">":
            out = out[out[column] > value]
        elif op == ">=":
            out = out[out[column] >= value]
        else:
            out = out[out[column] == value]
    if flt["sort_by"]:
        out = out.dropna(subset=[flt["sort_by"]])
        out = out.sort_values(flt["sort_by"], ascending=flt["ascending"], kind="mergesort")
    return out.head(flt["top_n"]).reset_index(drop=True)


# ----------------------------------------------------------------------------
# Helpers: facts sent to the AI and the grounding check
# ----------------------------------------------------------------------------
def player_facts(row):
    """One line of pandas-computed facts for one player row."""
    return (
        f"{row['player']} ({row['team']}, {row['format']}): "
        f"matches {fmt_num(row['matches'])}, runs {fmt_num(row['runs'])}, "
        f"strike rate {fmt_num(row['strike_rate'])}, wickets {fmt_num(row['wickets'])}, "
        f"economy {fmt_num(row['economy'])}, runs per match {fmt_num(row['runs_per_match'])}, "
        f"wickets per match {fmt_num(row['wickets_per_match'])}"
    )


def team_facts(df, team, fmt):
    """Pandas-computed facts for one team in one format."""
    squad = df[(df["team"] == team) & (df["format"] == fmt)]
    lines = [
        f"Team: {team} ({fmt})",
        f"Number of players: {len(squad)}",
        f"Total runs: {fmt_num(squad['runs'].sum())}",
        f"Total wickets: {fmt_num(squad['wickets'].sum())}",
    ]
    batters = batting_rank(squad).head(3)
    bowlers = bowling_rank(squad).head(3)

    lines.append(f"Top 3 batters (minimum {MIN_MATCHES} matches, by runs per match):")
    if batters.empty:
        lines.append("- not available in the uploaded file")
    for _, row in batters.iterrows():
        lines.append(
            f"- {row['player']}: runs {fmt_num(row['runs'])}, matches {fmt_num(row['matches'])}, "
            f"runs per match {fmt_num(row['runs_per_match'])}, strike rate {fmt_num(row['strike_rate'])}"
        )

    lines.append(f"Top 3 bowlers (minimum {MIN_MATCHES} matches, by wickets per match):")
    if bowlers.empty:
        lines.append("- not available in the uploaded file")
    for _, row in bowlers.iterrows():
        lines.append(
            f"- {row['player']}: wickets {fmt_num(row['wickets'])}, matches {fmt_num(row['matches'])}, "
            f"wickets per match {fmt_num(row['wickets_per_match'])}, economy {fmt_num(row['economy'])}"
        )
    return "\n".join(lines)


NUMBER_PATTERN = re.compile(r"(?<![A-Za-z\d.])\d+(?:\.\d+)?")


def extract_numbers(text):
    """Pull every number out of a text (T20 is not counted as the number 20)."""
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)  # 1,234 -> 1234
    return NUMBER_PATTERN.findall(text)


def ungrounded_numbers(ai_text, facts_text):
    """Numbers in the AI text that were not in the facts sent to it."""
    allowed = [float(n) for n in extract_numbers(facts_text)]
    missing = []
    for token in extract_numbers(ai_text):
        value = float(token)
        decimals = len(token.split(".")[1]) if "." in token else 0
        found = any(
            abs(a - value) < 1e-9 or abs(round(a, decimals) - value) < 1e-9
            for a in allowed
        )
        if not found and token not in missing:
            missing.append(token)
    return missing


def show_ai_text(text, facts_text):
    """Show AI text, the grounding check result and the data label."""
    st.write(text)
    missing = ungrounded_numbers(text, facts_text)
    if missing:
        st.warning("This number is not in the uploaded file: " + ", ".join(missing))
    else:
        st.success("Grounding check passed: every number in the text was in the data sent to the AI.")
    st.caption(DATA_LABEL)


# ----------------------------------------------------------------------------
# App
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Cricket Player Stats Analyst", page_icon="🏏", layout="wide")
st.title("🏏 Cricket Player Stats Analyst")
st.write(
    "Upload a player statistics file, ask questions in plain English, and get "
    "stat-backed answers, leaderboards, player comparisons and a match-preview note."
)

api_key = get_api_key()
if not api_key:
    st.error(
        "GROQ_API_KEY is missing. Add it to .streamlit/secrets.toml or set it as an "
        "environment variable. AI features are switched off; tables and charts still work."
    )

# ---- 1. Data --------------------------------------------------------------
st.header("1. Data")
st.caption("Required columns: " + ", ".join(REQUIRED_COLUMNS))
uploaded = st.file_uploader("Upload player_stats.csv", type=["csv"])
use_sample = st.checkbox("Use sample data")

if uploaded is not None:
    raw, load_error = load_csv(uploaded)
elif use_sample:
    if not os.path.exists(SAMPLE_PATH):
        st.error(f"Sample file not found at {SAMPLE_PATH}. Run: python generate_data.py")
        st.stop()
    raw, load_error = load_csv(SAMPLE_PATH)
else:
    st.info("Upload a CSV file or tick 'Use sample data' to begin.")
    st.stop()

if load_error:
    st.error(load_error)
    st.stop()

df, data_warnings, data_error = clean_data(raw)
for message in data_warnings:
    st.warning(message)
if data_error:
    st.error(data_error)
    st.stop()

col1, col2, col3 = st.columns(3)
col1.metric("Rows", len(df))
col2.metric("Players", df["player"].nunique())
col3.metric("Teams", df["team"].nunique())
st.caption(DATA_LABEL)

st.subheader("Preview")
show_table(df)
st.caption(
    "runs_per_match = runs / matches. This is a batting average proxy, because the "
    "file has no dismissals column. wickets_per_match = wickets / matches. "
    "N/A is shown when matches = 0."
)

# ---- 2. Leaderboards ------------------------------------------------------
st.header("2. Leaderboards")
st.markdown(
    f"""
**Ranking rules (computed in code, not by AI)**
- A player needs at least **{MIN_MATCHES} matches** in a format to be ranked in it.
- **Batting rank:** highest runs per match first. Ties are broken by higher strike rate.
- **Bowling rank:** only players with at least 1 wicket. Highest wickets per match first. Ties are broken by lower economy.
- Players with 0 matches are left out of all rankings.
"""
)
tabs = st.tabs(ALLOWED_FORMATS)
for tab, fmt in zip(tabs, ALLOWED_FORMATS):
    with tab:
        left, right = st.columns(2)
        with left:
            st.subheader(f"Top {TOP_N_LEADERBOARD} batting - {fmt}")
            top_bat = batting_rank(df, fmt).head(TOP_N_LEADERBOARD)
            if top_bat.empty:
                st.info("No players qualify for this ranking.")
            else:
                show_table(top_bat, ["rank", "player", "team", "matches", "runs", "runs_per_match", "strike_rate"])
        with right:
            st.subheader(f"Top {TOP_N_LEADERBOARD} bowling - {fmt}")
            top_bowl = bowling_rank(df, fmt).head(TOP_N_LEADERBOARD)
            if top_bowl.empty:
                st.info("No players qualify for this ranking.")
            else:
                show_table(top_bowl, ["rank", "player", "team", "matches", "wickets", "wickets_per_match", "economy"])

# ---- 3. Ask a question ----------------------------------------------------
st.header("3. Ask a question")
st.write(
    "The AI only turns your question into a filter. It never sees the rows. "
    "Python applies the filter and shows the result."
)
question = st.text_input("Your question", placeholder="best T20 bowler with economy under 7")
min_only = st.checkbox(f"Only players with at least {MIN_MATCHES} matches", value=True)

if st.button("Get answer", disabled=not api_key):
    st.session_state.pop("qa", None)
    if not question.strip():
        st.warning("Please type a question first.")
    else:
        system_prompt = (
            FILTER_PROMPT
            .replace("<<COLUMNS>>", ", ".join(ALL_COLUMNS))
            .replace("<<FORMATS>>", ", ".join(ALLOWED_FORMATS))
        )
        with st.spinner("Building the filter..."):
            reply, ai_error = call_groq(api_key, system_prompt, "Question: " + question.strip(), temperature=0)
        if ai_error:
            st.error(ai_error)
        else:
            flt, filter_error = parse_filter_json(reply, df)
            if filter_error:
                st.warning(filter_error)
            else:
                st.session_state["qa"] = {"question": question.strip(), "filter": flt}

if not api_key:
    st.caption("Add GROQ_API_KEY to use this feature.")

qa = st.session_state.get("qa")
if qa:
    with st.container(border=True):
        st.markdown(f"**Question:** {qa['question']}")
        st.markdown("**Filter used**")
        st.json(qa["filter"])
        try:
            answer = apply_filter(df, qa["filter"], min_only)
        except Exception as exc:  # e.g. the data changed after the filter was built
            answer = None
            st.warning(f"The filter could not be applied to this data: {exc}")
        if answer is not None:
            st.markdown("**Result**")
            if answer.empty:
                st.warning("No rows match this question in the uploaded file.")
                st.caption(DATA_LABEL)
            else:
                show_table(answer)

# ---- 4. Player comparison -------------------------------------------------
st.header("4. Player comparison")
players = sorted(df["player"].unique())
c1, c2, c3 = st.columns(3)
player_a = c1.selectbox("Player A", players, index=0)
player_b = c2.selectbox("Player B", players, index=min(1, len(players) - 1))
compare_format = c3.selectbox("Format", ALLOWED_FORMATS, key="compare_format")

if player_a == player_b:
    st.info("You picked the same player twice. Choose two different players to compare.")
else:
    row_a = df[(df["player"] == player_a) & (df["format"] == compare_format)]
    row_b = df[(df["player"] == player_b) & (df["format"] == compare_format)]
    missing_players = [p for p, r in [(player_a, row_a), (player_b, row_b)] if r.empty]

    if missing_players:
        for name in missing_players:
            played_in = ", ".join(df[df["player"] == name]["format"].tolist())
            st.warning(
                f"{name} has no {compare_format} row in the uploaded file "
                f"(formats available: {played_in}). No AI comparison was made."
            )
    else:
        pair = pd.concat([row_a, row_b])
        show_table(pair)

        chart_left, chart_right = st.columns(2)
        with chart_left:
            st.markdown("**Batting**")
            batting_chart = pair.set_index("player")[["runs_per_match", "strike_rate"]].T
            st.bar_chart(batting_chart, stack=False)
            st.caption(DATA_LABEL)
        with chart_right:
            st.markdown("**Bowling**")
            bowling_chart = pair.set_index("player")[["wickets_per_match", "economy"]].T
            st.bar_chart(bowling_chart, stack=False)
            st.caption(DATA_LABEL)

        compare_key = f"{player_a}|{player_b}|{compare_format}"
        compare_facts = (
            f"Format: {compare_format}\n"
            + player_facts(row_a.iloc[0]) + "\n"
            + player_facts(row_b.iloc[0])
        )

        if st.button("Write AI comparison", disabled=not api_key):
            with st.spinner("Writing the comparison..."):
                reply, ai_error = call_groq(api_key, COMPARE_PROMPT, compare_facts, temperature=0.3)
            if ai_error:
                st.error(ai_error)
                st.session_state.pop("compare", None)
            else:
                st.session_state["compare"] = {"key": compare_key, "text": reply, "facts": compare_facts}

        if not api_key:
            st.caption("Add GROQ_API_KEY to use this feature.")

        saved = st.session_state.get("compare")
        if saved and saved["key"] == compare_key and saved["facts"] == compare_facts:
            show_ai_text(saved["text"], saved["facts"])
            with st.expander("Numbers sent to the AI"):
                st.text(saved["facts"])
            st.download_button(
                "Download comparison (txt)",
                data=f"{player_a} vs {player_b} ({compare_format})\n\n{saved['text']}\n\n"
                     f"Numbers used:\n{saved['facts']}\n\n{DATA_LABEL}\n",
                file_name="player_comparison.txt",
                mime="text/plain",
            )

# ---- 5. Match preview -----------------------------------------------------
st.header("5. Match-preview note")
teams = sorted(df["team"].unique())
t1, t2, t3 = st.columns(3)
team_a = t1.selectbox("Team A", teams, index=0)
team_b = t2.selectbox("Team B", teams, index=min(1, len(teams) - 1))
preview_format = t3.selectbox("Format", ALLOWED_FORMATS, key="preview_format")

if team_a == team_b:
    st.info("You picked the same team twice. Choose two different teams for a preview.")
else:
    empty_teams = [
        t for t in [team_a, team_b]
        if df[(df["team"] == t) & (df["format"] == preview_format)].empty
    ]
    if empty_teams:
        for name in empty_teams:
            st.warning(f"{name} has no {preview_format} players in the uploaded file. No AI preview was made.")
    else:
        preview_facts = team_facts(df, team_a, preview_format) + "\n\n" + team_facts(df, team_b, preview_format)
        with st.expander("Team facts (computed in code)", expanded=True):
            st.text(preview_facts)
            st.caption(DATA_LABEL)

        preview_key = f"{team_a}|{team_b}|{preview_format}"
        if st.button("Write AI match preview", disabled=not api_key):
            with st.spinner("Writing the preview..."):
                reply, ai_error = call_groq(api_key, PREVIEW_PROMPT, preview_facts, temperature=0.3)
            if ai_error:
                st.error(ai_error)
                st.session_state.pop("preview", None)
            else:
                st.session_state["preview"] = {"key": preview_key, "text": reply, "facts": preview_facts}

        if not api_key:
            st.caption("Add GROQ_API_KEY to use this feature.")

        saved = st.session_state.get("preview")
        if saved and saved["key"] == preview_key and saved["facts"] == preview_facts:
            show_ai_text(saved["text"], saved["facts"])
            word_count = len(saved["text"].split())
            if word_count > MAX_PREVIEW_WORDS:
                st.warning(f"The note is {word_count} words, which is over the {MAX_PREVIEW_WORDS}-word limit.")
            else:
                st.caption(f"Word count: {word_count} (limit {MAX_PREVIEW_WORDS})")
            st.download_button(
                "Download match preview (txt)",
                data=f"{team_a} vs {team_b} ({preview_format})\n\n{saved['text']}\n\n"
                     f"Facts used:\n{saved['facts']}\n\n{DATA_LABEL}\n",
                file_name="match_preview.txt",
                mime="text/plain",
            )

# ---- Responsible AI -------------------------------------------------------
st.divider()
st.info(
    "**Responsible AI note:** Data as per uploaded file. All statistics, filters and "
    "rankings are computed in code. AI writes text only and uses no real-world stats "
    "from memory. Review all AI output before use. Use synthetic data only."
)
