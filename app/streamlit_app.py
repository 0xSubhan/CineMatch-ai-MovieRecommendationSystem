"""CineMatch Streamlit Web Application — Modern Dark Cinema UI."""

from __future__ import annotations

import html
import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import pandas as pd
import streamlit as st

from cinematch import config
from cinematch.engine import CineMatch, GroupResult, Rec
from cinematch.posters import resolve_posters_batch

st.set_page_config(page_title="CineMatch", page_icon="🎬", layout="wide")


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background: radial-gradient(circle at 20% 0%, #1b2238 0%, #0b0f19 48%);
        }
        .cm-hero {
            background: linear-gradient(135deg, rgba(229,9,20,0.16), rgba(245,197,24,0.08));
            border: 1px solid rgba(255,255,255,0.10);
            border-radius: 16px;
            padding: 20px 24px;
            margin-bottom: 18px;
        }
        .cm-hero h1 {
            margin: 0;
            font-size: 2.0rem;
            letter-spacing: -0.02em;
            color: #F8FAFC;
        }
        .cm-hero p {
            margin: 6px 0 12px 0;
            color: #CBD5E1;
            font-size: 0.98rem;
        }
        .cm-pill-row { display: flex; flex-wrap: wrap; gap: 8px; }
        .cm-pill {
            background: rgba(255,255,255,0.07);
            border: 1px solid rgba(255,255,255,0.12);
            color: #E2E8F0;
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 500;
        }
        .cm-card {
            display: flex;
            gap: 16px;
            background: rgba(20, 26, 41, 0.92);
            border: 1px solid rgba(255,255,255,0.09);
            border-radius: 14px;
            padding: 14px;
            margin-bottom: 14px;
            min-height: 210px;
            box-shadow: 0 8px 24px rgba(0,0,0,0.28);
        }
        .cm-poster-wrap {
            flex: 0 0 116px;
            height: 174px;
            border-radius: 10px;
            overflow: hidden;
            background: linear-gradient(155deg, #1e293b, #0f172a);
            border: 1px solid rgba(255,255,255,0.10);
            position: relative;
        }
        .cm-poster-img {
            width: 116px;
            height: 174px;
            object-fit: cover;
            display: block;
        }
        .cm-poster-fallback {
            width: 116px;
            height: 174px;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            text-align: center;
            padding: 8px;
            background: linear-gradient(155deg, #271a2e, #111827);
            color: #E2E8F0;
        }
        .cm-poster-fallback .init {
            font-size: 1.5rem;
            font-weight: 700;
            color: #F5C518;
            margin-bottom: 6px;
        }
        .cm-poster-fallback .ttl {
            font-size: 0.72rem;
            line-height: 1.2;
            color: #CBD5E1;
        }
        .cm-body { flex: 1; min-width: 0; display: flex; flex-direction: column; justify-content: space-between; }
        .cm-title-row { display: flex; align-items: baseline; gap: 8px; flex-wrap: wrap; }
        .cm-rank {
            background: #E50914;
            color: #fff;
            font-size: 0.72rem;
            font-weight: 700;
            padding: 2px 7px;
            border-radius: 6px;
        }
        .cm-title { font-size: 1.08rem; font-weight: 700; color: #F8FAFC; }
        .cm-year { font-size: 0.92rem; color: #94A3B8; }
        .cm-genres { display: flex; flex-wrap: wrap; gap: 5px; margin: 7px 0; }
        .cm-genre {
            background: rgba(99, 102, 241, 0.16);
            border: 1px solid rgba(129, 140, 248, 0.28);
            color: #C7D2FE;
            padding: 2px 8px;
            border-radius: 999px;
            font-size: 0.73rem;
        }
        .cm-score-row { display: flex; align-items: center; gap: 8px; margin: 4px 0 8px 0; }
        .cm-bar-bg {
            flex: 1;
            height: 7px;
            border-radius: 999px;
            background: rgba(255,255,255,0.09);
            overflow: hidden;
        }
        .cm-bar-fill {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #E50914, #F5C518);
        }
        .cm-score-txt { font-size: 0.78rem; font-weight: 600; color: #F5C518; white-space: nowrap; }
        .cm-reason {
            background: rgba(255,255,255,0.04);
            border-left: 3px solid #F5C518;
            border-radius: 0 8px 8px 0;
            padding: 7px 10px;
            font-size: 0.82rem;
            line-height: 1.38;
            color: #E2E8F0;
        }
        .cm-friend-row { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
        .cm-friend-chip {
            background: rgba(16, 185, 129, 0.14);
            border: 1px solid rgba(52, 211, 153, 0.30);
            color: #A7F3D0;
            padding: 2px 8px;
            border-radius: 8px;
            font-size: 0.74rem;
        }
        .cm-spotlight {
            display: flex;
            gap: 16px;
            align-items: center;
            background: rgba(30, 41, 59, 0.55);
            border: 1px solid rgba(255,255,255,0.10);
            border-radius: 14px;
            padding: 14px 18px;
            margin: 10px 0 14px 0;
        }
        .cm-taste-card {
            background: rgba(20, 26, 41, 0.92);
            border: 1px solid rgba(255,255,255,0.09);
            border-radius: 14px;
            padding: 14px 16px;
            margin-bottom: 14px;
        }
        .cm-taste-hdr { font-size: 0.96rem; font-weight: 700; color: #F8FAFC; margin-bottom: 10px; }
        .cm-taste-row { margin-bottom: 8px; }
        .cm-taste-lbl { display: flex; justify-content: space-between; font-size: 0.80rem; color: #E2E8F0; margin-bottom: 3px; }
        .cm-taste-bg { height: 7px; border-radius: 999px; background: rgba(255,255,255,0.08); overflow: hidden; }
        .cm-taste-fill { height: 100%; border-radius: 999px; }

        /* Artsy Editorial Cinema Sidebar */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #161022 0%, #0d101b 52%, #19101c 100%);
            border-right: 1px solid rgba(245, 197, 24, 0.18);
        }
        section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
            padding-top: 1.1rem;
        }
        .cm-sb-marquee {
            position: relative;
            background: linear-gradient(145deg, rgba(229,9,20,0.20), rgba(245,197,24,0.10));
            border: 1px solid rgba(245, 197, 24, 0.28);
            border-radius: 14px;
            padding: 16px 14px;
            margin-bottom: 16px;
            overflow: hidden;
            box-shadow: 0 10px 26px rgba(0, 0, 0, 0.42);
        }
        .cm-sb-sprockets {
            height: 7px;
            margin: -16px -14px 12px -14px;
            background: repeating-linear-gradient(
                90deg,
                rgba(245,197,24,0.45) 0px,
                rgba(245,197,24,0.45) 8px,
                transparent 8px,
                transparent 16px
            );
            opacity: 0.65;
        }
        .cm-sb-eyebrow {
            font-size: 0.66rem;
            letter-spacing: 0.18em;
            text-transform: uppercase;
            color: #F5C518;
            font-weight: 700;
            margin-bottom: 4px;
        }
        .cm-sb-brand {
            font-family: Georgia, "Times New Roman", serif;
            font-size: 1.65rem;
            font-weight: 700;
            color: #FAF5FF;
            letter-spacing: -0.01em;
            line-height: 1.1;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .cm-sb-tagline {
            font-style: italic;
            font-family: Georgia, serif;
            font-size: 0.78rem;
            color: #CBD5E1;
            margin-top: 6px;
        }
        .cm-sb-kicker {
            font-size: 0.68rem;
            letter-spacing: 0.16em;
            text-transform: uppercase;
            color: #F5C518;
            font-weight: 700;
            margin: 12px 0 6px 2px;
            opacity: 0.9;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] {
            gap: 8px;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label {
            background: rgba(255, 255, 255, 0.035);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 12px;
            padding: 10px 12px !important;
            transition: all 0.18s ease;
            cursor: pointer;
            width: 100%;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
            background: rgba(245, 197, 24, 0.08);
            border-color: rgba(245, 197, 24, 0.40);
            transform: translateX(2px);
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
            background: linear-gradient(120deg, rgba(229,9,20,0.28), rgba(245,197,24,0.16));
            border-color: rgba(245, 197, 24, 0.68);
            box-shadow: inset 3px 0 0 #F5C518, 0 6px 16px rgba(0, 0, 0, 0.32);
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {
            display: none;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label p {
            font-size: 0.90rem;
            font-weight: 600;
            color: #F1F5F9;
        }
        .cm-sb-ticket {
            background: rgba(255, 255, 255, 0.03);
            border: 1px dashed rgba(245, 197, 24, 0.30);
            border-radius: 12px;
            padding: 10px 12px;
            margin-top: 10px;
            font-size: 0.76rem;
            color: #CBD5E1;
            line-height: 1.4;
        }
        .cm-sb-ticket strong { color: #F5C518; }
        .cm-like-badge {
            display: inline-block;
            background: rgba(16, 185, 129, 0.18);
            border: 1px solid rgba(52, 211, 153, 0.42);
            color: #6EE7B7;
            font-size: 0.75rem;
            font-weight: 700;
            padding: 2px 8px;
            border-radius: 999px;
            margin-right: 6px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def get_engine() -> CineMatch:
    """Load pre-trained CineMatch artifacts once per server session."""
    return CineMatch.load()


@st.cache_data(ttl=86400, show_spinner=False)
def get_resolved_posters(items: tuple[tuple[str, int | None, str | None], ...]) -> list[str | None]:
    """Resolve and cache working poster URLs across Streamlit reruns."""
    return resolve_posters_batch(list(items))


def _poster_html(title: str, year: int | None, poster_url: str | None) -> str:
    words = [w[0].upper() for w in title.split() if w][:2]
    initials = html.escape("".join(words) or "CM")
    safe_title = html.escape(title[:28])
    yr_txt = f" ({year})" if year else ""
    fallback = (
        f'<div class="cm-poster-fallback">'
        f'<div class="init">{initials}</div>'
        f'<div class="ttl">{safe_title}{yr_txt}</div>'
        f"</div>"
    )
    if not poster_url:
        return f'<div class="cm-poster-wrap">{fallback}</div>'

    safe_url = html.escape(poster_url, quote=True)
    hidden_fb = fallback.replace('class="cm-poster-fallback"', 'class="cm-poster-fallback" style="display:none;"')
    return (
        f'<div class="cm-poster-wrap">'
        f'<img class="cm-poster-img" src="{safe_url}" alt="{safe_title}" '
        f'onerror="this.style.display=\'none\'; this.nextElementSibling.style.display=\'flex\';" />'
        f"{hidden_fb}"
        f"</div>"
    )


def _card_html(rank: int, rec: Rec, poster_url: str | None, show_friends: bool = False) -> str:
    safe_title = html.escape(rec.title)
    year_html = f'<span class="cm-year">({rec.year})</span>' if rec.year else ""
    genres_html = "".join(f'<span class="cm-genre">{html.escape(g)}</span>' for g in rec.genres[:4])
    pct = int(round(min(max(float(rec.score), 0.0), 1.0) * 100))
    safe_reason = html.escape(rec.reason)

    friends_html = ""
    if show_friends and "per_friend" in rec.extra:
        chips = "".join(
            f'<span class="cm-friend-chip">{html.escape(name)}: {int(round(val * 100))}%</span>'
            for name, val in rec.extra["per_friend"].items()
        )
        friends_html = f'<div class="cm-friend-row">{chips}</div>'

    like_badge = ""
    if "like_prob" in rec.extra:
        like_pct = int(round(float(rec.extra["like_prob"]) * 100))
        like_badge = f'<span class="cm-like-badge">🎯 Likely to like: {like_pct}%</span>'

    return (
        f'<div class="cm-card">'
        f"{_poster_html(rec.title, rec.year, poster_url)}"
        f'<div class="cm-body">'
        f"<div>"
        f'<div class="cm-title-row"><span class="cm-rank">#{rank}</span>'
        f'<span class="cm-title">{safe_title}</span>{year_html}</div>'
        f'<div class="cm-genres">{genres_html}</div>'
        f'<div class="cm-score-row">'
        f'<div class="cm-bar-bg"><div class="cm-bar-fill" style="width:{pct}%;"></div></div>'
        f'<span class="cm-score-txt">{pct}% match</span>'
        f"</div>"
        f"</div>"
        f'<div><div class="cm-reason">{like_badge}<b>Why this?</b> {safe_reason}</div>{friends_html}</div>'
        f"</div>"
        f"</div>"
    )


def _render_results(recs: list[Rec], show_friends: bool = False, cols_per_row: int = 2) -> None:
    if not recs:
        st.info("No matching movies found. Try adjusting your query or filters.")
        return

    poster_keys = tuple((r.title, r.year, r.poster_url) for r in recs)
    with st.spinner("Fetching movie posters…"):
        posters = get_resolved_posters(poster_keys)

    for start in range(0, len(recs), cols_per_row):
        cols = st.columns(cols_per_row, gap="medium")
        for offset, col in enumerate(cols):
            pos = start + offset
            if pos >= len(recs):
                break
            with col:
                st.markdown(
                    _card_html(pos + 1, recs[pos], posters[pos], show_friends=show_friends),
                    unsafe_allow_html=True,
                )


def _mode_search(engine: CineMatch, k: int, gems: bool, lam: float) -> None:
    st.subheader("🔎 Search by Description")
    st.caption("Describe the mood, plot, or themes you want to watch in plain English.")

    examples = [
        "a slow, emotional film about friendship",
        "space adventure with robots",
        "dark crime thriller with a twist",
        "feel-good animated movie for the whole family",
    ]
    cols = st.columns(len(examples))
    clicked_example = None
    for col, ex in zip(cols, examples):
        if col.button(ex, use_container_width=True):
            st.session_state["search_query"] = ex
            clicked_example = ex

    query = st.text_input(
        "Describe what you're in the mood for",
        key="search_query",
        placeholder="e.g. a quiet drama about second chances",
    )
    run_btn = st.button("Search Movies", type="primary", disabled=not bool((query or "").strip()))

    active_query = clicked_example or (query if run_btn else None)
    if active_query:
        try:
            with st.spinner("Searching semantic movie space…"):
                recs = engine.search(active_query, k=k, gems=gems, lam=lam)
            _render_results(recs)
        except Exception as exc:
            st.warning(str(exc))


def _mode_similar(engine: CineMatch, options: list[tuple[int, str]], k: int, gems: bool, lam: float) -> None:
    st.subheader("🎞️ Similar to a Movie I Like")
    label_map = dict(options)
    selected = st.selectbox(
        "Choose a movie you enjoyed",
        options=[idx for idx, _ in options],
        format_func=lambda idx: label_map.get(idx, str(idx)),
        key="similar_movie_pick",
    )
    if selected is not None:
        info = engine.movie_info(int(selected))
        raw_poster = engine.movies.iloc[int(selected)]["poster_path"]
        tmdb_url = f"https://image.tmdb.org/t/p/w185{raw_poster}" if str(raw_poster).startswith("/") else None
        resolved = get_resolved_posters(((info["title"], info["year"], tmdb_url),))[0]
        genres_html = "".join(f'<span class="cm-genre">{html.escape(g)}</span>' for g in info["genres"][:4])
        dir_txt = html.escape(info["director"] or "Unknown")
        cast_txt = html.escape(", ".join(info["cast"][:3]) or "N/A")
        st.markdown(
            f'<div class="cm-spotlight">'
            f"{_poster_html(info['title'], info['year'], resolved)}"
            f"<div><div class='cm-title'>{html.escape(info['label'])}</div>"
            f"<div class='cm-genres'>{genres_html}</div>"
            f"<div style='color:#CBD5E1;font-size:0.86rem;'><b>Director:</b> {dir_txt} &nbsp;|&nbsp; <b>Cast:</b> {cast_txt}</div>"
            f"</div></div>",
            unsafe_allow_html=True,
        )

    if st.button("Find Similar Movies", type="primary", disabled=selected is None):
        try:
            recs = engine.similar(int(selected), k=k, gems=gems, lam=lam)
            _render_results(recs)
        except Exception as exc:
            st.warning(str(exc))


def _render_taste_bars(taste: dict[str, pd.DataFrame]) -> None:
    """Render Top Genres, Directors, and Actors using lightweight HTML bars (no pyarrow dependency)."""
    t_cols = st.columns(3, gap="medium")
    specs = [
        ("Top Genres", "genres", "linear-gradient(90deg, #E50914, #F5C518)"),
        ("Top Directors", "directors", "linear-gradient(90deg, #10B981, #34D399)"),
        ("Top Actors", "actors", "linear-gradient(90deg, #6366F1, #A78BFA)"),
    ]
    for col, (title, key, grad) in zip(t_cols, specs):
        df = taste.get(key)
        rows_html = ""
        if df is not None and not df.empty:
            max_sc = max(float(df["score"].max()), 1e-6)
            for row in df.itertuples(index=False):
                pct = int(round(100.0 * float(row.score) / max_sc))
                safe_name = html.escape(str(row.name))
                rows_html += (
                    f'<div class="cm-taste-row">'
                    f'<div class="cm-taste-lbl"><span>{safe_name}</span><span>{float(row.score):.1f}</span></div>'
                    f'<div class="cm-taste-bg"><div class="cm-taste-fill" style="width:{pct}%;background:{grad};"></div></div>'
                    f"</div>"
                )
        else:
            rows_html = '<div style="color:#94A3B8;font-size:0.82rem;">Not enough data</div>'
        with col:
            st.markdown(
                f'<div class="cm-taste-card"><div class="cm-taste-hdr">{title}</div>{rows_html}</div>',
                unsafe_allow_html=True,
            )


def _mode_profile(engine: CineMatch, picker_options: list[tuple[int, str]], k: int, gems: bool, lam: float) -> None:
    st.subheader("✨ Create My Profile")
    st.caption("Rate 5 to 10 movies for instant personalised hybrid recommendations and your taste breakdown.")

    if "profile_ratings" not in st.session_state:
        st.session_state["profile_ratings"] = {}

    label_map = dict(picker_options)
    col1, col2, col3 = st.columns([3, 2, 1])
    with col1:
        pick_idx = st.selectbox(
            "Movie to rate",
            options=[idx for idx, _ in picker_options],
            format_func=lambda idx: label_map.get(idx, str(idx)),
            key="profile_picker",
        )
    with col2:
        rating_val = st.slider("Your rating", 0.5, 5.0, 4.0, step=0.5, key="profile_slider")
    with col3:
        st.write("")
        if st.button("Add Rating", disabled=len(st.session_state["profile_ratings"]) >= 10, use_container_width=True):
            st.session_state["profile_ratings"][int(pick_idx)] = float(rating_val)

    current: dict[int, float] = st.session_state["profile_ratings"]
    if current:
        st.markdown(f"**Rated Movies ({len(current)}/10)**")
        for idx in list(current.keys()):
            r_col1, r_col2 = st.columns([6, 1])
            r_col1.write(f"★ **{current[idx]:.1f}** — {label_map.get(idx, engine.movie_info(idx)['label'])}")
            if r_col2.button("✕", key=f"rm_{idx}", help="Remove rating"):
                del st.session_state["profile_ratings"][idx]
                st.rerun()

    can_run = len(current) >= 5
    if not can_run:
        st.info(f"Add {5 - len(current)} more rating(s) to unlock personalised picks.")

    if st.button("Get My Picks", type="primary", disabled=not can_run):
        try:
            res = engine.profile(current, k=k, gems=gems, lam=lam)
            if res.taste:
                st.markdown("### Your Taste Profile")
                _render_taste_bars(res.taste)
            st.markdown("### Recommended for You")
            _render_results(res.recs)
        except Exception as exc:
            st.warning(str(exc))


def _render_group_result(res: GroupResult, cols_per_row: int = 2) -> None:
    fair = res.fairness
    m1, m2, m3 = st.columns(3)
    m1.metric("Min Friend Match", f"{int(round(fair['min'] * 100))}%")
    m2.metric("Score Spread", f"{fair['spread']:.2f}")
    m3.metric("Fairness Verdict", str(fair["label"]))
    st.progress(min(max(float(fair["min"]), 0.0), 1.0), text=f"Worst-off friend satisfaction: {int(round(fair['min'] * 100))}%")
    _render_results(res.recs, show_friends=True, cols_per_row=cols_per_row)


def _mode_group(engine: CineMatch, options: list[tuple[int, str]], gems: bool, lam: float) -> None:
    st.subheader("🍿 Group Mode")
    st.caption("Pick each friend's favourite movie and find films the whole group will enjoy.")

    n_friends = int(st.number_input("Number of friends", min_value=config.GROUP_MIN, max_value=config.GROUP_MAX, value=3, step=1))
    label_map = dict(options)
    picks: dict[str, int] = {}
    friend_cols = st.columns(min(n_friends, 3))
    for i in range(n_friends):
        with friend_cols[i % min(n_friends, 3)]:
            raw_name = st.text_input(f"Friend {i + 1}", value=f"Friend {i + 1}", key=f"g_name_{i}").strip() or f"Friend {i + 1}"
            name = f"{raw_name} ({i + 1})" if raw_name in picks else raw_name
            movie_idx = st.selectbox(
                f"{name}'s favourite",
                options=[idx for idx, _ in options],
                index=min(i * 10, len(options) - 1),
                format_func=lambda idx: label_map.get(idx, str(idx)),
                key=f"g_movie_{i}",
            )
            picks[name] = int(movie_idx)

    c_strat, c_cmp = st.columns([3, 1])
    with c_strat:
        strat_label = st.radio(
            "Group consensus strategy",
            options=["Least Misery (nobody hates it)", "Average (best overall)"],
            horizontal=True,
        )
    with c_cmp:
        st.write("")
        compare_both = st.checkbox("Compare both")

    strategy = "least_misery" if strat_label.startswith("Least") else "average"
    if st.button("Find Group Picks", type="primary"):
        try:
            if compare_both:
                col_l, col_r = st.columns(2, gap="large")
                with col_l:
                    st.markdown("### Least Misery")
                    _render_group_result(engine.group(picks, strategy="least_misery", k=5, gems=gems, lam=lam), cols_per_row=1)
                with col_r:
                    st.markdown("### Average")
                    _render_group_result(engine.group(picks, strategy="average", k=5, gems=gems, lam=lam), cols_per_row=1)
            else:
                _render_group_result(engine.group(picks, strategy=strategy, k=5, gems=gems, lam=lam), cols_per_row=2)
        except Exception as exc:
            st.warning(str(exc))


def _mode_will_i_like(engine: CineMatch, options: list[tuple[int, str]]) -> None:
    st.subheader("🎯 Will I Like It?")
    st.caption("Check the predicted chance you will like any movie based on your rated profile.")

    current: dict[int, float] = st.session_state.get("profile_ratings", {})
    if len(current) < 5:
        st.info(
            f"You currently have **{len(current)}** rated movie(s). "
            "Please go to **✨ Create My Profile** and rate at least **5 movies** first."
        )
        return

    label_map = dict(options)
    selected = st.selectbox(
        "Search or choose any movie to evaluate",
        options=[idx for idx, _ in options],
        format_func=lambda idx: label_map.get(idx, str(idx)),
        key="will_like_pick",
    )
    if selected is not None:
        info = engine.movie_info(int(selected))
        raw_poster = engine.movies.iloc[int(selected)]["poster_path"]
        tmdb_url = f"https://image.tmdb.org/t/p/w185{raw_poster}" if str(raw_poster).startswith("/") else None
        resolved = get_resolved_posters(((info["title"], info["year"], tmdb_url),))[0]
        genres_html = "".join(f'<span class="cm-genre">{html.escape(g)}</span>' for g in info["genres"][:4])
        dir_txt = html.escape(info["director"] or "Unknown")
        st.markdown(
            f'<div class="cm-spotlight">'
            f"{_poster_html(info['title'], info['year'], resolved)}"
            f"<div><div class='cm-title'>{html.escape(info['label'])}</div>"
            f"<div class='cm-genres'>{genres_html}</div>"
            f"<div style='color:#CBD5E1;font-size:0.86rem;'><b>Director:</b> {dir_txt}</div>"
            f"</div></div>",
            unsafe_allow_html=True,
        )

    if st.button("Predict Chance I'll Like It", type="primary", disabled=selected is None):
        try:
            res = engine.predict_like(current, int(selected))
            prob = float(res["prob"])
            pct = int(round(prob * 100))
            verdict = str(res["verdict"])
            st.progress(min(max(prob, 0.0), 1.0), text=f"Predicted chance you will like it: {pct}%")
            c1, c2 = st.columns(2)
            c1.metric("Predicted Chance You Will Like It", f"{pct}%")
            c2.metric("Verdict", verdict)
            st.markdown("**Why this prediction?**")
            for reason in res["reasons"]:
                st.markdown(f"- {reason}")
            st.info("Note: This is an estimate generated from your current ratings and historical viewer patterns.")
        except Exception as exc:
            st.warning(str(exc))


def main() -> None:
    _inject_styles()
    engine = get_engine()
    all_options = engine.popular_for_rating(n=len(engine.movies))
    picker_options = engine.popular_for_rating(n=1500)

    with st.sidebar:
        st.markdown(
            """
            <div class="cm-sb-marquee">
                <div class="cm-sb-sprockets"></div>
                <div class="cm-sb-eyebrow">Curated Cinema Salon</div>
                <div class="cm-sb-brand">
                    <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#F5C518" stroke-width="1.8">
                        <circle cx="12" cy="12" r="9"/>
                        <circle cx="12" cy="12" r="2.2" fill="#E50914" stroke="none"/>
                        <circle cx="12" cy="6.8" r="1.3" fill="#F5C518" stroke="none"/>
                        <circle cx="12" cy="17.2" r="1.3" fill="#F5C518" stroke="none"/>
                        <circle cx="6.8" cy="12" r="1.3" fill="#F5C518" stroke="none"/>
                        <circle cx="17.2" cy="12" r="1.3" fill="#F5C518" stroke="none"/>
                    </svg>
                    <span>CineMatch</span>
                </div>
                <div class="cm-sb-tagline">“Every film, explained like a critic.”</div>
            </div>
            <div class="cm-sb-kicker">Screening Rooms</div>
            """,
            unsafe_allow_html=True,
        )
        mode = st.radio(
            "Navigation",
            [
                "🔎 Search by Description",
                "🎞️ Similar to a Movie",
                "✨ Create My Profile",
                "🎯 Will I Like It?",
                "🍿 Group Mode",
            ],
            label_visibility="collapsed",
        )
        st.markdown('<div class="cm-sb-kicker">Curation Dial</div>', unsafe_allow_html=True)
        k = 5 if mode.endswith("Group Mode") else int(st.slider("Results to show", 3, 20, 10))
        gems = st.toggle("💎 Hidden Gems", value=False, help="Surface acclaimed indie & lesser-known cinema.")
        lam = float(st.slider("Hidden Gems strength (λ)", 0.0, 1.0, config.DEFAULT_LAMBDA, 0.05)) if gems else config.DEFAULT_LAMBDA
        st.markdown(
            f"""
            <div class="cm-sb-ticket">
                <strong>NOW SHOWING</strong><br/>
                {len(engine.movies):,} films indexed across SBERT embeddings, TF-IDF metadata, and collaborative filtering (α={engine.alpha:.1f}).
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander("Director's Notes"):
            st.write(
                "CineMatch pairs Sentence-BERT natural-language search, weighted TF-IDF metadata, "
                "Item-Item collaborative filtering, Group Least-Misery fairness, and Hidden Gems re-ranking."
            )

    st.markdown(
        f"""
        <div class="cm-hero">
            <h1>🎬 CineMatch</h1>
            <p>Explainable hybrid movie recommendations tailored to your mood, taste profile, or group.</p>
            <div class="cm-pill-row">
                <span class="cm-pill">{len(engine.movies):,} Movies</span>
                <span class="cm-pill">Sentence-BERT Search</span>
                <span class="cm-pill">Hybrid CF + TF-IDF (α={engine.alpha:.1f})</span>
                <span class="cm-pill">Group Fairness</span>
                <span class="cm-pill">{"💎 Hidden Gems ON" if gems else "Standard Ranking"}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if mode.startswith("🔎"):
        _mode_search(engine, k=k, gems=gems, lam=lam)
    elif mode.startswith("🎞️"):
        _mode_similar(engine, options=all_options, k=k, gems=gems, lam=lam)
    elif mode.startswith("✨"):
        _mode_profile(engine, picker_options=picker_options, k=k, gems=gems, lam=lam)
    elif mode.startswith("🎯"):
        _mode_will_i_like(engine, options=all_options)
    else:
        _mode_group(engine, options=all_options, gems=gems, lam=lam)

    st.divider()
    st.caption("CineMatch • BSSE Sem 5 AI Project • Team CineMatch")


if __name__ == "__main__":
    main()
