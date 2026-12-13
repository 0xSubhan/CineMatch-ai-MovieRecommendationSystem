"""CineMatch Streamlit Web Application."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from cinematch import config
from cinematch.engine import CineMatch, Rec

st.set_page_config(page_title="CineMatch", page_icon="🎬", layout="wide")


@st.cache_resource
def get_engine() -> CineMatch:
    """Load pre-trained CineMatch artifacts once per server session."""
    return CineMatch.load()


def _render_card(rec: Rec, show_group_table: bool = False) -> None:
    with st.container(border=True):
        col_img, col_body = st.columns([1, 4])
        with col_img:
            if rec.poster_url:
                st.image(rec.poster_url, width=120)
            else:
                st.markdown("🎬\n\n*No poster*")
        with col_body:
            year_txt = f" ({rec.year})" if rec.year else ""
            st.markdown(f"### {rec.title}{year_txt}")
            if rec.genres:
                st.caption(" • ".join(rec.genres[:4]))
            st.progress(min(max(float(rec.score), 0.0), 1.0), text=f"Match score: {rec.score:.2f}")
            st.markdown(f"**Why this?** {rec.reason}")
            if show_group_table and "per_friend" in rec.extra:
                pf_df = pd.DataFrame(
                    [{"Friend": k, "Match": round(v, 3)} for k, v in rec.extra["per_friend"].items()]
                )
                st.dataframe(pf_df, hide_index=True, use_container_width=True)


def _render_results(recs: list[Rec], show_group_table: bool = False) -> None:
    if not recs:
        st.info("No matching movies found. Try adjusting your query or filters.")
        return
    for rec in recs:
        _render_card(rec, show_group_table=show_group_table)


def _mode_search(engine: CineMatch, k: int, gems: bool, lam: float) -> None:
    st.header("Search by Description")
    st.caption("Describe the mood, plot, or themes you want to watch.")

    examples = [
        "a slow, emotional film about friendship",
        "space adventure with robots",
        "dark crime thriller with a twist",
        "feel-good animated movie for the whole family",
    ]
    cols = st.columns(len(examples))
    for col, ex in zip(cols, examples):
        if col.button(ex, use_container_width=True):
            st.session_state["search_query"] = ex

    query = st.text_input("Movie description", key="search_query", placeholder="e.g. a quiet drama about second chances")
    if st.button("Search", type="primary", disabled=not bool((query or "").strip())):
        try:
            with st.spinner("Loading language model & searching…"):
                recs = engine.search(query, k=k, gems=gems, lam=lam)
            _render_results(recs)
        except Exception as exc:
            st.warning(str(exc))


def _mode_similar(engine: CineMatch, options: list[tuple[int, str]], k: int, gems: bool, lam: float) -> None:
    st.header("Similar to a Movie I Like")
    label_map = dict(options)
    selected = st.selectbox(
        "Pick a movie",
        options=[idx for idx, _ in options],
        format_func=lambda idx: label_map.get(idx, str(idx)),
        key="similar_movie_pick",
    )
    if selected is not None:
        info = engine.movie_info(selected)
        genres_txt = ", ".join(info["genres"]) or "N/A"
        dir_txt = info["director"] or "N/A"
        st.info(f"**Selected:** {info['label']} — Genres: {genres_txt} | Director: {dir_txt}")

    if st.button("Find Similar Movies", type="primary", disabled=selected is None):
        try:
            recs = engine.similar(int(selected), k=k, gems=gems, lam=lam)
            _render_results(recs)
        except Exception as exc:
            st.warning(str(exc))


def _mode_profile(engine: CineMatch, picker_options: list[tuple[int, str]], k: int, gems: bool, lam: float) -> None:
    st.header("Create My Profile")
    st.caption("Rate 5 to 10 movies to get personalised hybrid picks and your taste profile.")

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
        add_disabled = len(st.session_state["profile_ratings"]) >= 10
        if st.button("Add", disabled=add_disabled, use_container_width=True):
            st.session_state["profile_ratings"][int(pick_idx)] = float(rating_val)

    current: dict[int, float] = st.session_state["profile_ratings"]
    if current:
        st.subheader(f"Your Rated Movies ({len(current)}/10)")
        for idx in list(current.keys()):
            r_col1, r_col2 = st.columns([5, 1])
            r_col1.write(f"• **{label_map.get(idx, engine.movie_info(idx)['label'])}** — {current[idx]:.1f} ★")
            if r_col2.button("Remove", key=f"rm_{idx}"):
                del st.session_state["profile_ratings"][idx]
                st.rerun()

    can_run = len(current) >= 5
    if not can_run:
        st.caption(f"Add at least {5 - len(current)} more movie(s) to unlock recommendations.")

    if st.button("Get my picks", type="primary", disabled=not can_run):
        try:
            res = engine.profile(current, k=k, gems=gems, lam=lam)
            if res.taste:
                st.subheader("Your Taste Profile")
                t_cols = st.columns(3)
                for col, (title, key) in zip(t_cols, [("Top Genres", "genres"), ("Top Directors", "directors"), ("Top Actors", "actors")]):
                    df = res.taste.get(key)
                    with col:
                        st.markdown(f"**{title}**")
                        if df is not None and not df.empty:
                            st.bar_chart(df.set_index("name")["score"])
            st.subheader("Recommended for You")
            _render_results(res.recs)
        except Exception as exc:
            st.warning(str(exc))


def _render_group_result(res) -> None:
    fair = res.fairness
    m1, m2, m3 = st.columns(3)
    m1.metric("Min Friend Match", f"{fair['min']:.2f}")
    m2.metric("Score Spread", f"{fair['spread']:.2f}")
    m3.metric("Fairness", str(fair["label"]))
    st.progress(min(max(float(fair["min"]), 0.0), 1.0), text=f"Worst-off friend match: {fair['min']:.2f}")
    _render_results(res.recs, show_group_table=True)


def _mode_group(engine: CineMatch, options: list[tuple[int, str]], gems: bool, lam: float) -> None:
    st.header("Group Mode")
    st.caption("Find movies everyone in your group can enjoy together.")

    n_friends = int(st.number_input("Number of friends", min_value=config.GROUP_MIN, max_value=config.GROUP_MAX, value=3, step=1))
    label_map = dict(options)
    picks: dict[str, int] = {}
    for i in range(n_friends):
        c1, c2 = st.columns([1, 2])
        raw_name = c1.text_input(f"Friend {i + 1} name", value=f"Friend {i + 1}", key=f"g_name_{i}").strip() or f"Friend {i + 1}"
        name = f"{raw_name} ({i + 1})" if raw_name in picks else raw_name
        movie_idx = c2.selectbox(
            f"{name}'s favourite movie",
            options=[idx for idx, _ in options],
            index=min(i * 10, len(options) - 1),
            format_func=lambda idx: label_map.get(idx, str(idx)),
            key=f"g_movie_{i}",
        )
        picks[name] = int(movie_idx)

    strat_label = st.radio(
        "Aggregation strategy",
        options=["Least Misery (nobody hates it)", "Average (best overall)"],
        horizontal=True,
    )
    strategy = "least_misery" if strat_label.startswith("Least") else "average"
    compare_both = st.checkbox("Compare both strategies side by side")

    if st.button("Find Group Picks", type="primary"):
        try:
            if compare_both:
                col_l, col_r = st.columns(2)
                with col_l:
                    st.subheader("Least Misery")
                    _render_group_result(engine.group(picks, strategy="least_misery", k=5, gems=gems, lam=lam))
                with col_r:
                    st.subheader("Average")
                    _render_group_result(engine.group(picks, strategy="average", k=5, gems=gems, lam=lam))
            else:
                _render_group_result(engine.group(picks, strategy=strategy, k=5, gems=gems, lam=lam))
        except Exception as exc:
            st.warning(str(exc))


def main() -> None:
    engine = get_engine()
    all_options = engine.popular_for_rating(n=len(engine.movies))
    picker_options = engine.popular_for_rating(n=1500)

    with st.sidebar:
        st.title("🎬 CineMatch")
        mode = st.radio(
            "Choose Mode",
            [
                "Search by Description",
                "Similar to a Movie",
                "Create My Profile",
                "Group Mode",
            ],
        )
        k = 5 if mode == "Group Mode" else int(st.slider("Number of results", 3, 20, 10))
        gems = st.toggle("Hidden Gems", value=False, help="Boost critically acclaimed lesser-known movies.")
        lam = float(st.slider("Hidden Gems strength (λ)", 0.0, 1.0, config.DEFAULT_LAMBDA, 0.05)) if gems else config.DEFAULT_LAMBDA

        with st.expander("About CineMatch"):
            st.write(
                "CineMatch is an explainable hybrid movie recommender combining TF-IDF metadata "
                "similarity, collaborative filtering (Item-Item CF & SVD), Sentence-BERT semantic "
                "search, Group Mode fairness optimization, and Hidden Gems re-ranking."
            )

    if mode == "Search by Description":
        _mode_search(engine, k=k, gems=gems, lam=lam)
    elif mode == "Similar to a Movie":
        _mode_similar(engine, options=all_options, k=k, gems=gems, lam=lam)
    elif mode == "Create My Profile":
        _mode_profile(engine, picker_options=picker_options, k=k, gems=gems, lam=lam)
    else:
        _mode_group(engine, options=all_options, gems=gems, lam=lam)

    st.divider()
    st.caption("CineMatch • BSSE Sem 5 AI Project • Team CineMatch (add team member names in README)")


if __name__ == "__main__":
    main()
