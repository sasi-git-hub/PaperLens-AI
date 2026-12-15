import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from . import components as C
from config import RESULTS_DIR


def render(ctx, sid):
    C.hero("Evaluation dashboard", "Experiments A–E on a human-verifiable benchmark. Every number shown comes from a saved run — nothing is hand-entered.")
    t_run, t_res, t_bench = st.tabs(["Run experiments", "Results", "Benchmark workflow"])
    with t_run:
        _run_tab(ctx, sid)
    with t_res:
        _results_tab()
    with t_bench:
        _bench_tab(ctx, sid)


def _run_tab(ctx, sid):
    from evaluation.benchmark import DEFAULT_BENCH, load_benchmark
    from evaluation.experiment_runner import EXPERIMENTS, results_markdown, run_experiments, save_results
    if not C.need_papers(ctx, sid):
        return
    C.llm_banner(ctx)
    allb = load_benchmark(DEFAULT_BENCH, only_verified=False) if Path(DEFAULT_BENCH).exists() else []
    papers = {Path(p.filename).stem for p in ctx.db.list_papers(sid)}
    usable = [e for e in allb if not e.get("answerable", True) or e["paper"] in papers]
    st.write(f"Benchmark: **{len(allb)}** entries, **{len(usable)}** applicable to the papers in this workspace "
             f"(entries refer to PDFs by file name, e.g. `attention.pdf`).")
    c1, c2, c3 = st.columns(3)
    k = c1.slider("Retrieval depth K", 1, 10, 5)
    only_ver = c2.toggle("Only human/verified entries", True)
    nmax = c3.number_input("Max questions (0 = all)", 0, 500, 0)
    chosen = st.multiselect("Experiments", list(EXPERIMENTS), default=list(EXPERIMENTS), format_func=lambda e: f"{e}: {EXPERIMENTS[e]['name']}")
    if not usable:
        C.notice("No applicable benchmark entries. Upload the sample PDFs from data/sample_papers/ or build your own benchmark (third tab).", "warn")
        return
    if st.button("Run experiments", type="primary"):
        bar = st.progress(0.0, "starting…")
        res = run_experiments(ctx, sid, k=k, only_verified=only_ver, experiments=chosen or None,
                              progress=lambda f, m: bar.progress(min(f, 1.0), m), max_questions=int(nmax) or None)
        path = save_results(res)
        (RESULTS_DIR / "latest.md").write_text(results_markdown(res))
        st.success(f"Saved to {path.name}")
        st.rerun()


def _results_tab():
    runs = sorted(RESULTS_DIR.glob("run_*.json"), reverse=True)
    if not runs:
        C.notice("No saved experiment runs yet — run the experiments first.", "info")
        return
    pick = st.selectbox("Run", runs, format_func=lambda p: p.name)
    res = json.loads(Path(pick).read_text())
    m = res["meta"]
    st.caption(f"{m['created']} · {m['n_questions']} questions ({m['n_answerable']} answerable) · K={m['k']} · generator `{m['provider']}` · "
               f"embeddings `{m['embedding']['backend']}` · reranker `{m['reranker']['backend']}` · verifier: {m['verifier']['method']}")
    if m.get("excluded_invalid_entries"):
        C.notice(f"Excluded benchmark entries whose gold evidence was not found in the indexed text: {', '.join(m['excluded_invalid_entries'])}", "warn")
    exps = res["experiments"]

    def frame(section):
        return pd.DataFrame({f"{e} · {v['name'][:34]}": v[section] for e, v in exps.items()}).T

    for title, sec in (("Retrieval", "retrieval"), ("Answer quality", "answer"), ("Performance", "performance")):
        st.subheader(title)
        df = frame(sec)
        st.dataframe(df, width="stretch")
        num = df.apply(pd.to_numeric, errors="coerce")
        long = num.reset_index(names="experiment").melt("experiment", var_name="metric", value_name="value").dropna()
        if sec == "performance":
            long = long[long.metric.isin(["retrieval_ms_mean", "total_ms_mean", "total_ms_p95"])]
        elif sec == "answer":
            long = long[long.metric.isin(["correctness_keyword_recall", "faithfulness", "context_relevance", "citation_accuracy",
                                          "unsupported_claim_rate", "hallucination_rate_answers"])]
        if not long.empty:
            fig = px.bar(long, x="metric", y="value", color="experiment", barmode="group", color_discrete_sequence=px.colors.qualitative.Safe)
            fig.update_layout(height=360, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=-0.3))
            st.plotly_chart(fig, width="stretch")
    st.caption(f"Indexing: {m['indexing']}")
    st.download_button("Download raw JSON", Path(pick).read_bytes(), pick.name, "application/json")
    with st.expander("Per-question outputs (for manual inspection)"):
        st.dataframe(pd.DataFrame(res["per_question"]), width="stretch")


def _bench_tab(ctx, sid):
    from evaluation.benchmark import CANDIDATES, DEFAULT_BENCH, generate_candidates, load_benchmark, save_benchmark
    st.markdown("**Human-verified benchmark workflow**\n\n1. *Generate candidates* from the uploaded papers (drafts, `verified = false`).\n"
                "2. Open the PDF page, edit the question / key facts / evidence phrase, and tick **verified**.\n"
                "3. Save into the benchmark. Only verified entries are used by default.")
    if st.button("Generate candidate questions from uploaded papers") and ctx.db.list_papers(sid):
        keys = {p.id: Path(p.filename).stem for p in ctx.db.list_papers(sid)}
        with st.spinner("Drafting…"):
            generate_candidates(ctx, sid, keys)
    if Path(CANDIDATES).exists():
        cands = json.loads(Path(CANDIDATES).read_text())
        df = pd.DataFrame(cands)
        df["answer_keywords"] = df["answer_keywords"].apply(", ".join)
        df["evidence_phrases"] = df["evidence_phrases"].apply(" || ".join)
        edited = st.data_editor(df[["id", "paper", "question", "reference_answer", "answer_keywords", "evidence_phrases", "evidence_pages", "verified"]],
                                width="stretch", num_rows="dynamic")
        who = st.text_input("Verified by (your name)")
        if st.button("Append verified rows to the benchmark") and who:
            cur = json.loads(Path(DEFAULT_BENCH).read_text()) if Path(DEFAULT_BENCH).exists() else []
            have = {e["id"] for e in cur}
            added = 0
            for _, r in edited.iterrows():
                if r["verified"] and r["id"] not in have:
                    cur.append(dict(id=r["id"], paper=r["paper"], question=r["question"], reference_answer=r["reference_answer"],
                                    answer_keywords=[x.strip() for x in str(r["answer_keywords"]).split(",") if x.strip()],
                                    evidence_phrases=[x.strip() for x in str(r["evidence_phrases"]).split("||") if x.strip()],
                                    evidence_pages=list(r["evidence_pages"]), answerable=True, verified=True, verified_by=who))
                    added += 1
            save_benchmark(cur)
            st.success(f"Added {added} verified entries.")
