import os
import subprocess
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lexisearch.bm25.storage import load_bm25_index
from lexisearch.datasets.techqa import load_examples
from lexisearch.vector.storage import load_vector_index


def _parse_env_block(raw: str) -> dict[str, str]:
    env: dict[str, str] = {}
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key:
            env[key] = value.strip()
    return env


def _run_script(script_name: str, env_overrides: dict[str, str]) -> tuple[int, str, str]:
    script_path = PROJECT_ROOT / "scripts" / script_name
    process_env = os.environ.copy()
    process_env.update(env_overrides)
    proc = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(PROJECT_ROOT),
        env=process_env,
        capture_output=True,
        text=True,
    )
    return proc.returncode, proc.stdout, proc.stderr


def _render_query_table_tab() -> None:
    st.subheader("Tech-QA Query Table")
    split = st.selectbox("Dataset split", ["train", "validation", "test"], index=1)
    if st.button("Load Questions", key="load_questions"):
        with st.spinner(f"Loading split={split}..."):
            examples = load_examples(split)
        rows = [
            {
                "id": item.example_id,
                "question": item.question,
                "answer_preview": item.answer[:180] + ("..." if len(item.answer) > 180 else ""),
                "document_chars": len(item.document),
            }
            for item in examples
        ]
        st.success(f"Loaded {len(rows)} rows")
        st.dataframe(rows, use_container_width=True)


def _render_index_view_tab() -> None:
    st.subheader("Index Inspector")
    bm25_path = st.text_input("BM25 index path", "data/techqa_bm25_index.pkl")
    vector_path = st.text_input("Vector index path", "data/techqa_vector_index.pkl")

    if st.button("Load Index Summaries", key="load_indexes"):
        try:
            bm25 = load_bm25_index(PROJECT_ROOT / bm25_path)
            vector = load_vector_index(PROJECT_ROOT / vector_path)
        except Exception as exc:  # noqa: BLE001 - show UI error details
            st.error(f"Failed to load indexes: {exc}")
            return

        st.markdown("**BM25 summary**")
        st.json(
            {
                "documents": bm25.corpus_stats.total_docs,
                "avg_doc_length": bm25.corpus_stats.avg_doc_length,
                "unique_terms": len(bm25.corpus_stats.doc_freq),
                "k1": bm25.config.k1,
                "b": bm25.config.b,
            }
        )

        st.markdown("**Vector summary**")
        dims = int(vector.vectors.shape[1]) if len(vector.vectors.shape) == 2 else 0
        st.json(
            {
                "passages": int(vector.vectors.shape[0]) if vector.vectors.ndim >= 1 else 0,
                "embedding_dim": dims,
                "model_name": vector.model_name,
                "normalize_embeddings": vector.normalize_embeddings,
            }
        )

        st.markdown("**Sample indexed passages**")
        sample = [
            {
                "passage_id": p.passage_id,
                "doc_id": p.doc_id,
                "title": p.title,
                "text_preview": p.text[:220] + ("..." if len(p.text) > 220 else ""),
            }
            for p in vector.passages[:5]
        ]
        st.dataframe(sample, use_container_width=True)


def _render_script_runner_tab() -> None:
    st.subheader("Script Runner")
    script_options = [
        "build_dataset_artifact.py",
        "build_passages_artifact.py",
        "build_bm25_index.py",
        "build_vector_index.py",
        "build_techqa_indexes.py",
        "query_bm25_index.py",
        "query_vector_index.py",
        "query_hybrid_retrieval.py",
        "answer_rag_local.py",
        "compare_techqa_rag_vs_plain.py",
    ]
    script_name = st.selectbox("Script", script_options)
    env_block = st.text_area(
        "Environment variables (KEY=VALUE, one per line)",
        value="",
        height=180,
        placeholder="QUERY=What is thermal runaway?\nTOP_K=5",
    )

    if st.button("Run Script", key="run_script"):
        overrides = _parse_env_block(env_block)
        with st.spinner(f"Running {script_name}..."):
            code, stdout, stderr = _run_script(script_name, overrides)

        st.write(f"Exit code: `{code}`")
        st.markdown("**stdout**")
        st.code(stdout or "(no stdout)")
        st.markdown("**stderr**")
        st.code(stderr or "(no stderr)")


def main() -> None:
    st.set_page_config(page_title="LexiSearch Local UI", layout="wide")
    st.title("LexiSearch Local Frontend")
    st.caption("Local browser UI for query data, index inspection, and script execution.")

    tab1, tab2, tab3 = st.tabs(["Query Data", "Indexes", "Run Scripts"])
    with tab1:
        _render_query_table_tab()
    with tab2:
        _render_index_view_tab()
    with tab3:
        _render_script_runner_tab()


if __name__ == "__main__":
    main()
