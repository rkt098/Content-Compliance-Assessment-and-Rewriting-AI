"""Local web interface for the final prototype (Streamlit).

Launch from the repository root, with Ollama running and qwen2.5:3b pulled:
    streamlit run app.py

The interface only displays results. Detection, rewriting, prompts and automatic checks all come from
src/compliance_rewriter.py, using the saved 03b model and the configuration locked in Notebook 08 (nothing is retrained).
"""
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import compliance_rewriter as cr  # noqa: E402

MODEL = ROOT / "models" / "tfidf_word_char_lr_improved.joblib"
PROMPTS = ROOT / "results" / "08_rewrite_improvement" / "08_rewrite_prompts.json"
FROZEN = ROOT / "results" / "08_rewrite_improvement" / "08_frozen_rewrite_config.json"
CHECK_NAMES = {"re_03b": "03b category of the rewrite", "p_hate": "Hate speech probability",
               "p_offensive": "Offensive language probability", "meaning_similarity": "Meaning similarity",
               "nli_contradiction": "Contradiction probability"}


@st.cache_resource(show_spinner="Loading the detector, the language model check and the judge models...")
def load_rewriter():
    return cr.ComplianceRewriter.from_files(MODEL, PROMPTS, FROZEN)


def show_result(r):
    st.subheader(f"Category: {r['display_label']}")
    st.caption(f"Research class: {r['research_label']} · P(Non-compliant) = {r['probabilities'][cr.NC]:.2f}. "
               + r["label_note"])
    if r["research_label"] == cr.C:
        st.success(cr.STATUS_NO_ISSUE)
        st.markdown("**Final post (unchanged)**")
        st.text_area("Final post", r["final_post"], height=120, disabled=True, label_visibility="collapsed",
                     key="final_post")
        return
    if r["warning"]:
        st.warning(f"**{r['status']}**\n\n{r['warning']}")
    else:
        st.success(r["status"])
    st.markdown("**Detected content:** " + (", ".join(r["detected_content"]) or "(none listed)"))
    st.markdown(f"**Explanation** ({r['rewrite_scope']}-level rewrite, attempt {r['final_attempt']}): {r['explanation']}")
    st.markdown("**Final rewritten post**")
    st.text_area("Final rewritten post", r["final_post"], height=120, disabled=True, label_visibility="collapsed",
                 key="final_post")
    st.markdown("**Automatic checks on the final rewrite**")
    c = r["checks"]
    st.table([{"Check": CHECK_NAMES[k], "Value": c[k] if isinstance(c[k], str) else f"{c[k]:.2f}"} for k in CHECK_NAMES])
    st.markdown("**Attempts:** " + "; ".join(
        f"{a['attempt']} ({a['prompt']}): " + ("passed" if not a["failed_checks"] else "failed " + ", ".join(a["failed_checks"]))
        for a in r["attempts"]))


st.set_page_config(page_title="Content Compliance Prototype", layout="centered")
st.title("Content Compliance Assessment and Safer Rewriting")
st.caption("Research prototype. Categories are research labels derived from HateXplain, not platform decisions. "
           "Passing the automatic checks does not prove compliance with any platform policy.")

post = st.text_area("Social media post", height=150, placeholder="Paste a social media post here")
if st.button("Assess and Rewrite", type="primary"):
    if not post.strip():
        st.info("Please enter a post first.")
    else:
        try:
            rewriter = load_rewriter()
        except OSError as e:
            st.error(f"Could not reach Ollama ({e}). Start Ollama and run: ollama pull qwen2.5:3b")
            st.stop()
        except AssertionError as e:
            st.error(f"Locked configuration check failed: {e}")
            st.stop()
        with st.spinner("Assessing the post..."):
            show_result(rewriter.assess(post))
