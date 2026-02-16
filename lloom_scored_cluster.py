# %%
import os
import pickle
from helper.api import setup_api_keys
from pathlib import Path
from helper.bertopic_utils import (
    run_clustering_pipeline,
    extract_traditional_bertopic_output,
    save_traditional_bertopic_output,
    analyze_concept_sources
)

# %%
setup_api_keys()

# %%
current_dir = Path.cwd()
print(current_dir)

# %%
# --- Sentence-level pipeline ---
with open(str(current_dir) + "/results/lloom/lloom_results_sent.pkl", "rb") as f:
    l_sent = pickle.load(f)

# Run clustering pipeline
df_sent, models_sent, summaries = run_clustering_pipeline(
    l_sent,
    openai_api_key=os.environ["OPENAI_API_KEY"],
    use_openai_embeddings=False,
    use_openai_labels=False
)

# Extract BERTopic
topic_info_sent, repr_docs_sent = extract_traditional_bertopic_output(
    df_sent,
    models_sent,
    n_representative_docs=3,
    n_words=10
)

# Safe results
save_traditional_bertopic_output(
    topic_info_sent,
    repr_docs_sent,
    base_filename=str(current_dir) + "/results/example_clustering/bertopic_sent_results"
)

# %%
# --- Document-level pipeline ---
with open(str(current_dir) + "/results/lloom/lloom_results_docs.pkl", "rb") as f:
    l_doc = pickle.load(f)

# Run clustering pipeline
df_docs, models_docs, summaries = run_clustering_pipeline(
    l_doc,
    openai_api_key=os.environ["OPENAI_API_KEY"],
    use_highlights=True,
    use_openai_embeddings=True,
    use_openai_labels=True
)

# Extract BERTopic
topic_info_doc, repr_docs_doc = extract_traditional_bertopic_output(
    df_docs,
    models_docs,
    n_representative_docs=3,
    n_words=10
)

# Safe results
save_traditional_bertopic_output(
    topic_info_doc,
    repr_docs_doc,
    base_filename=str(current_dir) + "/results/example_clustering/bertopic_doc_results"
)


