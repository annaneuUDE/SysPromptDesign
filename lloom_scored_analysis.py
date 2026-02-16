# %%
import os
import pickle
from helper.api import setup_api_keys
from pathlib import Path
from helper.bertopic_utils import (
    run_clustering_pipeline,
    extract_traditional_bertopic_output,
    save_traditional_bertopic_output
)
from helper.plotting_utils import (
    analyze_concept_sources
)

# %%
topic_mapping = {
    'concept_1': 'DEOP',
    'concept_2': 'CAPB',
    'concept_3': 'COMM',
    'concept_4': 'QUAL',
    'concept_5': 'ROLE',
    'concept_6': 'VALS',
    'concept_7': 'SAFE',
}

# %%
current_dir = Path.cwd()
print(current_dir)

# %%
# --- Sentence-level pipeline ---
with open(str(current_dir) + "/results/lloom/lloom_results_sent.pkl", "rb") as f:
    l_sent = pickle.load(f)

analysis_results = analyze_concept_sources(l_sent, title="Chunk-Level Topic Analysis")

# %%
# Visualize results
l_sent.vis(slice_col="source")

# %%
# --- Document-level pipeline ---
with open(str(current_dir) + "/results/lloom/lloom_results_docs.pkl", "rb") as f:
    l_doc = pickle.load(f)

analysis_results = analyze_concept_sources(l_doc, title="Document-Level Topic Analysis")

# %%
# Visualize results
l_doc.vis(slice_col="source")


