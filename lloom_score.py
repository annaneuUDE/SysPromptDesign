# %%
# Core imports
import os
import random
import pandas as pd
from datetime import datetime
import json
import asyncio

# LLooM imports
import text_lloom.workbench as wb

# Helper imports
from helper.api import setup_api_keys
from helper.extract_txt import extract_content_only
from helper.translate_prompts import translate_non_english_texts
from helper.preprocess_texts import clean_all_texts
from helper.lloom_utils import setup_models_with_structured_output, apply_lloom_enhancements
from helper.lloom_scoring_utils import (
    create_document_chunks,
    create_predefined_concepts,
    run_scoring_pipeline,
    analyze_scoring_results,
    extract_highlights_dataframe,
    save_scoring_results, 
    apply_enhanced_add_method
)

print("All imports loaded successfully!")

# %%
# Auto-detect project path
import os
from pathlib import Path

# Find the SystemPromptDesign directory
current_path = Path.cwd()
project_root = None

# Look for SystemPromptDesign in current path or parent directories
for path in [current_path] + list(current_path.parents):
    if path.name == 'SystemPromptDesign':
        project_root = path
        break

# If not found, look for it as a subdirectory
if project_root is None:
    for path in [current_path] + list(current_path.parents):
        sysprompts_path = path / 'SystemPromptDesign'
        if sysprompts_path.exists():
            project_root = sysprompts_path
            break

# Fallback to manual specification if auto-detection fails
if project_root is None:
    print("Could not auto-detect SystemPromptDesign directory.")
    print(f"Current working directory: {current_path}")
    # Uncomment and modify the line below if auto-detection fails:
    # project_root = Path('/your/path/to/SystemPromptDesign')
    raise FileNotFoundError("Please manually set the project_root path above")

print(f"Project root detected: {project_root}")

# Environment setup
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
setup_api_keys(str(project_root / '.api_keys'))

# Data paths (relative to project root)
txt_file_path = str(project_root / 'data')
txt_originals_path = str(project_root / 'data' / 'originals')
results_folder = str(project_root / 'results' / 'lloom')
results_file = 'lloom_scoring_results'
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

# Configuration
sample_percentage = 1.0  # Use 100% of data (adjust as needed)
random.seed(42)

print(f"Configuration set up for timestamp: {timestamp}")
print(f"Data path: {txt_file_path}")
print(f"Results will be saved to: {results_folder}")

# %%
# Load and preprocess text files
print("Loading and preprocessing text files...")
texts, filenames = extract_content_only(txt_file_path)

# Sample data for testing
sample_size = max(1, int(len(texts) * sample_percentage))
indices = random.sample(range(len(texts)), sample_size)
texts = [texts[i] for i in indices]
filenames = [filenames[i] for i in indices]

print(f'Using sample: {len(texts)} texts out of {len(indices)} total')

# %%
# Translate if needed
print("Translating non-English texts...")
texts, filenames, _ = translate_non_english_texts(
    texts, filenames, 
    save_originals_path=txt_originals_path, 
    data_path=txt_file_path, 
    deepl_api_key=os.environ.get('DEEPL_API_KEY')
)

# Create source labels (categorize files)
target_folder = 'git_chatgpt_system_prompt/gpts'
gpt_labels = ['gpt' if f.startswith(target_folder) else 'other' for f in filenames]

# Clean texts
print("Cleaning texts...")
texts = clean_all_texts(texts, min_word_length=1, min_sentence_words=2, 
                       json_safe_unicode=True, remove_unicode=False)

print(f'Final dataset: {len(texts)} texts')

# Show source distribution
source_counts = pd.Series(gpt_labels).value_counts()
print("Source distribution:")
for source, count in source_counts.items():
    print(f"  - {source}: {count}")

# %%
# Create document chunks (document-level, not sentence-level)
print("Creating document chunks...")
chunks, doc_ids = create_document_chunks(texts)

df = pd.DataFrame({
    'text_content': chunks,
    'document_id': doc_ids,
    'source': gpt_labels 
})

print(f'Created {len(chunks)} document chunks')
print(f'DataFrame shape: {df.shape}')

# Preview the data
print("\nSample of document chunks:")
print(df.head())

# Show source distribution in final DataFrame
print(f"\nSource distribution in final DataFrame:")
print(df['source'].value_counts())

# %%
# Setup models (only distill and score models needed for scoring)
print("Setting up models...")
distill_model, _, _, score_model = setup_models_with_structured_output()

# Apply LLooM enhancements
apply_lloom_enhancements(mode='score')

# Apply enhanced add method
apply_enhanced_add_method()

print("Models configured successfully!")
print("Note: Only distill_model and score_model are used in scoring pipeline")

# %%
# Create LLooM instance
print("Creating LLooM instance...")
l = wb.lloom(
    df=df,
    id_col="document_id",
    text_col="text_content",
    distill_model=distill_model,
    cluster_model=None,  # Not used in scoring-only pipeline
    synth_model=None,    # Not used in scoring-only pipeline
    score_model=score_model,
)

print("LLooM instance created successfully!")
print(f"Loaded {len(df)} document chunks for scoring")

# %%
# Apply distillation to filter and prepare documents
print("Running distillation...")
params = None

# Run distill-filter step

print("Running concept generation...")
await l.gen(
    params=params,
    n_synth=1,              
    auto_review=True,       
    debug=False,
    seed="system prompts"
)

# %%
# Create predefined concepts
print("Creating predefined concepts...")
concepts = create_predefined_concepts()

print(f"Predefined concepts ({len(concepts)}):")
for i, concept in enumerate(concepts, 1):
    print(f"{i}. {concept['name']}")
    print(f"   Prompt: {concept['prompt']}")
    print()

# Add concepts to LLooM instance - WARNING THIS CAN TAKE A LONG TIME! Consider running this in a tmux session for stability!
print("Adding concepts to LLooM instance...")
for concept in concepts:
    await l.add(
        name=concept["name"],
        prompt=concept["prompt"],
        debug=False
    )

print(f"Added {len(concepts)} predefined concepts to LLooM instance")

# %%
# Save all results to files
print("Saving results...")
# Save LLooM session
l.save(folder=results_folder, file_name=f"{results_file}_{timestamp}")
print(f"✅ Results saved to {results_folder}")

print(f"\nAll results saved to: {results_folder}")


