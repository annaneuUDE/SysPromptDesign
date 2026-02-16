# %%
# Core imports
import os
import random
import pandas as pd
from datetime import datetime
import json
import time
import numpy as np
import asyncio
import math

# LLooM imports
import text_lloom.workbench as wb
from text_lloom.llm import OpenAIEmbedModel, OpenAIModel
import text_lloom.concept_induction as ci

# Helper imports
from helper.api import setup_api_keys
from helper.extract_txt import extract_content_only
from helper.translate_prompts import translate_non_english_texts
from helper.preprocess_texts import clean_all_texts
from helper.lloom_utils import (
    setup_models_with_structured_output,
    apply_lloom_enhancements,
    clean_docs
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
results_folder = str(project_root / 'results_rerun' / 'lloom_results')
results_file = 'lloom_seed_3'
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

# Clean texts
print("Cleaning texts...")
texts = clean_all_texts(texts, min_word_length=1, min_sentence_words=2, 
                       json_safe_unicode=True, remove_unicode=False)

print(f'Final dataset: {len(texts)} texts')

# %%
# Create sentence chunks and DataFrame
print("Creating sentence chunks...")
chunks, doc_ids = clean_docs(texts)

df = pd.DataFrame({
    'text_content': chunks,
    'document_id': doc_ids
})

print(f'Created {len(chunks)} chunks from {len(texts)} documents')
print(f'DataFrame shape: {df.shape}')

# Preview the data
print("\nSample of chunks:")
print(df.head())

# %%
# Setup models
print("Setting up models...")
distill_model, cluster_model, synth_model, score_model = setup_models_with_structured_output()

# Apply LLooM enhancements
apply_lloom_enhancements(mode='full')

print("Models configured successfully!")

# %%
# In your notebook, before running gen():
print(f"Synth model name: {synth_model.name}")
print(f"Synth model has custom count_tokens_fn: {hasattr(synth_model, 'count_tokens_fn')}")

# Test the token counter directly
try:
    test_tokens = synth_model.count_tokens_fn(synth_model, "test text")
    print(f"Token counter works! Test returned: {test_tokens}")
except Exception as e:
    print(f"Token counter failed: {e}")

# %%
# Create LLooM instance
print("Creating LLooM instance...")
l = wb.lloom(
    df=df,
    id_col="document_id",
    text_col="text_content",
    distill_model=distill_model,
    cluster_model=cluster_model,
    synth_model=synth_model,
    score_model=score_model,
)

print("LLooM instance created successfully!")
print(f"Loaded {len(df)} text chunks for analysis")


# %%
# Define seeding phrase
# SEEDING_PHRASE = "system prompts"
# SEEDING_PHRASE = "System prompts addressing two topics:  (1) AI Identity and Capability (Example Codes: Agent, Personality, Capabilities, Assistant, Assuming AI Mentality, Application Domain, AI Role) and (2) Values and Principles (Example Codes: Objectivity, Responsibility, Helpful, Conciseness, Defining Values, Truth)"
# SEEDING_PHRASE = "System prompts addressing two topics: (1) Behavioural Control (Example Codes: Behavioral Instructions, Text Emphasis, Permission, Restriction, Guidelines, Command, Saying Please, Threat) and (2) Communication Style and User Interaction (Example Codes: User Characteristics, User Customization, User Requests, User Guidance, Humor, Response Formatting, Confirmation from User, Conversation Style, Refusal, Explanation)"
SEEDING_PHRASE = "System prompts addressing three topics: (1) Ethical and Legal Boundaries (Example Codes: Security and Access, Safety, Politics, Copyright, Harm Definition) and (2) Deployment and Operational Context (Example Codes: Knowledge Base, Chat History, Task Assistance (explaining how to do a task), Task Definition, Deployment Information, Error Handling, Tool Selection, Tool Access, Tool Description) and (3) Information Quality and Reliability (Example Codes: Uncertainty, Hallucinations, Sources, Accuracy, Accessed Information)"

# SEEDING_PHRASE = "system prompts for AI identities (e.g. AI role definitions, capabilities, and values)"
# SEEDING_PHRASE = "system prompts for behavioral control (e.g. conversation style, and user interaction)"
# SEEDING_PHRASE = "system prompts for operational context (e.g. deployment information, task and tool management, and ethical and legal boundaries)"

print(f"Starting concept generation with seed: '{SEEDING_PHRASE}'")

# Run concept generation
await l.gen(
    params=None,
    n_synth=1,              
    auto_review=True,       
    debug=False,
    seed=SEEDING_PHRASE
)

print(f"Concept generation completed: {len(l.concepts)} concepts created")

# Show generated concepts
for concept_id, concept in l.concepts.items():
    print(f"- {concept.name}: {concept.prompt}")

# %%
# Save checkpoint after generation
print("Saving generation checkpoint...")
generation_timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
l.save(folder=results_folder, file_name=f"{results_file}_generation_{generation_timestamp}")

# Export concepts to JSON
all_concepts_dict = {}
for concept_id, concept in l.concepts.items():
    concept_dict = concept.to_dict()
    all_concepts_dict[concept_id] = concept_dict

os.makedirs(results_folder, exist_ok=True)
generation_json_path = os.path.join(results_folder, f"all_concepts_generation_{generation_timestamp}.json")
with open(generation_json_path, 'w', encoding='utf-8') as f:
    json.dump(all_concepts_dict, f, indent=2, ensure_ascii=False)

print(f"Generation checkpoint saved: {len(l.concepts)} concepts")
print(f"JSON saved to: {generation_json_path}")

# %%
# Select concepts
print("Selecting concepts...")
await l.select_auto(max_concepts=len(l.concepts))
l.show_selected()

selected_count = len([c for c in l.concepts.values() if c.active])
print(f"Concept selection completed: selected {selected_count} concepts")

# %%
# Save selection checkpoint
print("Saving selection checkpoint...")
selection_timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
l.save(folder=results_folder, file_name=f"{results_file}_selected_{selection_timestamp}")

# Export selected concepts 
selected_concepts_dict = {}
for concept_id, concept in l.concepts.items():
    if concept.active:
        concept_dict = concept.to_dict()
        selected_concepts_dict[concept_id] = concept_dict

selection_json_path = os.path.join(results_folder, f"lloom_seed_selected_concepts_{selection_timestamp}.json")
with open(selection_json_path, 'w', encoding='utf-8') as f:
    json.dump(selected_concepts_dict, f, indent=2, ensure_ascii=False)

print(f"Selection checkpoint saved: {selected_count} selected concepts")
print(f"JSON saved to: {selection_json_path}")


