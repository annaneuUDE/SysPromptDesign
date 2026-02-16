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
from helper.text_preprocessing_utils import clean_all_texts, create_chunks
from helper.lloom_utils import setup_models_with_structured_output, apply_lloom_enhancements
from helper.lloom_scoring_utils import (
    create_predefined_concepts,
    analyze_scoring_results,
    extract_highlights_dataframe,
    save_scoring_results, 
    apply_enhanced_add_method
)

print("All imports loaded successfully!")
print("Note: This pipeline uses sentence-level processing")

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
results_file = 'lloom_sentence_scoring_results'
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

# Clean texts with structure-focused approach (preserves instruction formatting)
print("Cleaning texts with structure preservation...")
texts = clean_all_texts(
    texts, 
    min_sentence_words=2, 
    json_safe_unicode=True, 
    remove_unicode=False,
    preserve_instruction_structure=True
)

print(f'Final dataset: {len(texts)} texts')

# Show source distribution
source_counts = pd.Series(gpt_labels).value_counts()
print("Source distribution:")
for source, count in source_counts.items():
    print(f"  - {source}: {count}")

# %%
# Create chunks - variations in the NLTK tokenizer can produce a less <0.02% difference in chunk counts
print("Creating sentence chunks...")
chunks, doc_ids, mapping_ids, chunk_labels = create_chunks(
    texts, filenames, gpt_labels,
    min_sentence_words=2,
    json_safe_unicode=True,
    remove_unicode=False,
    preserve_instruction_structure=True
)

print(f'Created {len(chunks)} sentence chunks')
print(f'Source distribution: gpt={chunk_labels.count("gpt")}, other={chunk_labels.count("other")}')

# Show sample chunks for verification
print("\nSample sentence chunks:")
print("="*60)
chunk_indices = list(range(len(chunks)))
random.shuffle(chunk_indices)

for i in range(min(5, len(chunk_indices))):
    idx = chunk_indices[i]
    print(f"Chunk {i+1} (source: {chunk_labels[idx]}):")
    display_chunk = chunks[idx][:150] + "..." if len(chunks[idx]) > 150 else chunks[idx]
    print(f"  {display_chunk}")
    print( "-"*40)

# %%
# %%
# Create DataFrame with sentence chunks
df = pd.DataFrame({
    'text_content': chunks,
    'document_id': doc_ids,
    'source': chunk_labels 
})

print(f'Created DataFrame with {len(chunks)} sentence chunks')
print(f'DataFrame shape: {df.shape}')

# Preview the data
print("\nSample of sentence chunks DataFrame:")
print(df.head())

# Show detailed source distribution
print(f"\nSource distribution in final DataFrame:")
source_dist = df['source'].value_counts()
print(source_dist)

# Show document distribution
print(f"\nDocument distribution:")
doc_dist = df.groupby('source')['document_id'].nunique()
print(f"Unique documents per source: {doc_dist.to_dict()}")

# %%
# Setup models (only distill and score models needed for scoring)
print("Setting up models...")
distill_model, _, _, score_model = setup_models_with_structured_output()

# Apply LLooM enhancements
apply_lloom_enhancements()

# Apply enhanced add method with batch_size support
apply_enhanced_add_method()

print("Models configured successfully!")
print("Note: Using optimized models for sentence-level processing")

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
print(f"Loaded {len(df)} sentence chunks for scoring")

# %%
# Apply distillation with both filter and summarize steps
print("Running distillation pipeline (filter + summarize)...")

# Import required functions
from text_lloom.concept_induction import distill_filter, distill_summarize

# Step 1: Distill-filter (extract relevant quotes)
print("Step 1: Distill-filter - extracting relevant quotes...")
df_filtered = await distill_filter(
    text_df=l.in_df, 
    doc_col=l.doc_col,
    doc_id_col=l.doc_id_col,
    model=l.distill_model,
    n_quotes=1,  # Extract 1 relevant quote per sentence chunk
    prompt_template=None,  # Use default filter prompt
    seed="system prompts",
    sess=l,
)

print(f"Filter completed: {len(l.in_df)} → {len(df_filtered)} sentences")
print(f"Filtered out {len(l.in_df) - len(df_filtered)} sentences")
if len(df_filtered) > 0:
    print(f"Retention rate: {len(df_filtered)/len(l.in_df)*100:.1f}%")

# Step 2: Distill-summarize (create bullet point summaries)
print("\nStep 2: Distill-summarize - creating bullet point summaries...")
df_bullets = await distill_summarize(
    text_df=df_filtered, 
    doc_col=l.doc_col,
    doc_id_col=l.doc_id_col,
    model=l.distill_model,
    n_bullets=1,  # Create 1 bullet point per filtered sentence
    prompt_template=None,  # Use default summarize prompt
    seed="system prompts",
    sess=l,
)

print(f"Summarize completed: {len(df_filtered)} → {len(df_bullets)} summaries")

# Update the instance with processed data
l.df_to_score = df_bullets
l.df_filtered = df_filtered
l.df_bullets = df_bullets

print(f"\nDistillation pipeline completed:")
print(f"  Original sentences: {len(l.in_df)}")
print(f"  After filtering: {len(df_filtered)}")
print(f"  After summarization: {len(df_bullets)}")
print(f"  Final retention rate: {len(df_bullets)/len(l.in_df)*100:.1f}%")

# Show sample of processed data
if len(df_bullets) > 0:
    print(f"\nSample of processed sentences:")
    print("="*60)
    sample_indices = random.sample(range(len(df_bullets)), min(3, len(df_bullets)))
    for i, idx in enumerate(sample_indices):
        original_text = l.in_df.iloc[idx][l.doc_col] if idx < len(l.in_df) else "N/A"
        processed_text = df_bullets.iloc[i][l.doc_col] if i < len(df_bullets) else "N/A"
        
        print(f"Sample {i+1}:")
        print(f"  Original: {original_text[:100]}...")
        print(f"  Processed: {processed_text[:100]}...")
        print("-"*40)


# %%
# Create predefined concepts
print("Creating predefined concepts...")
concepts = create_predefined_concepts()

print(f"Predefined concepts ({len(concepts)}):")
for i, concept in enumerate(concepts, 1):
    print(f"{i}. {concept['name']}")
    print(f"   Prompt: {concept['prompt']}")
    print()

# Add concepts to LLooM instance with optimized batch size for sentences
print("Adding concepts to LLooM instance...")
for concept in concepts:
    print(f"Adding concept: {concept['name']}")
    await l.add(
        name=concept["name"],
        prompt=concept["prompt"],
        debug=False,
        batch_size=20
    )

print(f"Added {len(concepts)} predefined concepts to LLooM instance")

# %%
# Save all results to files
print("Saving results...")
# Save LLooM session
l.save(folder=results_folder, file_name=f"{results_file}_sent_{timestamp}")

print(f"✅ Results saved to {results_folder}")

print(f"\nAll results saved to: {results_folder}")


