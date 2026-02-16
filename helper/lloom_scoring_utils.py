"""
LLooM scoring utilities for predefined concept evaluation
"""

import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from helper.preprocess_texts import clean_all_texts

# Import everything we need for the enhanced add method
import text_lloom.workbench as wb
import text_lloom.concept_induction as ci
import math

# %%
# Enhanced add method with batch_size parameter
def apply_enhanced_add_method():
    """Apply the enhanced add method with batch_size parameter to LLooM"""
    
    # Store the original add method
    original_add = wb.lloom.add

    async def enhanced_add(self, name, prompt, ex_ids=[], get_highlights=True, debug=True, batch_size=None):
        """Enhanced add method with batch_size parameter"""
        
        # Input handling for non-debug mode
        original_input = None
        if not debug:
            import builtins
            original_input = builtins.input
            builtins.input = lambda prompt: "y"  # Auto-confirm
            debug = True  # Force debug mode for the actual execution
        
        try:
            # Add concept (same as original)
            from text_lloom.workbench import Concept
            c = Concept(name=name, prompt=prompt, example_ids=ex_ids, active=True)
            self.concepts[c.id] = c
            
            # Update widget (same as original)
            self.select_widget = self.select()
            
            # Run scoring with batch_size parameter
            if batch_size is not None:
                # Pass batch_size to score if it accepts it
                cur_score_df = await self.score(c_ids=[c.id], get_highlights=get_highlights, debug=debug, batch_size=batch_size)
            else:
                # Fall back to original behavior
                cur_score_df = await self.score(c_ids=[c.id], get_highlights=get_highlights, debug=debug)
            
            # Store results (same as original)
            self.results[c.id] = cur_score_df
            
        finally:
            # Restore original input function if it was changed
            if original_input is not None:
                import builtins
                builtins.input = original_input

    # Apply the monkey patch
    wb.lloom.add = enhanced_add
    print("✅ Applied enhanced add method with batch_size parameter!")

# %%
# Document processing utilities
def create_document_chunks(texts):
    """Create document chunks from texts (document-level, not sentence-level)"""
    chunks = []
    doc_ids = []
    
    for idx, doc in enumerate(texts):
        doc = doc.replace('\\n', '\n')
        cleaned_doc = clean_all_texts([doc], min_word_length=1, min_sentence_words=2, 
                                     json_safe_unicode=True, remove_unicode=False)[0]
        
        chunks.append(cleaned_doc)
        doc_ids.append(idx)
    
    return chunks, doc_ids

# %%
# Predefined concepts for system prompts analysis
def create_predefined_concepts():
    """Create the predefined concepts for system prompts analysis"""
    
    concepts = [
        {
            "name": "Deployment and Operation",
            "prompt": "Does the text example relate to deploying, configuring, or managing AI systems, describe available tools or operational environments, or provide information about their operational workflows?"
        },
        {
            "name": "Capabilities and Domain Specifics", 
            "prompt": "Does the text example address the AI's specific abilities, specialized knowledge areas, or define its functional scope?"
        },
        {
            "name": "Response Quality",
            "prompt": "Does the text example address requirements for creating responses that are reliable, well-structured, and effectively address user needs?"
        },
        {
            "name": "Communication Style and Structure",
            "prompt": "Does the text example demonstrate specific approaches to organizing, delivering, or adapting communication based on context, user preferences and interaction patterns?"
        },
        {
            "name": "AI Role and Identity",
            "prompt": "Does the text example involve establishing, maintaining, or modifying the AI's role definition or persona characteristics?"
        },
        {
            "name": "Compliance, Safety and Security", 
            "prompt": "Does the text example emphasize maintaining ethical boundaries, legal compliance, user safety and protective security measures?"
        },
        {
            "name": "Intrinsic Values and Principles",
            "prompt": "Does the text demonstrate adherence to fundamental ethical standards and core moral guidelines?"
        }
    ]
    
    return concepts

# %%
# Scoring analysis utilities
def analyze_scoring_results(l_instance, source_column='source', save_plots=True, output_folder="scoring_analysis"):
    """Analyze scoring results by source with visualization"""
    
    if save_plots:
        os.makedirs(output_folder, exist_ok=True)
    
    print(f"Analyzing scoring results using source column '{source_column}'...")
    
    # Get source mapping
    doc_id_col = l_instance.doc_id_col
    source_mapping = l_instance.in_df.set_index(doc_id_col)[source_column].to_dict()
    
    # Get score data
    score_df = l_instance.get_score_df()
    
    # Convert doc_ids to int for mapping
    score_df['source'] = score_df['document_id'].astype(int).map(source_mapping)
    
    print(f"Score data: {len(score_df)} total scores")
    source_counts = score_df['source'].value_counts().to_dict()
    print(f"   Sources found: {source_counts}")
    
    # Count matches (score >= 1)
    matches_df = score_df[score_df['score'] >= 1]
    print(f"Total matches (score >= 1): {len(matches_df)}")

    if len(matches_df) == 0:
        print("No matches found (all scores are 0)")
        return None
    
    matches_by_source = matches_df['source'].value_counts()
    print(f"   Matches by source: {matches_by_source.to_dict()}")
    
    # Summary by concept and source
    concept_source_summary = matches_df.groupby(['concept_name', 'source']).agg({
        'document_id': 'count'
    }).rename(columns={'document_id': 'n_matches'}).reset_index()
    
    # Add total documents scored per concept-source
    total_scored = score_df.groupby(['concept_name', 'source']).agg({
        'document_id': 'count'
    }).rename(columns={'document_id': 'n_scored'}).reset_index()
    
    # Merge
    concept_source_summary = concept_source_summary.merge(
        total_scored, on=['concept_name', 'source'], how='right'
    ).fillna({'n_matches': 0}).astype({'n_matches': int})
    
    # Calculate rates
    concept_source_summary['match_rate'] = (
        concept_source_summary['n_matches'] / concept_source_summary['n_scored']
    ).round(4)
    
    print("CONCEPT SOURCE ANALYSIS:")
    print(concept_source_summary)
    
    # Create pivot for visualization
    concept_pivot = concept_source_summary.pivot(
        index='concept_name', columns='source', values='n_matches'
    ).fillna(0).astype(int)
    
    # Add totals and percentages
    concept_pivot['total'] = concept_pivot.sum(axis=1)
    sources = [col for col in concept_pivot.columns if col != 'total']
    
    for source in sources:
        concept_pivot[f'{source}_pct'] = (
            concept_pivot[source] / concept_pivot['total'] * 100
        ).round(1)
    
    concept_pivot = concept_pivot.sort_values('total', ascending=False)
    
    print("\nCONCEPT PIVOT TABLE:")
    print(concept_pivot)
    
    # Create visualization
    if len(sources) >= 2:
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle('System Prompt Concept Analysis by Source', fontsize=16, fontweight='bold')
        
        # Colorblind-friendly colors
        colors = ['#1f77b4', '#e377c2']
        
        # 1. Stacked bar chart
        ax1 = axes[0]
        concept_pivot[sources].plot(kind='bar', stacked=True, ax=ax1, color=colors, alpha=0.8)
        ax1.set_title('Document Matches by Concept and Source')
        ax1.set_xlabel('Concept')
        ax1.set_ylabel('Number of Documents')
        ax1.legend(title='Source')
        ax1.tick_params(axis='x', rotation=45)
        ax1.set_xticklabels(ax1.get_xticklabels(), ha='right')
        
        # 2. Match rates
        ax2 = axes[1]
        match_rate_pivot = concept_source_summary.pivot(
            index='concept_name', columns='source', values='match_rate'
        ).fillna(0)
        
        match_rate_pivot.plot(kind='bar', ax=ax2, color=colors, alpha=0.8)
        ax2.set_title('Match Rate by Source')
        ax2.set_xlabel('Concept')
        ax2.set_ylabel('Match Rate (proportion)')
        ax2.legend(title='Source')
        ax2.tick_params(axis='x', rotation=45)
        ax2.set_xticklabels(ax2.get_xticklabels(), ha='right')
        
        plt.tight_layout()
        
        if save_plots:
            plt.savefig(f"{output_folder}/concept_source_analysis.png", dpi=300, bbox_inches='tight')
            print(f"Saved visualization to {output_folder}/concept_source_analysis.png")
        
        plt.show()
    
    # Summary stats
    total_docs_by_source = l_instance.in_df[source_column].value_counts()
    summary_stats = {
        'total_documents': len(l_instance.in_df),
        'documents_by_source': total_docs_by_source.to_dict(),
        'concepts_analyzed': len(concept_pivot),
        'total_concept_matches': int(concept_pivot['total'].sum()),
        'matches_by_source': {source: int(concept_pivot[source].sum()) for source in sources}
    }
    
    print("\nSUMMARY STATISTICS:")
    print(f"   Total documents: {summary_stats['total_documents']:,}")
    for source, count in summary_stats['documents_by_source'].items():
        print(f"     - {source}: {count:,}")
    print(f"   Total concept matches: {summary_stats['total_concept_matches']:,}")
    for source, count in summary_stats['matches_by_source'].items():
        print(f"     - {source}: {count:,}")
    
    return {
        'concept_pivot': concept_pivot,
        'summary_df': concept_source_summary,
        'summary_stats': summary_stats
    }

# %%
# Highlights extraction utilities
def extract_highlights_dataframe(l_instance, source_column='source', score_threshold=1.0, include_concept_info=True):
    """Extract highlights into a dataframe for further analysis"""
    
    print(f"Extracting highlights to dataframe (score >= {score_threshold})...")
    
    # Get the score data with highlights
    score_df = l_instance.get_score_df()
    
    # Check if highlights are available
    if 'highlight' not in score_df.columns:
        print("No highlights found in the score data. Make sure you scored with get_highlights=True")
        return None
    
    # Filter for high scores and non-null highlights
    high_scores_with_highlights = score_df[
        (score_df['score'] >= score_threshold) & 
        (score_df['highlight'].notna()) &
        (score_df['highlight'] != '')
    ].copy()
    
    if len(high_scores_with_highlights) == 0:
        print(f"No highlights found with score >= {score_threshold}")
        return None
    
    print(f"Found {len(high_scores_with_highlights)} highlights from {high_scores_with_highlights['document_id'].nunique()} documents")
    
    # Get source mapping from original dataframe
    doc_id_col = l_instance.doc_id_col
    source_mapping = l_instance.in_df.set_index(doc_id_col)[source_column].to_dict()
    
    # Create the highlights dataframe
    highlights_data = []
    
    for _, row in high_scores_with_highlights.iterrows():
        doc_id = int(row['document_id'])
        highlight_text = row['highlight']
        source_label = source_mapping.get(doc_id, 'unknown')
        
        highlight_row = {
            'text_content': highlight_text,
            'document_id': doc_id,
            'source': source_label
        }
        
        if include_concept_info:
            highlight_row['concept_name'] = row['concept_name']
            highlight_row['concept_score'] = row['score']
        
        highlights_data.append(highlight_row)
    
    # Create the dataframe
    highlights_df = pd.DataFrame(highlights_data)
    
    print(f"Created highlights dataframe with {len(highlights_df)} rows")
    
    # Show source distribution
    source_counts = highlights_df['source'].value_counts()
    print("   Source distribution:")
    for source, count in source_counts.items():
        print(f"     - {source}: {count}")
    
    if include_concept_info:
        concept_counts = highlights_df['concept_name'].value_counts()
        print("   Concept distribution:")
        for concept, count in concept_counts.head(10).items():
            print(f"     - {concept}: {count}")
    
    return highlights_df

def create_highlights_sample(highlights_df, n_samples=5):
    """Show sample highlights from the dataframe"""
    print(f"\nSAMPLE HIGHLIGHTS (showing {n_samples}):")
    print("="*80)
    
    sample_df = highlights_df.head(n_samples)
    for idx, row in sample_df.iterrows():
        print(f"Document {row['document_id']} ({row['source']}):")
        if 'concept_name' in row:
            print(f"   Concept: {row['concept_name']} (Score: {row.get('concept_score', 'N/A')})")
        text = str(row['text_content'])
        display_text = text[:300] + "..." if len(text) > 300 else text
        print(f"   \"{display_text}\"")
        print()

def extract_highlights_for_concepts(l_instance, concept_names, source_column='source', score_threshold=1.0):
    """Extract highlights for specific concepts only"""
    print(f"Extracting highlights for specific concepts: {concept_names}")
    
    score_df = l_instance.get_score_df()
    
    # Filter for specific concepts
    concept_highlights = score_df[
        (score_df['concept_name'].isin(concept_names)) &
        (score_df['score'] >= score_threshold) & 
        (score_df['highlight'].notna()) &
        (score_df['highlight'] != '')
    ].copy()
    
    if len(concept_highlights) == 0:
        print(f"No highlights found for concepts: {concept_names}")
        return None
    
    # Create dataframe
    doc_id_col = l_instance.doc_id_col
    source_mapping = l_instance.in_df.set_index(doc_id_col)[source_column].to_dict()
    
    highlights_data = []
    for _, row in concept_highlights.iterrows():
        doc_id = int(row['document_id'])
        highlights_data.append({
            'text_content': row['highlight'],
            'document_id': doc_id,
            'source': source_mapping.get(doc_id, 'unknown'),
            'concept_name': row['concept_name'],
            'concept_score': row['score']
        })
    
    return pd.DataFrame(highlights_data)

# %%
# Scoring pipeline utilities
async def run_scoring_pipeline(l_instance, concepts, batch_size=1):
    """Run the complete scoring pipeline"""
    
    print("Running scoring pipeline...")
    
    # Add concepts to the instance
    for concept in concepts:
        await l_instance.add(
            name=concept["name"],
            prompt=concept["prompt"]
        )
    
    print(f"Added {len(concepts)} concepts")
    
    # Score the concepts
    score_df = await l_instance.score(score_all=False, batch_size=batch_size, debug=False)
    
    print(f"Scoring completed: {len(score_df)} documents scored")
    
    return score_df

# %%
# Results saving utilities
def save_scoring_results(l_instance, results_folder, results_file, timestamp, analysis_results=None, highlights_df=None):
    """Save all scoring results to files"""
    
    os.makedirs(results_folder, exist_ok=True)
    
    # Export concepts to JSON
    concepts_dict = {}
    for concept_id, concept in l_instance.concepts.items():
        concept_dict = concept.to_dict()
        concepts_dict[concept_id] = concept_dict
    
    json_path = os.path.join(results_folder, f"scoring_concepts_{timestamp}.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(concepts_dict, f, indent=2, ensure_ascii=False)
    
    # Save LLooM session
    l_instance.save(folder=results_folder, file_name=f"{results_file}_{timestamp}")
    
    # Export results DataFrame
    export_df = l_instance.export_df()
    export_df.to_csv(os.path.join(results_folder, f"{results_file}_results_{timestamp}.csv"), index=False)
    
    # Save analysis results if provided
    if analysis_results is not None:
        analysis_path = os.path.join(results_folder, f"scoring_analysis_{timestamp}.json")
        # Convert numpy types to Python types for JSON serialization
        serializable_results = {}
        for key, value in analysis_results.items():
            if key == 'concept_pivot':
                serializable_results[key] = value.to_dict()
            elif key == 'summary_df':
                serializable_results[key] = value.to_dict()
            else:
                serializable_results[key] = value
        
        with open(analysis_path, 'w', encoding='utf-8') as f:
            json.dump(serializable_results, f, indent=2, ensure_ascii=False, default=str)
    
    # Save highlights if provided
    if highlights_df is not None:
        highlights_path = os.path.join(results_folder, f"scoring_highlights_{timestamp}.csv")
        highlights_df.to_csv(highlights_path, index=False)
        
        # Also save a simple version without concept info
        if 'concept_name' in highlights_df.columns:
            simple_highlights = highlights_df[['text_content', 'document_id', 'source']].copy()
            simple_path = os.path.join(results_folder, f"scoring_highlights_simple_{timestamp}.csv")
            simple_highlights.to_csv(simple_path, index=False)
    
    print(f"All scoring results saved to {results_folder}")
    print(f"  - Concepts: scoring_concepts_{timestamp}.json")
    print(f"  - Session: {results_file}_{timestamp}.pkl")
    print(f"  - Results: {results_file}_results_{timestamp}.csv")
    if analysis_results:
        print(f"  - Analysis: scoring_analysis_{timestamp}.json")
    if highlights_df is not None:
        print(f"  - Highlights: scoring_highlights_{timestamp}.csv")

def load_scoring_results(results_folder, timestamp):
    """Load previously saved scoring results"""
    
    import pickle
    
    # Load the LLooM session
    session_file = f"lloom_scoring_results_{timestamp}.pkl"
    session_path = os.path.join(results_folder, session_file)
    
    if os.path.exists(session_path):
        with open(session_path, "rb") as f:
            l_instance = pickle.load(f)
        
        print(f"Loaded LLooM session from {session_file}")
        return l_instance
    else:
        print(f"Session file {session_file} not found")
        return None