"""
BERTopic clustering utilities for LLooM concept analysis
"""

import os
import json
import pandas as pd
import numpy as np
from pathlib import Path
import inspect
import openai
from bertopic import BERTopic
from bertopic.representation import KeyBERTInspired, MaximalMarginalRelevance, OpenAI
from bertopic.backend import OpenAIBackend
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer
from umap import UMAP
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

# %%
# Data extraction and sampling
def extract_and_sample_data(l_instance, use_highlights=True, source_column='source'):
    """Extract data from LLooM instance and apply sampling"""
    
    print(f"Extracting {'highlights' if use_highlights else 'original text'} with smart sampling...")
    
    score_df = l_instance.get_score_df()
    
    if use_highlights:
        filtered_data = score_df[
            (score_df['score'] >= 1.0) & 
            (score_df['highlight'].notna()) & 
            (score_df['highlight'] != '')
        ].copy()
        
        doc_id_col = l_instance.doc_id_col
        source_mapping = l_instance.in_df.set_index(doc_id_col)[source_column].to_dict()
        
        clustering_data = []
        for _, row in filtered_data.iterrows():
            doc_id = int(row['document_id'])
            clustering_data.append({
                'text_content': row['highlight'],
                'document_id': doc_id,
                'source': source_mapping.get(doc_id, 'unknown'),
                'concept_name': row['concept_name'],
                'concept_score': row['score']
            })
    else:
        filtered_data = score_df[score_df['score'] >= 1.0].copy()
        doc_id_col = l_instance.doc_id_col
        text_col = l_instance.doc_col
        original_docs = l_instance.in_df[[doc_id_col, text_col, source_column]].copy()
        
        clustering_data = []
        seen_docs = set()
        
        for _, row in filtered_data.iterrows():
            doc_id = int(row['document_id'])
            doc_concept_key = (doc_id, row['concept_name'])
            
            if doc_concept_key in seen_docs:
                continue
            seen_docs.add(doc_concept_key)
            
            orig_doc = original_docs[original_docs[doc_id_col] == doc_id]
            if len(orig_doc) > 0:
                clustering_data.append({
                    'text_content': str(orig_doc.iloc[0][text_col]),
                    'document_id': doc_id,
                    'source': orig_doc.iloc[0][source_column],
                    'concept_name': row['concept_name'],
                    'concept_score': row['score']
                })
    
    clustering_df = pd.DataFrame(clustering_data)
    
    # Remove duplicates
    clustering_df = clustering_df.drop_duplicates(subset=['concept_name', 'text_content'])
    
    print(f"Found {len(clustering_df)} unique items for clustering")
    return clustering_df

# %%
# BERTopic clustering
def cluster_concept_data(concept_data, concept_name, openai_api_key=None, use_openai_embeddings=False, use_openai_labels=True):
    """Cluster data for a single concept using BERTopic"""
    
    print(f"Clustering '{concept_name}' ({len(concept_data)} items)")
    
    docs = concept_data['text_content'].tolist()
    
    try:
        # Setup embedding model
        if use_openai_embeddings and openai_api_key:
            client = openai.OpenAI(api_key=openai_api_key)
            embedding_model = OpenAIBackend(client, embedding_model="text-embedding-3-small")
        else:
            embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Setup representation models
        representation_model = {
            "KeyBERT": KeyBERTInspired(),
            "MMR": MaximalMarginalRelevance(diversity=0.3)
        }
        
        if use_openai_labels and openai_api_key:
            client = openai.OpenAI(api_key=openai_api_key)
            prompt = """
            I have a topic that contains the following documents:
            [DOCUMENTS]
            The topic is described by the following keywords: [KEYWORDS]

            Based on the information above, extract a short but highly descriptive topic label of at most 5 words. Make sure it is in the following format:
            topic: <topic label>
            """
            openai_model = OpenAI(client, model="gpt-4o-mini", prompt=prompt, delay_in_seconds=2)
            representation_model["OpenAI"] = openai_model
        
        # Create BERTopic model
        topic_model = BERTopic(
            embedding_model=embedding_model,
            umap_model=UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric='cosine', random_state=42),
            hdbscan_model=KMeans(n_clusters=10),
            vectorizer_model=CountVectorizer(stop_words="english", min_df=2, ngram_range=(1, 2)),
            representation_model=representation_model,
            top_n_words=10,
            verbose=False
        )
        
        # Fit and get topics
        topics, _ = topic_model.fit_transform(docs)
        
        # Get topic info
        topic_info = topic_model.get_topic_info()
        
        # Create cluster summary
        cluster_summary = {}
        for _, row in topic_info.iterrows():
            topic_id = row['Topic']
            if topic_id == -1:
                continue
            cluster_summary[topic_id] = {
                'name': row.get('Name', f'Cluster_{topic_id}'),
                'count': row.get('Count', 0),
                'keywords': ', '.join(row.get('Representation', [])[:5]),
                'openai_label': row.get('OpenAI', '') if 'OpenAI' in topic_info.columns else ''
            }
        
        # Add cluster info to data
        result_data = concept_data.copy()
        result_data['cluster_id'] = topics
        result_data['cluster_name'] = result_data['cluster_id'].map(
            lambda x: cluster_summary.get(x, {}).get('name', 'Outlier') if x != -1 else 'Outlier'
        )
        result_data['cluster_keywords'] = result_data['cluster_id'].map(
            lambda x: cluster_summary.get(x, {}).get('keywords', '') if x != -1 else ''
        )
        result_data['openai_cluster_label'] = result_data['cluster_id'].map(
            lambda x: cluster_summary.get(x, {}).get('openai_label', '') if x != -1 else ''
        )
        
        print(f"Created {len(cluster_summary)} clusters")
        return result_data, topic_model, cluster_summary
        
    except Exception as e:
        print(f"Error: {e}")
        error_data = concept_data.copy()
        error_data['cluster_id'] = -1
        error_data['cluster_name'] = 'Error'
        error_data['cluster_keywords'] = ''
        error_data['openai_cluster_label'] = ''
        return error_data, None, {}

# %%
# Complete clustering pipeline
def run_clustering_pipeline(l_instance, openai_api_key, use_highlights=False, source_column='source', use_openai_embeddings=False, use_openai_labels=True):
    """Complete clustering pipeline"""
    
    print("CLUSTERING PIPELINE")
    print(f"Mode: {'Highlights' if use_highlights else 'Original Text'}")

    # Get the directory where this function was called from
    caller_frame = inspect.currentframe().f_back
    caller_file = caller_frame.f_code.co_filename
    caller_dir = Path(caller_file).parent

    # Create the results directory path
    results_dir = caller_dir / "results" / "clustering"
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Step 1: Extract and sample data
    clustering_df = extract_and_sample_data(l_instance, use_highlights, source_column)
    
    # Step 2: Cluster each concept
    all_results = []
    models = {}
    summaries = {}
    
    for concept_name in clustering_df['concept_name'].unique():
        concept_data = clustering_df[clustering_df['concept_name'] == concept_name].copy()
        
        if len(concept_data) < 5:
            print(f"Skipping '{concept_name}' - too few items ({len(concept_data)})")
            continue
        
        result_data, model, summary = cluster_concept_data(
            concept_data, concept_name, openai_api_key, use_openai_embeddings, use_openai_labels
        )
        
        all_results.append(result_data)
        models[concept_name] = model
        summaries[concept_name] = summary
    
    # Step 3: Combine results
    if not all_results:
        print("No successful clustering results")
        return None, None, None
    
    combined_df = pd.concat(all_results, ignore_index=True)
    combined_df['global_cluster_id'] = combined_df['concept_name'] + '_' + combined_df['cluster_id'].astype(str)
    
    print(f"COMPLETE! {len(combined_df)} items clustered across {len(summaries)} concepts")
    
    # Step 4: Save results
    data_type = 'highlights' if use_highlights else 'original_text'
    filename = results_dir / f"clustering_results_{data_type}.csv"
    combined_df.to_csv(filename, index=False)
    print(f"Saved: {filename}")
    
    return combined_df, models, summaries

# %%
# Traditional BERTopic output extraction
def extract_traditional_bertopic_output(results_df, models_dict, n_representative_docs=5, n_words=10):
    """Extract traditional BERTopic format from clustering results"""
    
    print("EXTRACTING TRADITIONAL BERTOPIC OUTPUT")
    
    all_topic_info = []
    all_representative_docs = {}
    topic_counter = 0
    
    for concept_name in results_df['concept_name'].unique():
        concept_data = results_df[results_df['concept_name'] == concept_name].copy()
        
        # Get the BERTopic model for this concept
        if concept_name in models_dict and models_dict[concept_name] is not None:
            topic_model = models_dict[concept_name]
            
            try:
                # Get traditional topic info from BERTopic
                bertopic_info = topic_model.get_topic_info()
                
                # Process each cluster in this concept
                for cluster_id in sorted(concept_data['cluster_id'].unique()):
                    cluster_data = concept_data[concept_data['cluster_id'] == cluster_id]
                    
                    if cluster_id == -1 or len(cluster_data) == 0:
                        continue
                    
                    # Find corresponding BERTopic topic info
                    bertopic_row = bertopic_info[bertopic_info['Topic'] == cluster_id]
                    
                    if len(bertopic_row) > 0:
                        bertopic_row = bertopic_row.iloc[0]
                        
                        # Extract topic words from BERTopic
                        try:
                            topic_words = topic_model.get_topic(cluster_id)
                            top_words = [word for word, score in topic_words[:n_words]]
                            word_scores = [score for word, score in topic_words[:n_words]]
                        except:
                            top_words = cluster_data['cluster_keywords'].iloc[0].split(', ')[:n_words]
                            word_scores = [1.0] * len(top_words)
                        
                        # Get representative documents
                        try:
                            if hasattr(topic_model, 'representative_docs_') and cluster_id in topic_model.representative_docs_:
                                representative_docs = topic_model.representative_docs_[cluster_id][:n_representative_docs]
                            else:
                                representative_docs = cluster_data.nlargest(n_representative_docs, 'concept_score')['text_content'].tolist()
                        except:
                            representative_docs = cluster_data.nlargest(n_representative_docs, 'concept_score')['text_content'].tolist()

                        # Create topic info row
                        topic_info_row = {
                            'Topic': topic_counter,
                            'Count': len(cluster_data),
                            'Name': bertopic_row.get('Name', cluster_data['cluster_name'].iloc[0]),
                            'Representation': top_words,
                            'Representative_Docs': representative_docs,
                            'Concept': concept_name,
                            'Original_Cluster_ID': cluster_id,
                            'Global_Cluster_ID': f"{concept_name}_{cluster_id}",
                            'Avg_Concept_Score': cluster_data['concept_score'].mean(),
                            'OpenAI_Label': cluster_data['openai_cluster_label'].iloc[0] if 'openai_cluster_label' in cluster_data.columns else '',
                            'Keywords_String': ', '.join(top_words),
                            'Word_Scores': word_scores
                        }
                        
                        all_topic_info.append(topic_info_row)
                        all_representative_docs[topic_counter] = representative_docs
                        
                        topic_counter += 1
                
            except Exception as e:
                print(f"Error processing BERTopic model: {e}")
    
    # Create final DataFrame
    if all_topic_info:
        topic_info_df = pd.DataFrame(all_topic_info)
        topic_info_df = topic_info_df.sort_values(['Concept', 'Count'], ascending=[True, False])
        
        # Reassign Topic IDs
        new_representative_docs = {}
        for new_idx, (old_idx, row) in enumerate(topic_info_df.iterrows()):
            old_topic_id = row['Topic']
            new_representative_docs[new_idx] = all_representative_docs[old_topic_id]
        
        topic_info_df = topic_info_df.reset_index(drop=True)
        topic_info_df['Topic'] = range(len(topic_info_df))
        
        print(f"Created traditional BERTopic output: {len(topic_info_df)} topics total")
        
        return topic_info_df, new_representative_docs
    else:
        print("No topic info created")
        return None, None

# %%
# Save traditional BERTopic outputs
def save_traditional_bertopic_output(topic_info_df, representative_docs_dict, base_filename="bertopic_output"):
    """Save in traditional BERTopic formats"""
    
    if topic_info_df is None:
        print("No data to save")
        return
    
    print("SAVING TRADITIONAL BERTOPIC OUTPUT")
    
    # Save topic info CSV
    csv_filename = f"{base_filename}_topic_info.csv"
    topic_info_df.to_csv(csv_filename, index=False)
    print(f"Saved topic info: {csv_filename}")
    
    # Save topic info JSON
    json_filename = f"{base_filename}_topic_info.json"
    topic_info_dict = topic_info_df.to_dict('records')
    with open(json_filename, 'w') as f:
        json.dump(topic_info_dict, f, indent=2, default=str)
    print(f"Saved topic info JSON: {json_filename}")
    
    # Save representative docs JSON
    repr_docs_filename = f"{base_filename}_representative_docs.json"
    with open(repr_docs_filename, 'w') as f:
        json.dump(representative_docs_dict, f, indent=2)
    print(f"Saved representative docs: {repr_docs_filename}")
    
    # Create summary view
    summary_cols = ['Topic', 'Count', 'Name', 'Concept', 'Keywords_String', 'OpenAI_Label']
    summary_df = topic_info_df[summary_cols].copy()
    summary_filename = f"{base_filename}_summary.csv"
    summary_df.to_csv(summary_filename, index=False)
    print(f"Saved summary view: {summary_filename}")
    
    return csv_filename, json_filename, repr_docs_filename, summary_filename

# %%
# Analysis utilities
def analyze_concept_sources(l_instance, source_column='source', save_plots=True, output_folder="figures/source_analysis", title="Topic Analysis by Source"):
    """Analyze concept matches by source with optional visualization"""
    
    if save_plots:
        os.makedirs(output_folder, exist_ok=True)
    
    print(f"Extracting data using source column '{source_column}'...")
    
    # Get source mapping
    doc_id_col = l_instance.doc_id_col
    source_mapping = l_instance.in_df.set_index(doc_id_col)[source_column].to_dict()
    
    # Get score data
    score_df = l_instance.get_score_df()
    
    print(f"Fixing data type mismatch: converting string doc_ids to int for mapping...")
    
    # Convert doc_ids to int for mapping
    score_df['source'] = score_df['document_id'].astype(int).map(source_mapping)
    
    # Rename sources for display: 'gpt' -> 'customgpt', everything else -> 'other'
    score_df['source'] = score_df['source'].apply(lambda x: 'customgpt' if x == 'gpt' else 'other')
    
    print(f"Score data: {len(score_df)} total scores")
    source_counts = score_df['source'].value_counts().to_dict()
    print(f"   Sources found: {source_counts}")
    
    # Count matches (score >= 1)
    matches_df = score_df[score_df['score'] >= 1]
    print(f"Total matches (score >= 1): {len(matches_df)}")

    if len(matches_df) == 0:
        print("No matches found (all scores are 0)")
        print(f"   Score distribution: {score_df['score'].value_counts().to_dict()}")
        return None
    
    matches_by_source = matches_df['source'].value_counts()
    print(f"   Matches by source: {matches_by_source.to_dict()}")
    
    # Create analysis
    print("Creating analysis summaries...")
    
    # Summary by topic and source
    topic_source_summary = matches_df.groupby(['concept_name', 'source']).agg({
        'document_id': 'count'
    }).rename(columns={'document_id': 'n_matches'}).reset_index()
    
    # Add total documents scored per topic-source
    total_scored = score_df.groupby(['concept_name', 'source']).agg({
        'document_id': 'count'
    }).rename(columns={'document_id': 'n_scored'}).reset_index()
    
    # Merge
    topic_source_summary = topic_source_summary.merge(
        total_scored, on=['concept_name', 'source'], how='right'
    ).fillna({'n_matches': 0}).astype({'n_matches': int})
    
    # Calculate rates
    topic_source_summary['match_rate'] = (
        topic_source_summary['n_matches'] / topic_source_summary['n_scored']
    ).round(4)
    
    print(f"TOPIC SOURCE ANALYSIS:")
    print(topic_source_summary)
    
    # Create pivot for visualization
    topic_pivot = topic_source_summary.pivot(
        index='concept_name', columns='source', values='n_matches'
    ).fillna(0).astype(int)
    
    # Add totals and percentages
    topic_pivot['total'] = topic_pivot.sum(axis=1)
    sources = [col for col in topic_pivot.columns if col != 'total']
    
    for source in sources:
        topic_pivot[f'{source}_pct'] = (
            topic_pivot[source] / topic_pivot['total'] * 100
        ).round(1)
    
    # topic_pivot = topic_pivot.sort_values('total', ascending=False)
    
    print(f"\nTOPIC PIVOT TABLE:")
    print(topic_pivot)
    
    # Create visualization
    if len(sources) >= 2:
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle(title, fontsize=16, fontweight='bold')
        
        # Colorblind-friendly colors: blue and pink
        colors = ['#1f77b4', '#e377c2']
        
        # 1. Stacked bar chart
        ax1 = axes[0]
        topic_pivot[sources].plot(kind='bar', stacked=True, ax=ax1, color=colors, alpha=0.8)
        ax1.set_title('Document Matches by Topic and Source')
        ax1.set_xlabel('Topic')
        ax1.set_ylabel('Number of Documents')
        ax1.legend(title='Source')
        ax1.tick_params(axis='x', rotation=45)
        ax1.set_xticklabels(ax1.get_xticklabels(), ha='right')
        
        # 2. Match rates
        ax2 = axes[1]
        match_rate_pivot = topic_source_summary.pivot(
            index='concept_name', columns='source', values='match_rate'
        ).fillna(0)
        
        match_rate_pivot.plot(kind='bar', ax=ax2, color=colors, alpha=0.8)
        ax2.set_title('Match Rate by Source')
        ax2.set_xlabel('Topic')
        ax2.set_ylabel('Match Rate (proportion)')
        ax2.legend(title='Source')
        ax2.tick_params(axis='x', rotation=45)
        ax2.set_xticklabels(ax2.get_xticklabels(), ha='right')
        
        plt.tight_layout()
        
        if save_plots:
            plt.savefig(f"{output_folder}/topic_source_analysis.png", dpi=300, bbox_inches='tight')
            print(f"Saved visualization to {output_folder}/topic_source_analysis.png")
        
        plt.show()
    
    # Summary stats
    total_docs_by_source = l_instance.in_df[source_column].value_counts()
    summary_stats = {
        'total_documents': len(l_instance.in_df),
        'documents_by_source': total_docs_by_source.to_dict(),
        'topics_analyzed': len(topic_pivot),
        'total_topic_matches': int(topic_pivot['total'].sum()),
        'matches_by_source': {source: int(topic_pivot[source].sum()) for source in sources}
    }
    
    print(f"\nSUMMARY STATISTICS:")
    print(f"   Total documents: {summary_stats['total_documents']:,}")
    for source, count in summary_stats['documents_by_source'].items():
        print(f"     - {source}: {count:,}")
    print(f"   Total topic matches: {summary_stats['total_topic_matches']:,}")
    for source, count in summary_stats['matches_by_source'].items():
        print(f"     - {source}: {count:,}")
    
    return {
        'topic_pivot': topic_pivot,
        'summary_df': topic_source_summary,
        'summary_stats': summary_stats
    }