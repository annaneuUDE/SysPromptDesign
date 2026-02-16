"""
Updated analysis utilities with IBM colorblind-safe palette
"""

import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
import matplotlib.colors as mcolors

# IBM Colorblind-Safe Core Colors
COLORS = {
    'blue': '#648FFF',
    'purple': '#785EF0',
    'magenta': '#DC267F',
    'orange': '#FE6100',
    'yellow': '#FFB000',
}

def lighten_color(color, amount=0.25):
    """Lighten a color by mixing with white"""
    rgb = np.array(mcolors.to_rgb(color))
    white = np.array([1, 1, 1])
    return mcolors.to_hex(rgb + (white - rgb) * amount)

def darken_color(color, amount=0.3):
    """Darken a color"""
    rgb = np.array(mcolors.to_rgb(color))
    return mcolors.to_hex(rgb * (1 - amount))

# Publication-ready parameters - WIDE FOR PAPER
FIGURE_WIDTH = 18
FIGURE_HEIGHT = 5
DPI = 300
FONT_SIZE_TITLE = 16
FONT_SIZE_AXIS_LABEL = 14
FONT_SIZE_TICK_LABEL = 12
FONT_SIZE_LEGEND = 12
ALPHA = 0.9
BAR_EDGE_WIDTH = 1.5

# Set matplotlib style
plt.rcParams.update({
    'font.size': 12,
    'axes.titlesize': FONT_SIZE_TITLE,
    'axes.labelsize': FONT_SIZE_AXIS_LABEL,
    'xtick.labelsize': FONT_SIZE_TICK_LABEL,
    'ytick.labelsize': FONT_SIZE_TICK_LABEL,
    'legend.fontsize': FONT_SIZE_LEGEND,
    'font.family': 'sans-serif',
    'axes.spines.top': False,
    'axes.spines.right': False,
})

# Built-in topic mapping based on EXACT names in the data
TOPIC_MAPPING = {
    'AI Role and Identity': 'ROLE',
    'Capabilities and Domain Specifics': 'CAPB',
    'Communication Style and Structure': 'COMM',
    'Compliance, Safety and Security': 'SAFE',
    'Deployment and Operation': 'DEOP',
    'Intrinsic Values and Principles': 'VALS',
    'Response Quality': 'QUAL'
}

def analyze_concept_sources(l_instance, source_column='source', save_plots=True, 
                           output_folder="figures/source_analysis", 
                           title="Chunk-Level Topic Analysis by Source"):
    """
    Analyze concept matches by source with IBM colorblind-safe visualization
    
    Parameters:
    -----------
    l_instance : LLooM instance
    source_column : str
        Column name for source in the dataframe
    save_plots : bool
        Whether to save the plots
    output_folder : str
        Folder to save plots
    title : str
        Main title for the plot
    """
    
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
    
    # Print unique sources before renaming for debugging
    print(f"   Unique sources before renaming: {score_df['source'].unique()}")
    
    # Rename sources for display: gpt -> Community-Designed, other -> Developer-Designed
    # Handle multiple possible names
    def rename_source(x):
        if pd.isna(x):
            return 'Unknown'
        x_lower = str(x).lower().strip()
        if x_lower in ['gpt', 'customgpt', 'community']:
            return 'Purpose-Configuration'
        else:
            return 'Multi-Purpose'
    
    score_df['source'] = score_df['source'].apply(rename_source)
    print(f"   Unique sources after renaming: {score_df['source'].unique()}")
    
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
    
    # Apply built-in topic name mapping - EXACT MATCH ONLY
    matches_df['display_name'] = matches_df['concept_name'].map(TOPIC_MAPPING)
    # If no match, keep original
    matches_df['display_name'] = matches_df['display_name'].fillna(matches_df['concept_name'])
    
    print(f"   Unique concept names: {matches_df['concept_name'].unique()}")
    print(f"   After mapping: {matches_df['display_name'].unique()}")
    
    # Create analysis
    print("Creating analysis summaries...")
    
    # Summary by topic and source
    topic_source_summary = matches_df.groupby(['display_name', 'source']).agg({
        'document_id': 'count'
    }).rename(columns={'document_id': 'n_matches'}).reset_index()
    
    # Add total documents scored per topic-source
    score_df_mapped = score_df.copy()
    score_df_mapped['display_name'] = score_df_mapped['concept_name'].map(TOPIC_MAPPING)
    score_df_mapped['display_name'] = score_df_mapped['display_name'].fillna(score_df_mapped['concept_name'])
    
    total_scored = score_df_mapped.groupby(['display_name', 'source']).agg({
        'document_id': 'count'
    }).rename(columns={'document_id': 'n_scored'}).reset_index()
    
    # Merge
    topic_source_summary = topic_source_summary.merge(
        total_scored, on=['display_name', 'source'], how='right'
    ).fillna({'n_matches': 0}).astype({'n_matches': int})
    
    # Calculate rates
    topic_source_summary['match_rate'] = (
        topic_source_summary['n_matches'] / topic_source_summary['n_scored']
    ).round(4)
    
    print(f"TOPIC SOURCE ANALYSIS:")
    print(topic_source_summary)
    
    # Create pivot for visualization
    topic_pivot = topic_source_summary.pivot(
        index='display_name', columns='source', values='n_matches'
    ).fillna(0).astype(int)
    
    # Add totals and percentages
    topic_pivot['total'] = topic_pivot.sum(axis=1)
    sources = [col for col in topic_pivot.columns if col != 'total']
    
    for source in sources:
        topic_pivot[f'{source}_pct'] = (
            topic_pivot[source] / topic_pivot['total'] * 100
        ).round(1)
    
    print(f"\nTOPIC PIVOT TABLE:")
    print(topic_pivot)
    
    # Sort alphabetically by topic name
    topic_pivot = topic_pivot.sort_index()
    topic_order = topic_pivot.index.tolist()
    
    # Create visualization with IBM colors - SIDE BY SIDE FOR PAPER
    if len(sources) >= 2:
        fig, axes = plt.subplots(1, 2, figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))
        fig.suptitle(title, fontsize=FONT_SIZE_TITLE + 2, fontweight='bold', y=0.98)
        
        # IBM Colorblind-friendly CUTE colors: Blue and Magenta (pink!)
        source_colors = {
            'Purpose-Configuration': COLORS['blue'],      # Pretty blue
            'Multi-Purpose': COLORS['magenta']    # Hot pink!
        }
        colors = [source_colors.get(s, COLORS['purple']) for s in sources]
        
        # 1. Stacked bar chart (LEFT)
        ax1 = axes[0]
        
        # Create vertical stacked bars
        x_pos = np.arange(len(topic_order))
        bottom = np.zeros(len(topic_order))
        
        for idx, source in enumerate(sources):
            values = [topic_pivot.loc[topic, source] for topic in topic_order]
            ax1.bar(x_pos, values, bottom=bottom,
                   color=colors[idx], alpha=ALPHA, label=source,
                   edgecolor='white', linewidth=BAR_EDGE_WIDTH)
            bottom += values
        
        # Styling
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(topic_order, rotation=0, ha='center', fontsize=FONT_SIZE_TICK_LABEL)
        ax1.set_xlabel('Topic', fontsize=FONT_SIZE_AXIS_LABEL, fontweight='bold')
        ax1.set_ylabel('Number of Documents', fontsize=FONT_SIZE_AXIS_LABEL, fontweight='bold')
        ax1.set_title('Document Matches', 
                     fontsize=FONT_SIZE_TITLE, fontweight='bold', pad=15)
        ax1.legend(frameon=True, fancybox=True, 
                  fontsize=FONT_SIZE_LEGEND, loc='upper right')
        ax1.grid(True, axis='y', alpha=0.3, linestyle='-', linewidth=0.8)
        ax1.set_axisbelow(True)
        
        # 2. Match rates (RIGHT)
        ax2 = axes[1]
        match_rate_pivot = topic_source_summary.pivot(
            index='display_name', columns='source', values='match_rate'
        ).fillna(0)
        
        # Sort by same order
        match_rate_pivot = match_rate_pivot.reindex(topic_order)
        
        # Create grouped bars
        x = np.arange(len(topic_order))
        width = 0.35
        
        for idx, source in enumerate(sources):
            values = [match_rate_pivot.loc[topic, source] for topic in topic_order]
            offset = (idx - len(sources)/2 + 0.5) * width
            ax2.bar(x + offset, values, width,
                   color=colors[idx], alpha=ALPHA, label=source,
                   edgecolor='white', linewidth=BAR_EDGE_WIDTH)
        
        # Styling
        ax2.set_xticks(x)
        ax2.set_xticklabels(topic_order, rotation=0, ha='center', fontsize=FONT_SIZE_TICK_LABEL)
        ax2.set_xlabel('Topic', fontsize=FONT_SIZE_AXIS_LABEL, fontweight='bold')
        ax2.set_ylabel('Match Rate (Proportion)', fontsize=FONT_SIZE_AXIS_LABEL, fontweight='bold')
        ax2.set_ylim(0, 1.0)  # Always 0-100% for comparability
        ax2.set_title('Match Rate', 
                     fontsize=FONT_SIZE_TITLE, fontweight='bold', pad=15)
        ax2.legend(frameon=True, fancybox=True,
                  fontsize=FONT_SIZE_LEGEND, loc='upper right')
        ax2.grid(True, axis='y', alpha=0.3, linestyle='-', linewidth=0.8)
        ax2.set_axisbelow(True)
        
        plt.tight_layout()
        
        if save_plots:
            # Extract first word from title for filename
            first_word = title.split()[0].lower()
            
            # Use the specified path
            pdf_filename = f"/data/anna/git/SystemPromptDesign/figures/source_analysis/{first_word}_topic_source_analysis.pdf"
            plt.savefig(pdf_filename, format='pdf', dpi=DPI, bbox_inches='tight',
                       facecolor='white', edgecolor='none')
            print(f"Saved PDF: {pdf_filename}")
            
            png_filename = f"/data/anna/git/SystemPromptDesign/figures/source_analysis/{first_word}_topic_source_analysis.png"
            plt.savefig(png_filename, dpi=DPI, bbox_inches='tight',
                       facecolor='white', edgecolor='none')
            print(f"Saved PNG: {png_filename}")
        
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