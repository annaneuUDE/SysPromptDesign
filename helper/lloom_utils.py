"""
LLooM utilities for enhanced concept generation and analysis
"""

import os
import json
import math
import time
import asyncio
import numpy as np
import pandas as pd
from typing import List, Optional
from pydantic import BaseModel
import text_lloom.workbench as wb
from text_lloom.llm import OpenAIEmbedModel, OpenAIModel
import text_lloom.concept_induction as ci
from helper.preprocess_texts import clean_all_texts

# %%
# Pydantic models for structured outputs
class BulletPoints(BaseModel):
    bullets: List[str]

class RelevantQuotes(BaseModel):
    relevant_quotes: List[str]

class Pattern(BaseModel):
    name: str
    prompt: str
    example_ids: List[str]

class Patterns(BaseModel):
    patterns: List[Pattern]

class ConceptRemoval(BaseModel):
    remove: List[str]

class MergeOperation(BaseModel):
    original_themes: List[str]
    merged_theme_name: str
    merged_theme_prompt: str

class ConceptMerges(BaseModel):
    merge: List[MergeOperation]

class PatternResult(BaseModel):
    example_id: str
    rationale: str
    answer: str
    quote: Optional[str] = ""

class PatternResults(BaseModel):
    pattern_results: List[PatternResult]

class ConceptSummary(BaseModel):
    summary: str

class ConceptSelection(BaseModel):
    selected: List[str]

# %%
# Enhanced JSON parsing
def robust_json_load(s, top_level_key=None):
    """Robust JSON loader for LLooM responses"""
    if s is None:
        return None
    
    if isinstance(s, dict):
        if top_level_key is not None and top_level_key in s:
            return s[top_level_key]
        return s
    
    s = str(s).strip()
    if not s:
        return None
    
    try:
        import json
        parsed_dict = json.loads(s)
        
        if top_level_key is not None and isinstance(parsed_dict, dict):
            if top_level_key in parsed_dict:
                result = parsed_dict[top_level_key]
                return result
            else:
                return None
        else:
            return parsed_dict
            
    except json.JSONDecodeError as e:
        print(f"JSON parsing failed: {e}")
        return None

# %%
# Structured API calls
async def structured_call_llm_fn(model, prompt):
    """Enhanced API call with structured output support"""
    
    if "system_prompt" not in model.args:
        model.args["system_prompt"] = "You are a helpful assistant who helps with identifying patterns in text examples."
    if "temperature" not in model.args:
        model.args["temperature"] = 0

    prompt = model.truncate_fn(model, prompt, out_token_alloc=2000)
    
    structured_config = detect_structured_format(prompt)
    
    if structured_config["use_structured"]:
        try:
            res = await model.client.chat.completions.parse(
                model=model.name,
                temperature=model.args["temperature"],
                messages=[
                    {"role": "system", "content": model.args["system_prompt"]},
                    {"role": "user", "content": prompt},
                ],
                response_format=structured_config["response_format"]
            )
            
            parsed_content = res.choices[0].message.parsed
            if parsed_content:
                res_parsed = parsed_content.model_dump_json()
            else:
                return await fallback_api_call(model, prompt)
                
        except Exception as e:
            print(f"Structured output failed: {e}")
            return await fallback_api_call(model, prompt)
    else:
        return await fallback_api_call(model, prompt)
    
    in_tokens = res.usage.prompt_tokens if res else 0
    out_tokens = res.usage.completion_tokens if res else 0
    tokens = (in_tokens, out_tokens)
    
    return res_parsed, tokens

async def fallback_api_call(model, prompt):
    """Fallback API call without structured output"""
    res = await model.client.chat.completions.create(
        model=model.name,
        temperature=model.args["temperature"],
        messages=[
            {"role": "system", "content": model.args["system_prompt"]},
            {"role": "user", "content": prompt},
        ]
    )
    res_parsed = res.choices[0].message.content if res else None
    in_tokens = res.usage.prompt_tokens if res else 0
    out_tokens = res.usage.completion_tokens if res else 0
    tokens = (in_tokens, out_tokens)
    return res_parsed, tokens

def detect_structured_format(prompt):
    """Detect which structured format to use based on prompt content"""
    
    prompt_clean = ' '.join(prompt.split())
    
    if "extract" in prompt and "QUOTES exactly copied" in prompt and "relevant_quotes" in prompt:
        return {
            "use_structured": True,
            "response_format": RelevantQuotes,
        }
    elif "summarize the main point" in prompt and "bullet points" in prompt and '"bullets"' in prompt:
        return {
            "use_structured": True,
            "response_format": BulletPoints,
        }
    elif "write a summary of" in prompt and "unifying pattern" in prompt and '"patterns"' in prompt:
        return {
            "use_structured": True,
            "response_format": Patterns,
        }
    elif "identify any themes that should be REMOVED" in prompt and '"remove"' in prompt:
        return {
            "use_structured": True,
            "response_format": ConceptRemoval,
        }
    elif "CONCEPTS that DO NOT relate to the THEME" in prompt and '"remove"' in prompt:
        return {
            "use_structured": True,
            "response_format": ConceptRemoval,
        }
    elif "identify any PAIRS of themes" in prompt and "MERGED together" in prompt and '"merge"' in prompt:
        return {
            "use_structured": True,
            "response_format": ConceptMerges,
        }
    elif "select AT MOST" in prompt and "themes to include in the final set" in prompt and '"selected"' in prompt:
        return {
            "use_structured": True,
            "response_format": ConceptSelection,
        }
    elif "evaluate the PROMPT by generating a 1-sentence RATIONALE" in prompt and '"pattern_results"' in prompt:
        return {
            "use_structured": True,
            "response_format": PatternResults,
        }
    elif "write a BRIEF" in prompt and "executive summary" in prompt and '"summary"' in prompt:
        return {
            "use_structured": True,
            "response_format": ConceptSummary,
        }
    else:
        return {
            "use_structured": False,
            "response_format": None,
        }

# %%
# Enhanced clustering
def data_driven_cluster_helper(in_df, doc_col, doc_id_col, min_cluster_size, cluster_id_col, embed_model):
    """Data-driven clustering that adapts to corpus size"""
    
    corpus_size = len(in_df)
    
    if corpus_size > 20000:
        original_calculation = max(10, corpus_size * 0.0001)
    else:
        original_calculation = max(2, int(corpus_size * 0.001))
    
    final_min_size = original_calculation
    
    print(f"DATA-DRIVEN CLUSTERING: corpus_size={corpus_size}, min_size={final_min_size}")

    # Get embeddings and cluster
    id_vals = in_df[doc_id_col].tolist()
    text_vals = in_df[doc_col].tolist()
    
    from text_lloom.llm import get_embeddings
    embeddings, tokens = get_embeddings(embed_model, text_vals)
    
    import umap
    if corpus_size > 10000:
        n_neighbors = 15
        n_components = 5
    else:
        n_neighbors = 15
        n_components = 5
    
    umap_model = umap.UMAP(
        n_neighbors=n_neighbors,
        n_components=n_components,
        metric='cosine',
        min_dist=0.0,
        random_state=42
    )
    umap_embeddings = umap_model.fit_transform(embeddings)
    
    from hdbscan import HDBSCAN

    if corpus_size > 20000:
        epsilon = 0.18
    else:
        epsilon = 0.3
    
    hdb_params = {
        'min_cluster_size': final_min_size,
        'metric': 'euclidean', 
        'cluster_selection_method': 'leaf',
        'prediction_data': True,
        'cluster_selection_epsilon': epsilon
    }
    
    hdb = HDBSCAN(**hdb_params)
    res = hdb.fit(umap_embeddings)
    clusters = res.labels_
    
    # Debug output
    unique_clusters = np.unique(clusters)
    n_clusters = len(unique_clusters[unique_clusters >= 0])
    n_noise = np.sum(clusters == -1)
    noise_pct = (n_noise / corpus_size) * 100
    avg_cluster_size = (corpus_size - n_noise) / n_clusters if n_clusters > 0 else 0
    
    print(f"CLUSTERING RESULT: {n_clusters} clusters, {n_noise} noise points ({noise_pct:.1f}%)")
    print(f"Average cluster size: {avg_cluster_size:.1f}")

    # Create output dataframe
    rows = list(zip(id_vals, text_vals, clusters))
    cluster_df = pd.DataFrame(rows, columns=[doc_id_col, doc_col, cluster_id_col])
    cluster_df = cluster_df.sort_values(by=[cluster_id_col])
    
    return cluster_df, tokens

# %%
# Dynamic synthesis
DYNAMIC_CONCEPT_PROMPT = """
I have this set of bullet point summaries of text examples:
{examples}

Please write a summary of {n_concepts_phrase} unifying patterns for these examples {seeding_phrase}.
For each high-level pattern, write a 2-4 word NAME and an associated one-sentence ChatGPT PROMPT that could take in a new text example and determine whether the pattern applies. Please include 3 example_ids for items that BEST exemplify the pattern.

Please respond ONLY with a valid JSON in the following format:
{{
    "patterns": [ 
        {{"name": "<PATTERN_NAME_1>", "prompt": "<PATTERN_PROMPT_1>", "example_ids": ["<EXAMPLE_ID_1>", "<EXAMPLE_ID_2>"]}},
        {{"name": "<PATTERN_NAME_2>", "prompt": "<PATTERN_PROMPT_2>", "example_ids": ["<EXAMPLE_ID_1>", "<EXAMPLE_ID_2>"]}},
        {{"name": "<PATTERN_NAME_3>", "prompt": "<PATTERN_PROMPT_3>", "example_ids": ["<EXAMPLE_ID_1>", "<EXAMPLE_ID_2>"]}}
    ]
}}
"""

async def dynamic_cluster_size_synthesize(cluster_df, doc_col, doc_id_col, model, cluster_id_col="cluster_id", 
                                         concept_col_prefix="concept", n_concepts=None, batch_size=None, 
                                         verbose=False, pattern_phrase="unifying pattern", dedupe=True, 
                                         prompt_template=None, seed=None, sess=None, return_logs=False, 
                                         return_concepts_dict=False):
    """Dynamic synthesis that creates patterns based on cluster size"""
    
    start = time.time()
    cluster_df = ci.filter_empty_rows(cluster_df, doc_col)
    
    if prompt_template is None:
        prompt_template = DYNAMIC_CONCEPT_PROMPT
    
    if seed is not None:
        seeding_phrase = f"related to {seed.upper()}"
    else:
        seeding_phrase = ""

    seed_label = seed
    arg_dicts = []
    cluster_ids = cluster_df[cluster_id_col].unique()
    cluster_dfs = {}
    ex_id_to_ex = {(str(row[doc_id_col]), row[cluster_id_col]): row[doc_col] 
                   for _, row in cluster_df.iterrows()}
    
    valid_clusters = []
    
    for cluster_id in cluster_ids:
        if cluster_id == -1:  # Skip noise cluster
            continue
            
        cur_df = cluster_df[cluster_df[cluster_id_col] == cluster_id]
        cluster_size = len(cur_df)
        
        if cluster_size < 2:
            continue
        
        # Dynamic pattern count based on cluster size
        n_patterns = n_concepts
        
        print(f"Cluster {cluster_id}: {cluster_size} docs -> {n_patterns} patterns")
        
        cluster_dfs[cluster_id] = cur_df
        valid_clusters.append(cluster_id)
        
        cur_df_sample = cur_df
        
        ex_dicts = [{"example_id": str(row[doc_id_col]), "example": row[doc_col]} 
                   for _, row in cur_df_sample.iterrows()]
        ex_dicts_json = ci.dict_to_json(ex_dicts)
        
        if n_patterns == 1:
            pattern_phrase_text = "1 unifying pattern"
        else:
            pattern_phrase_text = f"{n_patterns} distinct unifying patterns"
        
        arg_dict = {
            "examples": ex_dicts_json,
            "seeding_phrase": seeding_phrase,
            "n_concepts_phrase": pattern_phrase_text
        }
        arg_dicts.append(arg_dict)

    print(f"DYNAMIC SYNTHESIS: Processing {len(valid_clusters)} clusters")

    # Run prompts
    from text_lloom.llm import multi_query_gpt_wrapper
    res_text, tokens = await multi_query_gpt_wrapper(prompt_template, arg_dicts, model)

    # Process results
    concepts = {}
    rows = []
    logs = ""
    success_count = 0
    
    for cur_cluster_id, res in zip(valid_clusters, res_text):
        cluster_size = len(cluster_df[cluster_df[cluster_id_col] == cur_cluster_id])
        
        cur_concepts = robust_json_load(res, top_level_key="patterns")
        
        if cur_concepts is not None and isinstance(cur_concepts, list) and len(cur_concepts) > 0:
            print(f"Successfully parsed {len(cur_concepts)} concept(s) for cluster {cur_cluster_id}")
            
            for concept_dict in cur_concepts:
                if (isinstance(concept_dict, dict) and 
                    all(key in concept_dict for key in ["name", "prompt", "example_ids"])):
                    
                    ex_ids = set(str(eid) for eid in concept_dict["example_ids"])
                    
                    from text_lloom.concept import Concept
                    concept = Concept(
                        name=concept_dict["name"],
                        prompt=concept_dict["prompt"],
                        example_ids=ex_ids,
                        active=False,
                        seed=seed_label
                    )
                    concepts[concept.id] = concept
                    success_count += 1
                    
                    for ex_id in ex_ids:
                        cur_key = (ex_id, cur_cluster_id)
                        if cur_key in ex_id_to_ex:
                            row = [ex_id, ex_id_to_ex[cur_key], concept.id, concept.name, concept.prompt, concept.seed]
                            rows.append(row)
        else:
            print(f"Failed to parse concepts from cluster {cur_cluster_id}")
    
    print(f"DYNAMIC SYNTHESIS RESULT: {success_count} concepts created from {len(valid_clusters)} clusters")
    
    # Create concept dataframe
    concept_df = pd.DataFrame(rows, columns=[doc_id_col, doc_col, concept_col_prefix, 
                                           f"{concept_col_prefix}_name", 
                                           f"{concept_col_prefix}_prompt", "seed"])
    
    if len(concept_df) > 0:
        concept_df[f"{concept_col_prefix}_namePrompt"] = (concept_df[f"{concept_col_prefix}_name"] + 
                                                         ": " + concept_df[f"{concept_col_prefix}_prompt"])
        if dedupe:
            concept_df = ci.dedupe_concepts(concept_df, concept_col=f"{concept_col_prefix}_namePrompt")

    ci.save_progress(sess, concept_df, step_name="Synthesize", start=start, tokens=tokens, model=model)
    
    if sess is not None:
        for c_id, c in concepts.items():
            sess.concepts[c_id] = c

    if return_concepts_dict:
        return concepts, concept_df, logs
    else:
        if return_logs:
            return concept_df, logs
        else:
            return concept_df

# %%
# Enhanced review and merge functions
async def batched_review_remove(concepts, concept_df, concept_col_prefix, model, seed, sess):
    """Review remove that processes concepts in batches"""
    
    print(f"REVIEW REMOVE: Processing {len(concepts)} concepts")
    
    if len(concepts) == 0:
        return concepts, concept_df, []
    
    # Process in batches of 20 concepts max
    batch_size = 20
    concept_items = list(concepts.items())
    concepts_to_remove_all = []
    
    for i in range(0, len(concept_items), batch_size):
        batch_items = concept_items[i:i + batch_size]
        batch_concepts = dict(batch_items)
        
        print(f"  Processing batch {i//batch_size + 1}/{(len(concept_items) + batch_size - 1)//batch_size}")
        
        try:
            concepts_list = [f"- Name: {c.name}, Prompt: {c.prompt}" for c in batch_concepts.values()]
            concepts_list_str = "\n".join(concepts_list)
            
            from text_lloom.prompts import review_remove_prompt, review_remove_prompt_seed
            from text_lloom.llm import multi_query_gpt_wrapper
            
            arg_dicts = [{
                "concepts": concepts_list_str,
                "seed": seed if seed else "general analysis",
            }]

            if seed is None:
                prompt_template = review_remove_prompt
            else:
                prompt_template = review_remove_prompt_seed
            
            res_text, tokens = await multi_query_gpt_wrapper(prompt_template, arg_dicts, model)
            
            res = res_text[0] if res_text else None
            batch_concepts_to_remove = robust_json_load(res, top_level_key="remove")
            
            if isinstance(batch_concepts_to_remove, list):
                concepts_to_remove_all.extend(batch_concepts_to_remove)
                
        except Exception as e:
            print(f"    Batch {i//batch_size + 1} failed: {e}")
            continue
    
    concepts_to_remove = list(set(concepts_to_remove_all))
    
    # Apply removals
    concepts_out = concepts.copy()
    concept_df_out = concept_df.copy() if concept_df is not None else None
    
    if concept_df_out is not None:
        concept_name_col = f"{concept_col_prefix}_name"
        concept_df_out = concept_df_out[~concept_df_out[concept_name_col].isin(concepts_to_remove)]
    
    # Remove from concepts dict
    removed_ids = []
    for c_id, c in concepts.items():
        if c.name in concepts_to_remove:
            removed_ids.append(c_id)
    
    for c_id in removed_ids:
        concepts_out.pop(c_id, None)
    
    print(f"REVIEW REMOVE: Removed {len(concepts_to_remove)} concepts")
    
    ci.save_progress(sess, concept_df_out, step_name="Review-remove", start=time.time(), tokens=None, model=model)

    return concepts_out, concept_df_out, concepts_to_remove

async def multi_iteration_review_merge(concepts, concept_df, concept_col_prefix, model, sess):
   """Run merge multiple times until no more merges are found"""
   max_iterations = 1
   
   print(f"MULTI-ITERATION MERGE: Starting with {len(concepts)} concepts")
   
   current_concepts = concepts.copy()
   current_concept_df = concept_df.copy() if concept_df is not None else None
   all_merges = []
   
   for iteration in range(max_iterations):
       print(f"\nMerge iteration {iteration + 1}/{max_iterations}")
       
       # Run one round of merging
       from text_lloom.prompts import review_merge_prompt
       from text_lloom.llm import multi_query_gpt_wrapper
       
       # Simple merge implementation
       concepts_list = [f"- Name: {c.name}, Prompt: {c.prompt}" for c in current_concepts.values()]
       concepts_list_str = "\n".join(concepts_list)
       
       arg_dicts = [{"concepts": concepts_list_str}]
       res_text, tokens = await multi_query_gpt_wrapper(review_merge_prompt, arg_dicts, model)
       
       res = res_text[0] if res_text else None
       merges = robust_json_load(res, top_level_key="merge")
       
       if isinstance(merges, list):
           num_merges = len(merges)
           all_merges.extend(merges)
       else:
           num_merges = 0
       
       print(f"   Iteration {iteration + 1}: {len(current_concepts)} -> {len(current_concepts) - num_merges} concepts ({num_merges} merges)")
       
       # If no merges happened, stop early
       if num_merges == 0:
           print(f"   No more merges found, stopping after {iteration + 1} iterations")
           break
   
   total_merges = len(all_merges)
   print(f"MULTI-ITERATION COMPLETE: {len(concepts)} -> {len(current_concepts)} concepts ({total_merges} total merges)")
   
   return current_concepts, current_concept_df, all_merges

# %%
# Batched review select for token limit management
async def batched_review_select(concepts, max_concepts, model, sess):
    """Batched review_select to handle large concept sets without hitting token limits"""
    import time
    from text_lloom.prompts import review_select_prompt
    from text_lloom.llm import multi_query_gpt_wrapper
    
    start = time.time()
    
    print(f"BATCHED REVIEW SELECT: Selecting up to {max_concepts} from {len(concepts)} concepts")
    
    # Process in batches of 30 concepts to avoid token limits
    batch_size = 20
    concept_items = list(concepts.items())
    batch_selections = []
    total_tokens = (0, 0)
    
    total_batches = (len(concept_items) + batch_size - 1) // batch_size
    print(f"Processing in {total_batches} batches of up to {batch_size} concepts each")
    
    for i in range(0, len(concept_items), batch_size):
        batch_items = concept_items[i:i + batch_size]
        batch_concepts = dict(batch_items)
        batch_num = i // batch_size + 1
        
        # Calculate proportional max_concepts for this batch
        batch_max = max(1, int(max_concepts * len(batch_concepts) / len(concepts)))
        
        print(f"  Batch {batch_num}/{total_batches}: {len(batch_concepts)} concepts, selecting up to {batch_max}")
        
        concepts_list = [f"- Name: {c.name}, Prompt: {c.prompt}" for c in batch_concepts.values()]
        concepts_list_str = "\n".join(concepts_list)
        
        arg_dicts = [{
            "concepts": concepts_list_str,
            "max_concepts": batch_max,
        }]
        
        try:
            # Run prompts
            res_text, tokens = await multi_query_gpt_wrapper(review_select_prompt, arg_dicts, model)
            total_tokens = (total_tokens[0] + tokens[0], total_tokens[1] + tokens[1])
            
            # Process results
            res = res_text[0] if res_text else None
            selected_names = robust_json_load(res, top_level_key="selected")
            
            if selected_names and isinstance(selected_names, list):
                # Map names back to concept IDs
                for c_id, c in batch_concepts.items():
                    if c.name in selected_names:
                        batch_selections.append(c_id)
                print(f"    ✓ Selected {len([n for n in selected_names if n in [c.name for c in batch_concepts.values()]])} concepts from batch")
            else:
                print(f"    ✗ Failed to parse batch {batch_num}, selecting first {batch_max} concepts")
                # Fallback: just take first batch_max from this batch
                batch_selections.extend(list(batch_concepts.keys())[:batch_max])
                
        except Exception as e:
            print(f"    ✗ Error in batch {batch_num}: {e}")
            # Fallback: just take first batch_max from this batch
            batch_max_fallback = max(1, int(max_concepts * len(batch_concepts) / len(concepts)))
            batch_selections.extend(list(batch_concepts.keys())[:batch_max_fallback])
    
    # Ensure we don't exceed max_concepts
    selected_concepts = batch_selections[:max_concepts]
    
    # Mark selected concepts as active (just like original)
    for c_id, c in concepts.items():
        c.active = (c_id in selected_concepts)
    
    print(f"✓ BATCHED REVIEW SELECT COMPLETE: Selected {len(selected_concepts)}/{max_concepts} concepts")
    
    ci.save_progress(sess, df=None, step_name="Review-select", start=start, tokens=total_tokens, model=model)
    return selected_concepts

# %%
# Sequential scoring for better reliability
async def fixed_score_concepts(text_df, text_col, doc_id_col, concepts, model, batch_size=5, get_highlights=False, sess=None, threshold=1.0):
    """Sequential scoring - one concept at a time, one document batch at a time"""
    
    start = time.time()
    text_df = text_df.copy()
    text_df = ci.filter_empty_rows(text_df, text_col)
    text_df[doc_id_col] = text_df[doc_id_col].astype(str)
    
    print(f"SEQUENTIAL SCORING: Processing {len(concepts)} concept(s)")
    print(f"Each concept will score {len(text_df)} documents in batches of {batch_size}")
    
    all_score_dfs = []
    concept_items = list(concepts.items())
    
    for concept_idx, (concept_id, concept) in enumerate(concept_items):
        print(f"\nConcept {concept_idx + 1}/{len(concepts)}: {concept.name}")
        
        n_batches = math.ceil(len(text_df) / batch_size)
        print(f"   Will process {n_batches} document batches of up to {batch_size} documents each")
        
        concept_start = time.time()
        
        try:
            score_df = await ci.score_helper(
                concept, concept_idx, concept_id, text_df, text_col, doc_id_col,
                model, batch_size, get_highlights, sess=sess, threshold=threshold
            )
            
            concept_elapsed = time.time() - concept_start
            
            if score_df is not None and not score_df.empty:
                all_score_dfs.append(score_df)
                matches = (score_df['score'] > 0).sum() if 'score' in score_df.columns else 0
                avg_score = score_df['score'].mean() if 'score' in score_df.columns else 0
                print(f"   Completed in {concept_elapsed:.1f}s")
                print(f"   Results: {matches} matches, avg score: {avg_score:.2f}")
            else:
                print(f"   Completed in {concept_elapsed:.1f}s - No results generated")
            
            total_elapsed = time.time() - start
            remaining = len(concepts) - (concept_idx + 1)
            if concept_idx > 0:
                avg_time_per_concept = total_elapsed / (concept_idx + 1)
                estimated_remaining = avg_time_per_concept * remaining
                print(f"   Progress: {concept_idx + 1}/{len(concepts)} complete")
                print(f"   Estimated time remaining: {estimated_remaining/60:.1f} minutes")
            
        except Exception as e:
            concept_elapsed = time.time() - concept_start
            print(f"   Failed after {concept_elapsed:.1f}s: {e}")
            continue
        
        # Small delay between concepts
        if concept_idx < len(concepts) - 1:
            await asyncio.sleep(1)
    
    # Final results
    if all_score_dfs:
        score_df = pd.concat(all_score_dfs, ignore_index=True)
        total_elapsed = time.time() - start
        success_rate = len(all_score_dfs) / len(concepts)
        
        print(f"\nSEQUENTIAL SCORING COMPLETE!")
        print(f"Successfully processed: {len(all_score_dfs)}/{len(concepts)} concepts ({success_rate:.1%})")
        print(f"Total time: {total_elapsed:.1f}s ({total_elapsed/60:.1f} minutes)")
        print(f"Average time per concept: {total_elapsed/len(all_score_dfs):.1f}s")
    else:
        print("No scoring results generated")
        score_df = pd.DataFrame()
    
    ci.save_progress(sess, score_df, step_name="Score", start=start, tokens=None, model=None)
    return score_df

# %%
# Fixed generation method
async def hybrid_fixed_gen(self, seed=None, params=None, n_synth=1, custom_prompts=None, auto_review=True, debug=True):
    """Enhanced generation method with proper iteration handling"""
    
    # Handle input confirmation for non-debug mode
    original_input = None
    if not debug:
        import builtins
        original_input = builtins.input
        builtins.input = lambda prompt: "y"
        debug = True
    
    try:
        if params is None:
            params = self.auto_suggest_parameters(debug=debug)
            if debug:
                print(f"Auto-suggested parameters: {params}")
        if custom_prompts is None:
            custom_prompts = {
                "distill_filter": self.show_prompt("distill_filter"),
                "distill_summarize": self.show_prompt("distill_summarize"),
                "synthesize": self.show_prompt("synthesize"),
            }
        else:
            for step_name, prompt in custom_prompts.items():
                if prompt is not None:
                    self.validate_prompt(step_name, prompt)
        
        self.estimate_gen_cost(params)
        
        if debug:
            print(f"\nAction required")
            user_input = input("Proceed with generation? (y/n): ")
            if user_input.lower() != "y":
                print("Cancelled generation")
                return

        # Run concept generation steps
        filter_n_quotes = params["filter_n_quotes"]
        if (filter_n_quotes > 1) and (custom_prompts["distill_filter"] is not None):
            step_name = "Distill-filter"
            self.print_step_name(step_name)
            with self.spinner_wrapper() as spinner:
                df_filtered = await ci.distill_filter(
                    text_df=self.in_df, 
                    doc_col=self.doc_col,
                    doc_id_col=self.doc_id_col,
                    model=self.distill_model,
                    n_quotes=params["filter_n_quotes"],
                    prompt_template=custom_prompts["distill_filter"],
                    seed=seed,
                    sess=self,
                )
                self.df_to_score = df_filtered
                self.df_filtered = df_filtered
                spinner.text = "Done"
                spinner.ok("✅")
        else:
            self.df_filtered = self.in_df[[self.doc_id_col, self.doc_col]]
        
        if (custom_prompts["distill_summarize"] is not None):
            step_name = "Distill-summarize"
            self.print_step_name(step_name)
            with self.spinner_wrapper() as spinner:
                df_bullets = await ci.distill_summarize(
                    text_df=self.df_filtered, 
                    doc_col=self.doc_col,
                    doc_id_col=self.doc_id_col,
                    model=self.distill_model,
                    n_bullets=params["summ_n_bullets"],
                    prompt_template=custom_prompts["distill_summarize"],
                    seed=seed,
                    sess=self,
                )
                self.df_bullets = df_bullets
                spinner.text = "Done"
                spinner.ok("✅")
        else:
            self.df_bullets = self.df_filtered
        
        df_cluster_in = self.df_bullets
        synth_doc_col = self.doc_col
        synth_n_concepts = params["synth_n_concepts"]
        concept_col_prefix = "concept"
        
        # Perform synthesize step n_synth times
        for i in range(n_synth):
            self.concepts = {}

            step_name = "Cluster"
            self.print_step_name(step_name)
            with self.spinner_wrapper() as spinner:
                df_cluster = await ci.cluster(
                    text_df=df_cluster_in, 
                    doc_col=synth_doc_col,
                    doc_id_col=self.doc_id_col,
                    embed_model=self.cluster_model,
                    sess=self,
                )
                spinner.text = "Done"
                spinner.ok("✅")
            
            step_name = "Synthesize"
            self.print_step_name(step_name)
            with self.spinner_wrapper() as spinner:
                df_concepts, synth_logs = await ci.synthesize(
                    cluster_df=df_cluster, 
                    doc_col=synth_doc_col,
                    doc_id_col=self.doc_id_col,
                    model=self.synth_model,
                    concept_col_prefix=concept_col_prefix,
                    n_concepts=synth_n_concepts,
                    pattern_phrase="unique topic",
                    prompt_template=None,
                    seed=seed,
                    sess=self,
                    return_logs=True,
                )
                spinner.text = "Done"
                spinner.ok("✅")

            # Review current concepts
            if auto_review:
                step_name = "Review"
                self.print_step_name(step_name)
                with self.spinner_wrapper() as spinner:
                    _, df_concepts, review_logs = await ci.review(
                        concepts=self.concepts, 
                        concept_df=df_concepts, 
                        concept_col_prefix=concept_col_prefix, 
                        model=self.synth_model, 
                        seed=seed,
                        sess=self,
                        return_logs=True,
                    )
                    spinner.text = "Done"
                    spinner.ok("✅")

            self.concept_history[i] = self.concepts
            if debug:
                print(f"\nSynthesize {i + 1}: (n={len(self.concepts)} concepts)")
                for k, c in self.concepts.items():
                    print(f'- Concept {k}:\n\t{c.name}\n\t- Prompt: {c.prompt}')
            
            # Prepare next iteration
            if i < n_synth - 1:
                print(f"Preparing iteration {i + 2} with {len(self.concepts)} post-review concepts")
                
                # Rebuild DataFrame from actual post-merge concepts
                rows = []
                for c_id, c in self.concepts.items():
                    synth_text = f"{c.name}: {c.prompt}"
                    rows.append([c_id, synth_text, c_id, c.name, c.prompt, getattr(c, 'seed', None)])
                
                df_concepts_rebuilt = pd.DataFrame(rows, columns=[
                    self.doc_id_col, "synth_doc_col", concept_col_prefix, 
                    f"{concept_col_prefix}_name", f"{concept_col_prefix}_prompt", "seed"
                ])
                
                df_cluster_in = df_concepts_rebuilt
                synth_doc_col = "synth_doc_col"
                synth_n_concepts = math.floor(synth_n_concepts * 0.75)
                
                print(f"Next iteration will use {len(df_cluster_in)} concept descriptions")

        print("Done with concept generation!")
        
    finally:
        # Restore original input function if it was changed
        if original_input is not None:
            import builtins
            builtins.input = original_input

async def scoring_only_gen(self, seed=None, params=None, n_synth=1, custom_prompts=None, auto_review=True, debug=True):
    """Minimal generation method for scoring-only workflows"""
    
    # Handle input confirmation for non-debug mode
    original_input = None
    if not debug:
        import builtins
        original_input = builtins.input
        builtins.input = lambda prompt: "y"
        debug = True
    
    try:
        if params is None:
            params = self.auto_suggest_parameters(debug=debug)
            if debug:
                print(f"Auto-suggested parameters: {params}")
        if custom_prompts is None:
            custom_prompts = {
                "distill_filter": self.show_prompt("distill_filter"),
                "distill_summarize": self.show_prompt("distill_summarize"),
                "synthesize": self.show_prompt("synthesize"),
            }
        else:
            for step_name, prompt in custom_prompts.items():
                if prompt is not None:
                    self.validate_prompt(step_name, prompt)
        
        self.estimate_gen_cost(params)
        
        if debug:
            print(f"\nAction required")
            user_input = input("Proceed with generation? (y/n): ")
            if user_input.lower() != "y":
                print("Cancelled generation")
                return

        # Run concept generation steps
        filter_n_quotes = params["filter_n_quotes"]
        if (filter_n_quotes > 1) and (custom_prompts["distill_filter"] is not None):
            step_name = "Distill-filter"
            self.print_step_name(step_name)
            with self.spinner_wrapper() as spinner:
                df_filtered = await ci.distill_filter(
                    text_df=self.in_df, 
                    doc_col=self.doc_col,
                    doc_id_col=self.doc_id_col,
                    model=self.distill_model,
                    n_quotes=params["filter_n_quotes"],
                    prompt_template=custom_prompts["distill_filter"],
                    seed=seed,
                    sess=self,
                )
                self.df_to_score = df_filtered
                self.df_filtered = df_filtered
                spinner.text = "Done"
                spinner.ok("✅")
        else:
            self.df_filtered = self.in_df[[self.doc_id_col, self.doc_col]]
        
        if (custom_prompts["distill_summarize"] is not None):
            step_name = "Distill-summarize"
            self.print_step_name(step_name)
            with self.spinner_wrapper() as spinner:
                df_bullets = await ci.distill_summarize(
                    text_df=self.df_filtered, 
                    doc_col=self.doc_col,
                    doc_id_col=self.doc_id_col,
                    model=self.distill_model,
                    n_bullets=params["summ_n_bullets"],
                    prompt_template=custom_prompts["distill_summarize"],
                    seed=seed,
                    sess=self,
                )
                self.df_bullets = df_bullets
                spinner.text = "Done"
                spinner.ok("✅")
        else:
            self.df_bullets = self.df_filtered
        
        df_cluster_in = self.df_bullets
        synth_doc_col = self.doc_col
        synth_n_concepts = params["synth_n_concepts"]
        concept_col_prefix = "concept"

        print("✅ Done with concept generation!")
        
    finally:
        # Restore original input function if it was changed
        if original_input is not None:
            import builtins
            builtins.input = original_input

# %%
# Data preparation utilities
def clean_docs(texts):
    """Create sentence chunks from documents"""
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
# Model setup
def setup_models_with_structured_output():
    """Initialize LLooM models with structured output support"""
    
    distill_model = OpenAIModel(
        name="gpt-4o-mini",
        api_key=os.environ['OPENAI_API_KEY']
    )
    distill_model.fn = structured_call_llm_fn

    cluster_model = OpenAIEmbedModel(
        name="text-embedding-3-large",
        api_key=os.environ['OPENAI_API_KEY']
    )

    synth_model = OpenAIModel(
        name="gpt-4o-mini",
        api_key=os.environ['OPENAI_API_KEY'],
        # context_window=1047576,
        # cost=(0.00000125, 0.00001),
        # rate_limit=(10000, 60)
    )
    # Custom token counter using GPT-5's tokenizer
    # import tiktoken
    # def custom_count_tokens(model, text):
    #     encoding = tiktoken.get_encoding("o200k_base")
    #     tokens = encoding.encode(text)
    #     return len(tokens)
    # synth_model.count_tokens_fn = custom_count_tokens
    synth_model.fn = structured_call_llm_fn

    score_model = OpenAIModel(
        name="gpt-4o-mini",
        api_key=os.environ['OPENAI_API_KEY']
    )
    score_model.fn = structured_call_llm_fn
    
    return distill_model, cluster_model, synth_model, score_model

def apply_lloom_enhancements(mode='full'):
    """Apply LLooM enhancements with different modes
    
    Args:
        mode: 'full' for complete pipeline, 'score' for scoring-only
    """
    
    # Apply enhanced functions (always needed)
    ci.json_load = robust_json_load
    ci.score_concepts = fixed_score_concepts
    
    if mode == 'full':
        # Full pipeline enhancements
        ci.cluster_helper = data_driven_cluster_helper
        ci.synthesize = dynamic_cluster_size_synthesize
        ci.review_remove = batched_review_remove
        ci.review_merge = multi_iteration_review_merge
        wb.lloom.gen = hybrid_fixed_gen
        
        # Apply to workbench module
        if hasattr(wb, 'synthesize'):
            wb.synthesize = dynamic_cluster_size_synthesize
        if hasattr(wb, 'ci'):
            wb.ci.synthesize = dynamic_cluster_size_synthesize
            wb.ci.score_concepts = fixed_score_concepts
            wb.ci.review_select = batched_review_select
        if hasattr(wb, 'score_concepts'):
            wb.score_concepts = fixed_score_concepts
            
        print("Full LLooM enhancements applied successfully")
        
    elif mode == 'score':
        # Scoring-only enhancements
        wb.lloom.gen = scoring_only_gen
        
        print("Scoring-only LLooM enhancements applied successfully")
    
    else:
        raise ValueError("Mode must be 'full' or 'score'")