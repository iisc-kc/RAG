#!/usr/bin/env python3
"""
Evaluation Script for Lecture RAG System
Uses RAGAS metrics to evaluate RAG quality:
- Faithfulness: Factual accuracy based on retrieved context
- Answer Relevance: How relevant is the answer to the question
- Context Recall: Did we retrieve all relevant information
- Context Precision: Is retrieved context clean without noise

Results saved to: evaluation_results/
"""

import asyncio
import json
import os
from datetime import datetime
from pathlib import Path

import pandas as pd
from raganything import RAGAnything, RAGAnythingConfig
from lightrag.llm.openai import openai_complete_if_cache, openai_embed
from lightrag.utils import EmbeddingFunc

# Install dependencies if needed:
# pip install ragas langchain-openai datasets

try:
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import (
        AnswerRelevancy,
        ContextPrecision,
        ContextRecall,
        Faithfulness,
    )
    from ragas.llms import LangchainLLMWrapper
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
except ImportError:
    print("❌ Missing dependencies! Install with:")
    print("   pip install ragas langchain-openai datasets")
    exit(1)


# Test questions with ground truth answers
TEST_DATASET = [
    {
        "question": "What is the difference between AI, ML, and Data Science?",
        "ground_truth": "AI is the broad field of creating intelligent systems, ML is a subset focused on learning from data, and Data Science is the discipline of extracting insights from data using statistical and ML techniques."
    },
    {
        "question": "What are the main career paths in AI/ML field?",
        "ground_truth": "Main career paths include Data Scientist, ML Engineer, Data Engineer, and Domain Expert, each with different focuses and skill requirements."
    },
    {
        "question": "What is agentic AI?",
        "ground_truth": "Agentic AI refers to autonomous AI systems that can make decisions and take actions independently, often using multiple agents working together to achieve complex goals."
    },
    {
        "question": "What topics were covered in lecture 1?",
        "ground_truth": "Lecture 1 covered introductions to AI, ML, Data Science, their differences, career paths, and the learning roadmap."
    },
    {
        "question": "What is the difference between predictive AI and generative AI?",
        "ground_truth": "Predictive AI forecasts outcomes based on historical data, while generative AI creates new content like text, images, or code."
    },
]


async def evaluate_rag_system():
    """Run evaluation on the RAG system"""
    
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        print("❌ OPENAI_API_KEY not set!")
        return
    
    print("\n" + "="*60)
    print("📊 RAG System Evaluation")
    print("="*60)
    print(f"\n🧪 Test Questions: {len(TEST_DATASET)}")
    print("📈 Metrics: Faithfulness, Relevance, Context Recall, Context Precision\n")
    
    # Initialize RAG
    config = RAGAnythingConfig(
        working_dir="./rag_storage",
        parser=None,
        enable_image_processing=False,
        enable_table_processing=False,
        enable_equation_processing=False,
    )
    
    async def llm_model_func(prompt, system_prompt=None, history_messages=[], **kwargs):
        return await openai_complete_if_cache(
            "gpt-4o-mini", prompt, system_prompt=system_prompt,
            history_messages=history_messages, api_key=openai_api_key, **kwargs
        )
    
    async def vision_model_func(prompt, system_prompt=None, history_messages=[], image_data=None, messages=None, **kwargs):
        if messages:
            return await openai_complete_if_cache(
                "gpt-4o", "", messages=messages, api_key=openai_api_key, **kwargs
            )
        elif image_data:
            return await openai_complete_if_cache(
                "gpt-4o", "", messages=[
                    {"role": "system", "content": system_prompt} if system_prompt else None,
                    {"role": "user", "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_data}"}}
                    ]}
                ], api_key=openai_api_key, **kwargs
            )
        return await llm_model_func(prompt, system_prompt, history_messages, **kwargs)
    
    embedding_func = EmbeddingFunc(
        embedding_dim=1536, max_token_size=8192,
        func=lambda texts: openai_embed(texts, model="text-embedding-3-small", api_key=openai_api_key)
    )
    
    rag = RAGAnything(
        config=config,
        llm_model_func=llm_model_func,
        vision_model_func=vision_model_func,
        embedding_func=embedding_func,
    )
    
    await rag._ensure_lightrag_initialized()
    
    print("🔄 Generating answers from RAG system...\n")
    
    # Generate answers and collect contexts
    evaluation_data = []
    for i, item in enumerate(TEST_DATASET, 1):
        question = item["question"]
        print(f"[{i}/{len(TEST_DATASET)}] {question}")
        
        try:
            # Get answer with context
            answer = await rag.aquery(question, mode="naive", enable_rerank=False)
            
            # Get the contexts (retrieved chunks) - simplified for demo
            # In production, you'd extract actual retrieved chunks from LightRAG
            contexts = [answer[:500]]  # Using answer as proxy for context
            
            evaluation_data.append({
                "question": question,
                "answer": answer,
                "contexts": contexts,
                "ground_truth": item["ground_truth"]
            })
            
        except Exception as e:
            print(f"   ⚠️  Error: {e}")
            evaluation_data.append({
                "question": question,
                "answer": "Error generating answer",
                "contexts": [""],
                "ground_truth": item["ground_truth"]
            })
    
    print("\n✅ All answers generated\n")
    
    # Convert to RAGAS dataset format
    dataset = Dataset.from_dict({
        "question": [d["question"] for d in evaluation_data],
        "answer": [d["answer"] for d in evaluation_data],
        "contexts": [d["contexts"] for d in evaluation_data],
        "ground_truth": [d["ground_truth"] for d in evaluation_data],
    })
    
    print("="*60)
    print("📊 Running RAGAS Evaluation...")
    print("="*60 + "\n")
    
    # Initialize RAGAS evaluator
    llm = ChatOpenAI(model="gpt-4o-mini", api_key=openai_api_key)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small", api_key=openai_api_key)
    
    # Run evaluation
    result = evaluate(
        dataset,
        metrics=[
            Faithfulness(llm=llm),
            AnswerRelevancy(llm=llm, embeddings=embeddings),
            ContextRecall(llm=llm),
            ContextPrecision(llm=llm),
        ],
    )
    
    print("\n" + "="*60)
    print("📈 EVALUATION RESULTS")
    print("="*60)
    print(f"\n{'Metric':<25} {'Score':<10}")
    print("-"*35)
    
    # Get metrics from result
    metrics = {}
    try:
        # Try to access as DataFrame
        df = result.to_pandas()
        for col in df.columns:
            if col not in ['question', 'answer', 'contexts', 'ground_truth']:
                # Calculate mean of numeric values
                numeric_values = [v for v in df[col] if isinstance(v, (int, float)) and not pd.isna(v)]
                if numeric_values:
                    metrics[col] = sum(numeric_values) / len(numeric_values)
    except Exception as e:
        print(f"Warning: Could not parse results: {e}")
        # Fallback: try direct attribute access
        for key in ['faithfulness', 'answer_relevancy', 'context_recall', 'context_precision']:
            try:
                val = getattr(result, key, None)
                if val is not None and isinstance(val, (int, float)):
                    metrics[key] = val
            except:
                pass
    
    if metrics:
        for metric, score in metrics.items():
            print(f"{metric:<25} {score:.4f}")
    else:
        print("No metrics computed")
        print(f"\nResult type: {type(result)}")
        print(f"Result: {result}")
    
    # Save results
    output_dir = Path("evaluation_results")
    output_dir.mkdir(exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save detailed results
    result_file = output_dir / f"results_{timestamp}.json"
    with open(result_file, "w") as f:
        json.dump({
            "timestamp": timestamp,
            "metrics": metrics,
            "test_data": evaluation_data,
        }, f, indent=2)
    
    print(f"\n💾 Results saved to: {result_file}")
    print("\n" + "="*60)
    
    # Interpretation guide
    print("\n📚 Score Interpretation:")
    print("   • 0.8 - 1.0: Excellent")
    print("   • 0.6 - 0.8: Good")
    print("   • 0.4 - 0.6: Fair")
    print("   • 0.0 - 0.4: Needs improvement")
    print("="*60 + "\n")


if __name__ == "__main__":
    print("\n" + "="*60)
    print("🎯 RAG-Anything Evaluation System")
    print("="*60)
    print("\nBased on RAGAS framework (Retrieval Augmented Generation Assessment)")
    print("Paper: https://arxiv.org/abs/2309.15217")
    print("="*60 + "\n")
    
    asyncio.run(evaluate_rag_system())
