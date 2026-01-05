#!/usr/bin/env python3
"""
Query Script - Use OpenAI to query existing knowledge base
All transcripts are already stored, now we just query them!
"""

import asyncio
import os
from raganything import RAGAnything, RAGAnythingConfig
from lightrag.llm.openai import openai_complete_if_cache, openai_embed
from lightrag.utils import EmbeddingFunc


async def query_knowledge_base():
    """
    Query the already-built knowledge base using OpenAI
    """
    
    # API Key
    openai_api_key = os.getenv("OPENAI_API_KEY", "your-openai-key")
    
    print("🔑 Using OpenAI API for queries")
    print("   Text: gpt-4o-mini (fast & cheap)")
    print("   Vision: gpt-4o")
    print("   Embeddings: text-embedding-3-small")
    
    # Initialize RAG with existing storage
    config = RAGAnythingConfig(
        working_dir="./rag_storage",  # Use existing storage!
        parser=None,
        enable_image_processing=False,
        enable_table_processing=False,
        enable_equation_processing=False,
    )
    
    async def llm_model_func(prompt, system_prompt=None, history_messages=[], **kwargs):
        return await openai_complete_if_cache(
            "gpt-4o-mini",
            prompt,
            system_prompt=system_prompt,
            history_messages=history_messages,
            api_key=openai_api_key,
            base_url=None,
            **kwargs,
        )
    
    async def vision_model_func(prompt, system_prompt=None, history_messages=[], image_data=None, messages=None, **kwargs):
        if messages:
            return await openai_complete_if_cache(
                "gpt-4o", "", system_prompt=None, history_messages=[],
                messages=messages, api_key=openai_api_key, base_url=None, **kwargs,
            )
        elif image_data:
            return await openai_complete_if_cache(
                "gpt-4o", "", system_prompt=None, history_messages=[],
                messages=[
                    {"role": "system", "content": system_prompt} if system_prompt else None,
                    {"role": "user", "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_data}"}}
                    ]} if image_data else {"role": "user", "content": prompt},
                ],
                api_key=openai_api_key, base_url=None, **kwargs,
            )
        else:
            return await llm_model_func(prompt, system_prompt, history_messages, **kwargs)
    
    embedding_func = EmbeddingFunc(
        embedding_dim=1536,
        max_token_size=8192,
        func=lambda texts: openai_embed(
            texts, model="text-embedding-3-small",
            api_key=openai_api_key, base_url=None,
        ),
    )
    
    rag = RAGAnything(
        config=config,
        llm_model_func=llm_model_func,
        vision_model_func=vision_model_func,
        embedding_func=embedding_func,
    )
    
    # Initialize the LightRAG instance
    await rag._ensure_lightrag_initialized()
    
    print("\n" + "="*60)
    print("💬 Querying Knowledge Base")
    print("="*60)
    print("\n📚 Loaded knowledge base with 11 lectures")
    print("💡 Ask any question about your lectures!\n")
    
    # Example queries
    queries = [
        "What are the main topics covered in lecture 1?",
        "Explain the difference between AI, ML, and Data Science",
        "What career paths were discussed in the lectures?",
        "Summarize the key concepts about agentic AI",
        "What is RAG",
        "Difference between GRPO vs PPO"
    ]
    
    for query in queries:
        print(f"\n{'='*60}")
        print(f"Q: {query}")
        print("-"*60)
        try:
            result = await rag.aquery(query, mode="naive", enable_rerank=False)
            print(f"A: {result}")
        except Exception as e:
            print(f"Error: {e}")
    
    print(f"\n{'='*60}")
    print("✅ Done! You can now modify the queries list to ask your own questions")
    print("="*60)


if __name__ == "__main__":
    print("\n" + "="*60)
    print("🔍 Lecture Knowledge Base Query System")
    print("="*60)
    print("\n✅ Using existing stored data (504KB)")
    print("✅ No reprocessing needed")
    print("✅ OpenAI API for fast queries")
    print("\n" + "="*60 + "\n")
    
    asyncio.run(query_knowledge_base())
