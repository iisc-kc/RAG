#!/usr/bin/env python3
"""
Transcript-Only Processor - For Resource-Constrained Laptops
Process only transcripts (skip PDF parsing to avoid GPU memory issues)
Uses Groq for all LLM/embedding needs
"""

import asyncio
import os
from pathlib import Path
from raganything import RAGAnything, RAGAnythingConfig
from lightrag.llm.openai import openai_complete_if_cache, openai_embed
from lightrag.utils import EmbeddingFunc


async def transcript_only_processor():
    """
    Process ONLY transcripts (no PDF parsing, no local models needed)
    Perfect for low-resource laptops!
    """
    
    # API Keys
    groq_api_key = os.getenv("GROQ_API_KEY", "your-groq-api-key")
    openai_api_key = os.getenv("OPENAI_API_KEY", "your-openai-key")
    
    print("🚀 Using Groq hosted open-source models")
    print("   Text: llama-3.3-70b-versatile")
    print("   Embeddings: text-embedding-3-small (OpenAI)")
    print("   NO PDF PARSING (skipping slides to save GPU memory)")
    
    # Initialize RAG (no parser needed!)
    config = RAGAnythingConfig(
        working_dir="./rag_storage",
        parser=None,  # No parser = no local models!
        enable_image_processing=False,
        enable_table_processing=False,
        enable_equation_processing=False,
    )
    
    async def llm_model_func(prompt, system_prompt=None, history_messages=[], **kwargs):
        return await openai_complete_if_cache(
            "llama-3.3-70b-versatile",
            prompt,
            system_prompt=system_prompt,
            history_messages=history_messages,
            api_key=groq_api_key,
            base_url="https://api.groq.com/openai/v1",
            **kwargs,
        )
    
    # Vision function (needed for RAG system even if not parsing PDFs)
    async def vision_model_func(prompt, system_prompt=None, history_messages=[], image_data=None, messages=None, **kwargs):
        # Just use text model since we're not processing images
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
        vision_model_func=vision_model_func,  # Add this!
        embedding_func=embedding_func,
    )
    
    print("\n" + "="*60)
    print("📚 Processing Transcripts Only")
    print("="*60)
    
    # List all lecture folders
    lectures_dir = Path("./lectures")
    lecture_folders = sorted([d for d in lectures_dir.iterdir() if d.is_dir()])
    
    print(f"\nFound {len(lecture_folders)} lecture folders")
    
    # Process each lecture
    for lecture_folder in lecture_folders:
        lecture_id = lecture_folder.name
        transcript_path = lecture_folder / "transcript.txt"
        
        print(f"\n{'='*60}")
        print(f"Processing: {lecture_id}")
        print(f"{'='*60}")
        
        if not transcript_path.exists():
            print(f"⚠️  Transcript not found: {transcript_path}")
            continue
        
        # Read transcript
        print(f"📝 Reading transcript...")
        with open(transcript_path, 'r', encoding='utf-8') as f:
            transcript_text = f.read()
        
        if not transcript_text.strip():
            print(f"⚠️  Empty transcript, skipping")
            continue
        
        # Insert transcript into knowledge graph
        content_list = [{
            "type": "text",
            "text": f"# {lecture_id.replace('_', ' ').title()} - Lecture Transcript\n\n{transcript_text}",
            "page_idx": 0
        }]
        
        print(f"🔄 Building knowledge graph (this may take 1-2 min per lecture)...")
        await rag.insert_content_list(
            content_list=content_list,
            file_path=f"{lecture_id}_transcript.txt",
            display_stats=False  # Reduce clutter
        )
        print(f"✅ {lecture_id} transcript processed and indexed")
    
    print(f"\n{'='*60}")
    print("✅ All transcripts processed successfully!")
    print(f"{'='*60}")
    
    # Wait for knowledge graph to fully construct
    print("\n⏳ Building knowledge graph (this may take 1-2 minutes)...")
    await asyncio.sleep(5)  # Give system time to finalize
    
    # Example queries
    print("\n💬 Testing knowledge base with example queries:\n")
    
    queries = [
        "What are the main topics covered across all lectures?",
        "Explain the key concepts from lecture 1",
        "Summarize what was discussed in the lectures",
    ]
    
    for query in queries:
        print(f"Q: {query}")
        try:
            # Try different modes: naive, local, global, hybrid
            result = await rag.aquery(query, mode="naive")
            print(f"A: {result}\n")
        except Exception as e:
            print(f"Error: {e}\n")
        print("-" * 60 + "\n")


if __name__ == "__main__":
    print("\n" + "="*60)
    print("📖 Transcript-Only Processor (Low Resource Mode)")
    print("="*60)
    print("\n✅ Processes:")
    print("   • Text transcripts ONLY")
    print("\n⚠️  Skips:")
    print("   • PDF slides (requires 4GB+ GPU)")
    print("   • Video/Audio files")
    print("\n💡 Advantage:")
    print("   • Zero GPU memory needed")
    print("   • Fast processing")
    print("   • All inference runs on Groq cloud")
    print("\n📁 Expected structure:")
    print("   lectures/")
    print("   ├── lecture_01/transcript.txt")
    print("   ├── lecture_02/transcript.txt")
    print("   └── ... (lecture_03 to lecture_10)")
    print("\n" + "="*60 + "\n")
    
    # Run
    asyncio.run(transcript_only_processor())
