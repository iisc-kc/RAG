#!/usr/bin/env python3
"""
Simple example: Process PDF slides + Transcripts without video processing
This is the recommended approach for most use cases.

Supports BOTH:
- OpenAI API (gpt-4o-mini, gpt-4o)
- Open-Source Models (Ollama: Llama 3.2 Vision, Llama 3.1, etc.)
"""

import asyncio
import os
from pathlib import Path
from raganything import RAGAnything, RAGAnythingConfig
from lightrag.utils import EmbeddingFunc


# =============================================================================
# CONFIGURATION: Choose your model provider
# =============================================================================
# Options: "openai", "groq", "ollama"
MODEL_PROVIDER = os.getenv("MODEL_PROVIDER", "openai").lower()

if MODEL_PROVIDER == "groq":
    print("🚀 Using Groq (Hosted Open-Source Models)")
    from lightrag.llm.openai import openai_complete_if_cache, openai_embed
elif MODEL_PROVIDER == "ollama":
    print("🆓 Using Ollama (Local Open-Source Models)")
    from lightrag.llm.ollama import ollama_model_complete, ollama_embedding
else:
    print("🔑 Using OpenAI API")
    from lightrag.llm.openai import openai_complete_if_cache, openai_embed


async def simple_lecture_processor():
    """
    Process lectures using only PDF slides and transcripts
    No video processing needed!
    Supports both OpenAI and Open-Source models
    """
    
    # Initialize RAG
    config = RAGAnythingConfig(
        working_dir="./rag_storage",
        parser="pymupdf",  # Lightweight parser, no local models needed
        parse_method="auto",
        enable_image_processing=True,  # Groq will handle image analysis
        enable_table_processing=True,
        enable_equation_processing=True,
    )
    
    if MODEL_PROVIDER == "groq":
        # =================================================================
        # GROQ - HOSTED OPEN-SOURCE MODELS (Fast & Free!)
        # =================================================================
        print("🚀 Using Groq hosted open-source models")
        print("   Text: llama-3.3-70b-versatile")
        print("   Vision: llama-3.2-90b-vision-preview")
        print("   Embeddings: text-embedding-3-small (OpenAI)")
        
        groq_api_key = os.getenv("GROQ_API_KEY", "your-groq-api-key")
        openai_api_key = os.getenv("OPENAI_API_KEY", "your-openai-key")  # For embeddings only
        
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
        
        async def vision_model_func(prompt, system_prompt=None, history_messages=[], image_data=None, messages=None, **kwargs):
            if messages:
                return await openai_complete_if_cache(
                    "llama-3.2-90b-vision-preview", "", system_prompt=None, history_messages=[],
                    messages=messages, 
                    api_key=groq_api_key, 
                    base_url="https://api.groq.com/openai/v1",
                    **kwargs,
                )
            elif image_data:
                return await openai_complete_if_cache(
                    "llama-3.2-90b-vision-preview", "", system_prompt=None, history_messages=[],
                    messages=[
                        {"role": "system", "content": system_prompt} if system_prompt else None,
                        {"role": "user", "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_data}"}}
                        ]} if image_data else {"role": "user", "content": prompt},
                    ],
                    api_key=groq_api_key,
                    base_url="https://api.groq.com/openai/v1",
                    **kwargs,
                )
            else:
                return await llm_model_func(prompt, system_prompt, history_messages, **kwargs)
        
        # Groq doesn't have embeddings, use OpenAI's small model (very cheap)
        embedding_func = EmbeddingFunc(
            embedding_dim=1536,
            max_token_size=8192,
            func=lambda texts: openai_embed(
                texts, model="text-embedding-3-small",
                api_key=openai_api_key, base_url=None,
            ),
        )
        
    elif MODEL_PROVIDER == "ollama":
        # =================================================================
        # OLLAMA - LOCAL OPEN-SOURCE MODELS (Requires local resources)
        # =================================================================
        print("📦 Using Ollama local open-source models")
        print("   Text: llama3.1:8b")
        print("   Vision: llama3.2-vision:11b")
        print("   Embeddings: nomic-embed-text")
        
        OLLAMA_HOST = "http://localhost:11434"
        
        async def llm_model_func(prompt, system_prompt=None, history_messages=[], **kwargs):
            return await ollama_model_complete(
                prompt=prompt,
                system_prompt=system_prompt,
                history_messages=history_messages,
                model="llama3.1:8b",
                host=OLLAMA_HOST,
                options={"temperature": 0.7, "num_ctx": 8192},
                **kwargs
            )
        
        async def vision_model_func(prompt, system_prompt=None, history_messages=[], image_data=None, messages=None, **kwargs):
            if messages:
                return await ollama_model_complete(
                    prompt="",
                    model="llama3.2-vision:11b",
                    host=OLLAMA_HOST,
                    messages=messages,
                    options={"temperature": 0.3, "num_ctx": 4096},
                    **kwargs
                )
            elif image_data:
                vision_messages = []
                if system_prompt:
                    vision_messages.append({"role": "system", "content": system_prompt})
                vision_messages.append({
                    "role": "user",
                    "content": prompt,
                    "images": [image_data]
                })
                return await ollama_model_complete(
                    prompt="",
                    model="llama3.2-vision:11b",
                    host=OLLAMA_HOST,
                    messages=vision_messages,
                    options={"temperature": 0.3, "num_ctx": 4096},
                    **kwargs
                )
            else:
                return await llm_model_func(prompt, system_prompt, history_messages, **kwargs)
        
        embedding_func = EmbeddingFunc(
            embedding_dim=768,
            max_token_size=8192,
            func=lambda texts: ollama_embedding(
                texts=texts,
                model="nomic-embed-text",
                host=OLLAMA_HOST
            ),
        )
        
    else:
        # =================================================================
        # OPENAI API MODELS
        # =================================================================
        api_key = os.getenv("OPENAI_API_KEY", "your-api-key")
        base_url = os.getenv("OPENAI_BASE_URL")
        
        print("🔑 Using OpenAI API")
        print("   Text: gpt-4o-mini")
        print("   Vision: gpt-4o")
        print("   Embeddings: text-embedding-3-large")
        
        def llm_model_func(prompt, system_prompt=None, history_messages=[], **kwargs):
            return openai_complete_if_cache(
                "gpt-4o-mini",
                prompt,
                system_prompt=system_prompt,
                history_messages=history_messages,
                api_key=api_key,
                base_url=base_url,
                **kwargs,
            )
        
        def vision_model_func(prompt, system_prompt=None, history_messages=[], image_data=None, messages=None, **kwargs):
            if messages:
                return openai_complete_if_cache(
                    "gpt-4o", "", system_prompt=None, history_messages=[],
                    messages=messages, api_key=api_key, base_url=base_url, **kwargs,
                )
            elif image_data:
                return openai_complete_if_cache(
                    "gpt-4o", "", system_prompt=None, history_messages=[],
                    messages=[
                        {"role": "system", "content": system_prompt} if system_prompt else None,
                        {"role": "user", "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_data}"}}
                        ]} if image_data else {"role": "user", "content": prompt},
                    ],
                    api_key=api_key, base_url=base_url, **kwargs,
                )
            else:
                return llm_model_func(prompt, system_prompt, history_messages, **kwargs)
        
        embedding_func = EmbeddingFunc(
            embedding_dim=3072,
            max_token_size=8192,
            func=lambda texts: openai_embed(
                texts, model="text-embedding-3-large",
                api_key=api_key, base_url=base_url,
            ),
        )
    
    rag = RAGAnything(
        config=config,
        llm_model_func=llm_model_func,
        vision_model_func=vision_model_func,
        embedding_func=embedding_func,
    )
    
    print("=" * 60)
    print("📚 Processing Lecture Materials (Slides + Transcripts)")
    print("=" * 60)
    
    # Define your lecture data
    lectures = [
        {"id": "lecture_01", "slides": "./lectures/lecture_01/slides.pdf", "transcript": "./lectures/lecture_01/transcript.txt"},
        {"id": "lecture_02", "slides": "./lectures/lecture_02/slides.pdf", "transcript": "./lectures/lecture_02/transcript.txt"},
        {"id": "lecture_03", "slides": "./lectures/lecture_03/slides.pdf", "transcript": "./lectures/lecture_03/transcript.txt"},
        {"id": "lecture_04", "slides": "./lectures/lecture_04/slides.pdf", "transcript": "./lectures/lecture_04/transcript.txt"},
        {"id": "lecture_06", "slides": "./lectures/lecture_06/slides.pdf", "transcript": "./lectures/lecture_06/transcript.txt"},
        {"id": "lecture_07", "slides": "./lectures/lecture_07/slides.pdf", "transcript": "./lectures/lecture_07/transcript.txt"},
        {"id": "lecture_08", "slides": "./lectures/lecture_08/slides.pdf", "transcript": "./lectures/lecture_08/transcript.txt"},
        {"id": "lecture_09", "slides": "./lectures/lecture_09/slides.pdf", "transcript": "./lectures/lecture_09/transcript.txt"},
        {"id": "lecture_10", "slides": "./lectures/lecture_10/slides.pdf", "transcript": "./lectures/lecture_10/transcript.txt"},
        {"id": "lecture_11", "slides": "./lectures/lecture_11/slides.pdf", "transcript": "./lectures/lecture_11/transcript.txt"},
    ]
    
    # Process each lecture
    for lecture in lectures:
        lecture_id = lecture["id"]
        print(f"\n{'='*60}")
        print(f"Processing: {lecture_id}")
        print(f"{'='*60}")
        
        # 1. Process PDF slides
        if Path(lecture["slides"]).exists():
            print(f"\n📄 Processing slides...")
            await rag.process_document_complete(
                file_path=lecture["slides"],
                output_dir=f"./output/{lecture_id}",
                parse_method="ocr"  # CPU-only mode, Groq handles all vision
            )
            print(f"✅ Slides processed")
        else:
            print(f"⚠️  Slides not found: {lecture['slides']}")
        
        # 2. Process transcript
        if Path(lecture["transcript"]).exists():
            print(f"\n📝 Processing transcript...")
            with open(lecture["transcript"], 'r', encoding='utf-8') as f:
                transcript_text = f.read()
            
            content_list = [{
                "type": "text",
                "text": f"# {lecture_id.replace('_', ' ').title()} - Transcript\n\n{transcript_text}",
                "page_idx": 0
            }]
            
            await rag.insert_content_list(
                content_list=content_list,
                file_path=f"{lecture_id}_transcript.txt",
                display_stats=True
            )
            print(f"✅ Transcript processed")
        else:
            print(f"⚠️  Transcript not found: {lecture['transcript']}")
    
    print(f"\n{'='*60}")
    print("✅ All lectures processed successfully!")
    print(f"{'='*60}")
    
    # Example queries
    print("\n💬 Example queries:\n")
    
    queries = [
        "What are the main topics covered in lecture 1?",
        "Explain the concepts discussed across all lectures",
        "What diagrams or visual aids are present in the slides?",
    ]
    
    for query in queries:
        print(f"Q: {query}")
        result = await rag.aquery(query, mode="hybrid")
        print(f"A: {result}\n")


if __name__ == "__main__":
    print("\n" + "="*60)
    print("📖 Simple Lecture Processor")
    print("="*60)
    print("\n✅ Processes:")
    print("   • PDF slides (with images, tables, equations)")
    print("   • Text transcripts")
    print("\n❌ No need to process:")
    print("   • Video files (slides have the visuals)")
    print("   • Audio files (transcripts have the content)")
    print("\n📁 Expected structure:")
    print("   lectures/")
    print("   └── lecture_01/")
    print("       ├── slides.pdf")
    print("       └── transcript.txt")
    print("\n" + "="*60)
    print("🔧 Model Configuration")
    print("="*60)
    print("\n🚀 To use GROQ (RECOMMENDED - Fast, free hosted models):")
    print("   1. Get free API key from: https://console.groq.com")
    print("   2. Add to .env file: GROQ_API_KEY=your-key")
    print("   3. Add OPENAI_API_KEY for embeddings (very cheap)")
    print("   4. Set: export MODEL_PROVIDER=groq")
    print("   5. Run this script")
    print("\n🆓 To use OLLAMA (Local, no API needed):")
    print("   1. Install: curl -fsSL https://ollama.com/install.sh | sh")
    print("   2. Pull: ollama pull llama3.1:8b llama3.2-vision:11b nomic-embed-text")
    print("   3. Set: export MODEL_PROVIDER=ollama")
    print("   4. Run this script")
    print("\n🔑 To use OPENAI API:")
    print("   1. Set OPENAI_API_KEY in .env file")
    print("   2. Set: export MODEL_PROVIDER=openai (or leave default)")
    print("   3. Run this script")
    print("\n" + "="*60 + "\n")
    
    # Run the processor
    asyncio.run(simple_lecture_processor())
    
    print("\n💰 Cost comparison:")
    print("   • Groq (Hosted): ~FREE (generous free tier, very fast!)")
    print("   • Ollama (Local): $0 but needs 16GB+ RAM")
    print("   • OpenAI API: ~$1-5 for 10 lectures")
