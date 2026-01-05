#!/usr/bin/env python3
"""
Open-Source Multimodal Models for Video Lectures with RAG-Anything

This script shows how to use FREE open-source models instead of OpenAI:
- Llama 3.2 Vision (11B) - Multimodal understanding
- Qwen2-VL (7B) - Vision-language model
- Llama 3.1 (8B) - Text generation
- nomic-embed-text (v1.5) - Embeddings

All running locally via Ollama - NO API COSTS!
"""

import asyncio
import os
from pathlib import Path
from typing import List, Dict, Optional

from raganything import RAGAnything, RAGAnythingConfig
from lightrag.llm.ollama import ollama_model_complete, ollama_embedding
from lightrag.utils import EmbeddingFunc


async def process_lectures_with_opensource_models():
    """
    Process video lectures using completely FREE open-source models
    """
    
    print("=" * 70)
    print("🆓 Processing Video Lectures with Open-Source Models")
    print("=" * 70)
    print("\n✅ Using:")
    print("  • Llama 3.2 Vision (11B) - For image/diagram analysis")
    print("  • Llama 3.1 (8B) - For text processing")
    print("  • nomic-embed-text - For embeddings")
    print("  • All running locally via Ollama - NO API costs!")
    print()
    
    # Configuration for open-source models
    OLLAMA_HOST = "http://localhost:11434"  # Default Ollama host
    
    # Model selection
    TEXT_MODEL = "llama3.1:8b"           # For text processing
    VISION_MODEL = "llama3.2-vision:11b" # For image analysis
    EMBEDDING_MODEL = "nomic-embed-text" # For embeddings
    
    # Alternative models you can try:
    # TEXT_MODEL = "qwen2.5:7b"
    # VISION_MODEL = "qwen2-vl:7b"
    # VISION_MODEL = "llava:13b"
    # TEXT_MODEL = "mistral:7b"
    
    print(f"📦 Models configured:")
    print(f"   Text: {TEXT_MODEL}")
    print(f"   Vision: {VISION_MODEL}")
    print(f"   Embeddings: {EMBEDDING_MODEL}")
    print()
    
    # Initialize RAGAnything config
    config = RAGAnythingConfig(
        working_dir="./rag_storage_opensource",
        parser="mineru",
        parse_method="auto",
        enable_image_processing=True,
        enable_table_processing=True,
        enable_equation_processing=True,
    )
    
    # Define LLM function using Ollama
    async def llm_model_func(prompt, system_prompt=None, history_messages=[], **kwargs):
        """Text generation using local Llama model"""
        return await ollama_model_complete(
            prompt=prompt,
            system_prompt=system_prompt,
            history_messages=history_messages,
            model=TEXT_MODEL,
            host=OLLAMA_HOST,
            options={"temperature": 0.7, "num_ctx": 8192},
            **kwargs
        )
    
    # Define Vision model function using Ollama
    async def vision_model_func(
        prompt, 
        system_prompt=None, 
        history_messages=[], 
        image_data=None, 
        messages=None, 
        **kwargs
    ):
        """Vision-language model for image analysis"""
        if messages:
            # Handle multimodal messages format
            return await ollama_model_complete(
                prompt="",
                model=VISION_MODEL,
                host=OLLAMA_HOST,
                messages=messages,
                options={"temperature": 0.3, "num_ctx": 4096},
                **kwargs
            )
        elif image_data:
            # Handle single image with base64 data
            # Ollama expects images in messages format
            vision_messages = []
            if system_prompt:
                vision_messages.append({"role": "system", "content": system_prompt})
            
            vision_messages.append({
                "role": "user",
                "content": prompt,
                "images": [image_data]  # Ollama accepts base64 image data
            })
            
            return await ollama_model_complete(
                prompt="",
                model=VISION_MODEL,
                host=OLLAMA_HOST,
                messages=vision_messages,
                options={"temperature": 0.3, "num_ctx": 4096},
                **kwargs
            )
        else:
            # Pure text - use standard text model
            return await llm_model_func(prompt, system_prompt, history_messages, **kwargs)
    
    # Define embedding function using Ollama
    embedding_func = EmbeddingFunc(
        embedding_dim=768,  # nomic-embed-text dimension
        max_token_size=8192,
        func=lambda texts: ollama_embedding(
            texts=texts,
            model=EMBEDDING_MODEL,
            host=OLLAMA_HOST
        ),
    )
    
    # Initialize RAGAnything with open-source models
    rag = RAGAnything(
        config=config,
        llm_model_func=llm_model_func,
        vision_model_func=vision_model_func,
        embedding_func=embedding_func,
    )
    
    print("=" * 70)
    print("📚 Processing Lecture Materials")
    print("=" * 70)
    
    # Example lecture data structure
    lectures = [
        {
            "id": "lecture_01",
            "slides": "./lectures/lecture_01/slides.pdf",
            "transcript": "./lectures/lecture_01/transcript.txt"
        },
        # Add your remaining lectures...
    ]
    
    # Process each lecture
    for lecture in lectures:
        lecture_id = lecture["id"]
        
        # Check if files exist
        slides_path = Path(lecture["slides"])
        transcript_path = Path(lecture["transcript"])
        
        if not slides_path.exists():
            print(f"⚠️  Slides not found: {slides_path}")
            continue
        
        if not transcript_path.exists():
            print(f"⚠️  Transcript not found: {transcript_path}")
            continue
        
        print(f"\n{'='*70}")
        print(f"Processing: {lecture_id}")
        print(f"{'='*70}")
        
        # 1. Process PDF slides with vision model
        print(f"\n📄 Processing slides with local models...")
        try:
            await rag.process_document_complete(
                file_path=str(slides_path),
                output_dir=f"./output_opensource/{lecture_id}",
                parse_method="auto"
            )
            print(f"✅ Slides processed successfully")
        except Exception as e:
            print(f"❌ Error processing slides: {e}")
            continue
        
        # 2. Process transcript
        print(f"\n📝 Processing transcript...")
        try:
            with open(transcript_path, 'r', encoding='utf-8') as f:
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
            print(f"✅ Transcript processed successfully")
        except Exception as e:
            print(f"❌ Error processing transcript: {e}")
    
    print(f"\n{'='*70}")
    print("✅ All lectures processed with open-source models!")
    print(f"{'='*70}")
    
    # Example queries
    print("\n💬 Testing queries with open-source models:\n")
    
    queries = [
        "What are the main topics covered in the lectures?",
        "Explain any diagrams or visual concepts mentioned",
        "Summarize the key points from the transcripts",
    ]
    
    for query in queries:
        print(f"Q: {query}")
        try:
            result = await rag.aquery(query, mode="hybrid")
            print(f"A: {result}\n")
        except Exception as e:
            print(f"❌ Query error: {e}\n")


def print_setup_instructions():
    """Print setup instructions for Ollama and models"""
    print("\n" + "=" * 70)
    print("🔧 SETUP INSTRUCTIONS - First Time Setup")
    print("=" * 70)
    
    print("\n1️⃣  Install Ollama (if not already installed):")
    print("   Linux: curl -fsSL https://ollama.com/install.sh | sh")
    print("   macOS: brew install ollama")
    print("   Windows: Download from https://ollama.com/download")
    
    print("\n2️⃣  Pull required models (one-time download):")
    print("   ollama pull llama3.1:8b          # ~4.7GB - Text model")
    print("   ollama pull llama3.2-vision:11b  # ~7.9GB - Vision model")
    print("   ollama pull nomic-embed-text     # ~274MB - Embeddings")
    
    print("\n   💡 Alternative smaller models (if RAM limited):")
    print("   ollama pull llama3.2:3b          # ~2GB - Smaller text model")
    print("   ollama pull llama3.2-vision:7b   # ~4.9GB - Smaller vision model")
    
    print("\n3️⃣  Start Ollama server:")
    print("   ollama serve")
    print("   (Should start automatically on Linux/macOS)")
    
    print("\n4️⃣  Verify installation:")
    print("   ollama list                      # See installed models")
    print("   curl http://localhost:11434      # Test server")
    
    print("\n5️⃣  Run this script:")
    print("   python opensource_lecture_processor.py")
    
    print("\n" + "=" * 70)
    print("📊 Model Comparison")
    print("=" * 70)
    
    print("\n| Model | Size | RAM Needed | Speed | Quality |")
    print("|-------|------|------------|-------|---------|")
    print("| Llama 3.1 8B | 4.7GB | 8GB | Fast | Very Good |")
    print("| Llama 3.2 Vision 11B | 7.9GB | 12GB | Medium | Excellent |")
    print("| Qwen2.5 7B | 4.4GB | 8GB | Fast | Very Good |")
    print("| Mistral 7B | 4.1GB | 8GB | Very Fast | Good |")
    
    print("\n💰 Cost Comparison:")
    print("   Open-Source (Ollama): $0 (FREE!)")
    print("   OpenAI GPT-4o-mini: ~$1-5 for 10 lectures")
    print("   OpenAI GPT-4o: ~$10-20 for 10 lectures")
    
    print("\n⚡ Performance Notes:")
    print("   • First run downloads models (one-time)")
    print("   • Processing is slower than OpenAI API")
    print("   • But it's FREE and runs offline!")
    print("   • Good for privacy-sensitive data")
    print("   • Quality is comparable for most tasks")


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("🆓 Open-Source Multimodal RAG for Video Lectures")
    print("=" * 70)
    
    # Check if this is first run
    try:
        import ollama
        client = ollama.Client()
        models = client.list()
        
        if not models.get('models'):
            print("\n⚠️  No Ollama models found. Running setup instructions...")
            print_setup_instructions()
        else:
            print("\n✅ Ollama is installed and models are available!")
            print("\n📦 Installed models:")
            for model in models.get('models', []):
                print(f"   • {model.get('name', 'unknown')}")
            
            print("\n🚀 Ready to process lectures!")
            print("\n💡 Edit the 'lectures' list in the script to add your files")
            print("💡 Then uncomment asyncio.run() below to start processing")
            
            # Uncomment to run
            # asyncio.run(process_lectures_with_opensource_models())
            
    except Exception as e:
        print(f"\n⚠️  Ollama not found or not running: {e}")
        print_setup_instructions()
    
    print("\n" + "=" * 70)
