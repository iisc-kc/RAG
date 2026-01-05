#!/usr/bin/env python3
"""
CPU-Only PDF + Transcript Processor
Uses PyMuPDF (CPU) to extract PDFs + OpenAI for analysis
ZERO GPU MEMORY NEEDED!
"""

import asyncio
import os
import base64
import tempfile
from pathlib import Path
import fitz  # PyMuPDF

from raganything import RAGAnything, RAGAnythingConfig
from lightrag.llm.openai import openai_complete_if_cache, openai_embed
from lightrag.utils import EmbeddingFunc


def extract_pdf_with_pymupdf(pdf_path, temp_dir):
    """Extract text and images from PDF using PyMuPDF (CPU-only)"""
    doc = fitz.open(pdf_path)
    content_list = []
    
    print(f"   Extracting {len(doc)} pages...")
    
    for page_num in range(len(doc)):
        page = doc[page_num]
        
        # Extract text
        text = page.get_text()
        if text.strip():
            content_list.append({
                "type": "text",
                "text": f"## Page {page_num + 1}\n\n{text}",
                "page_idx": page_num
            })
        
        # Extract images and save as temp files
        image_list = page.get_images()
        for img_idx, img in enumerate(image_list):
            xref = img[0]
            try:
                base_image = doc.extract_image(xref)
                image_bytes = base_image["image"]
                image_ext = base_image["ext"]
                
                # Save to temp file
                temp_img_path = os.path.join(temp_dir, f"page{page_num + 1}_img{img_idx + 1}.{image_ext}")
                with open(temp_img_path, "wb") as f:
                    f.write(image_bytes)
                
                content_list.append({
                    "type": "image",
                    "image_path": temp_img_path,
                    "page_idx": page_num,
                    "caption": f"Image from page {page_num + 1}"
                })
            except:
                pass
    
    doc.close()
    return content_list


async def main():
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        print("❌ OPENAI_API_KEY not set!")
        return
    
    print("🔑 Using OpenAI API + PyMuPDF (CPU-only)")
    print("   PDF: PyMuPDF (no GPU)")
    print("   Text: gpt-4o-mini")
    print("   Vision: gpt-4o")
    print("   Embeddings: text-embedding-3-small\n")
    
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
    
    config = RAGAnythingConfig(
        working_dir="./rag_storage",
        parser=None,
        enable_image_processing=True,
        enable_table_processing=True,
        enable_equation_processing=True,
    )
    
    rag = RAGAnything(
        config=config,
        llm_model_func=llm_model_func,
        vision_model_func=vision_model_func,
        embedding_func=embedding_func,
    )
    
    print("="*60)
    print("📚 Processing Slides + Transcripts")
    print("="*60 + "\n")
    
    lectures_dir = Path("./lectures")
    folders = sorted([d for d in lectures_dir.iterdir() if d.is_dir()])
    
    # Create temp directory for extracted images
    temp_dir = tempfile.mkdtemp(prefix="rag_images_")
    print(f"💾 Temp images: {temp_dir}\n")
    
    try:
        for folder in folders:
            lecture_id = folder.name
            slides_path = folder / "slides.pdf"
            transcript_path = folder / "transcript.txt"
            
            print(f"{'='*60}")
            print(f"{lecture_id}")
            print(f"{'='*60}")
            
            # Process PDF with PyMuPDF
            if slides_path.exists():
                print("📄 Extracting PDF (CPU)...")
                try:
                    pdf_content = extract_pdf_with_pymupdf(str(slides_path), temp_dir)
                    print(f"   Found {len(pdf_content)} items")
                    print("🔄 Building knowledge graph...")
                    await rag.insert_content_list(pdf_content, f"{lecture_id}_slides", False)
                    print("✅ Slides processed")
                except Exception as e:
                    print(f"⚠️  Error: {e}")
            
            # Process transcript
            if transcript_path.exists():
                print("📝 Processing transcript...")
                with open(transcript_path) as f:
                    text = f.read().strip()
                if text:
                    await rag.insert_content_list([{
                        "type": "text",
                        "text": f"# {lecture_id.title()} Transcript\n\n{text}",
                        "page_idx": 0
                    }], f"{lecture_id}_transcript", False)
                    print("✅ Transcript processed")
            print()
    finally:
        # Cleanup temp directory
        import shutil
        shutil.rmtree(temp_dir, ignore_errors=True)
    
    print(f"{'='*60}")
    print("✅ All done!")
    print(f"{'='*60}\n")
    
    # Test queries
    print("💬 Testing queries:\n")
    queries = [
        "What topics were covered in lecture 1?",
        "Explain AI vs ML vs Data Science",
    ]
    
    for q in queries:
        print(f"Q: {q}")
        try:
            result = await rag.aquery(q, mode="naive", enable_rerank=False)
            print(f"A: {result}\n")
        except Exception as e:
            print(f"Error: {e}\n")


if __name__ == "__main__":
    print("\n" + "="*60)
    print("📖 CPU-Only Processor (PyMuPDF + OpenAI)")
    print("="*60)
    print("\n✅ NO GPU NEEDED")
    print("✅ Processes: PDF Slides + Transcripts")
    print("\n" + "="*60 + "\n")
    
    asyncio.run(main())
