#!/usr/bin/env python3
"""
Video + Audio + Slides Multimodal Processor for RAG-Anything

This script handles your specific dataset:
- Videos (.mp4, .avi, etc.)
- PDF Slides
- Audio files (.mp3, .wav, etc.)
- Transcripts (.txt, .json, etc.)

It extracts frames from videos, processes slides, and combines with transcripts
for comprehensive multimodal RAG indexing.
"""

import asyncio
import os
import sys
from pathlib import Path
from typing import List, Dict, Optional
import json

# Video processing imports (optional, install if needed)
try:
    import cv2
    VIDEO_SUPPORT = True
except ImportError:
    VIDEO_SUPPORT = False
    print("⚠️  Warning: opencv-python not installed. Video frame extraction will be limited.")
    print("   Install with: pip install opencv-python")

from raganything import RAGAnything, RAGAnythingConfig


class VideoLectureProcessor:
    """
    Processor for video lectures with corresponding slides, audio, and transcripts
    """
    
    def __init__(
        self,
        rag: RAGAnything,
        extract_frames: bool = True,
        frames_per_video: int = 10,
        frame_extraction_method: str = "uniform"  # uniform, keyframe, or interval
    ):
        """
        Initialize the video lecture processor
        
        Args:
            rag: RAGAnything instance
            extract_frames: Whether to extract frames from videos
            frames_per_video: Number of frames to extract per video
            frame_extraction_method: Method for frame extraction
        """
        self.rag = rag
        self.extract_frames = extract_frames
        self.frames_per_video = frames_per_video
        self.frame_extraction_method = frame_extraction_method
        
    def extract_video_frames(
        self, 
        video_path: Path, 
        output_dir: Path,
        num_frames: int = 10
    ) -> List[Path]:
        """
        Extract representative frames from a video
        
        Args:
            video_path: Path to video file
            output_dir: Directory to save extracted frames
            num_frames: Number of frames to extract
            
        Returns:
            List of paths to extracted frame images
        """
        if not VIDEO_SUPPORT:
            print(f"⚠️  Skipping frame extraction for {video_path.name} - opencv not available")
            return []
            
        try:
            cap = cv2.VideoCapture(str(video_path))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            if total_frames == 0:
                print(f"❌ Could not read video: {video_path.name}")
                return []
            
            # Calculate frame indices to extract
            if self.frame_extraction_method == "uniform":
                # Extract frames uniformly distributed across the video
                frame_indices = [int(i * total_frames / num_frames) for i in range(num_frames)]
            else:
                # Simple interval-based extraction
                interval = max(1, total_frames // num_frames)
                frame_indices = list(range(0, total_frames, interval))[:num_frames]
            
            extracted_frames = []
            output_dir.mkdir(parents=True, exist_ok=True)
            
            for idx, frame_idx in enumerate(frame_indices):
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                
                if ret:
                    frame_path = output_dir / f"frame_{idx:03d}.jpg"
                    cv2.imwrite(str(frame_path), frame)
                    extracted_frames.append(frame_path)
            
            cap.release()
            print(f"✓ Extracted {len(extracted_frames)} frames from {video_path.name}")
            return extracted_frames
            
        except Exception as e:
            print(f"❌ Error extracting frames from {video_path.name}: {e}")
            return []
    
    def load_transcript(self, transcript_path: Path) -> str:
        """
        Load transcript from file (supports .txt, .json, .srt, .vtt)
        
        Args:
            transcript_path: Path to transcript file
            
        Returns:
            Transcript text
        """
        try:
            with open(transcript_path, 'r', encoding='utf-8') as f:
                content = f.read()
                
            # Handle JSON format (e.g., from YouTube API)
            if transcript_path.suffix.lower() == '.json':
                try:
                    data = json.loads(content)
                    # Try common JSON transcript formats
                    if isinstance(data, dict):
                        if 'text' in data:
                            return data['text']
                        elif 'transcript' in data:
                            return data['transcript']
                        elif 'captions' in data:
                            return ' '.join([c.get('text', '') for c in data['captions']])
                    elif isinstance(data, list):
                        # List of caption segments
                        return ' '.join([item.get('text', '') for item in data if isinstance(item, dict)])
                except json.JSONDecodeError:
                    pass
            
            # For plain text or other formats, return as-is
            return content
            
        except Exception as e:
            print(f"⚠️  Warning: Could not load transcript {transcript_path.name}: {e}")
            return ""
    
    async def process_lecture_set(
        self,
        video_path: Optional[Path],
        slides_path: Path,
        audio_path: Optional[Path],
        transcript_path: Path,
        lecture_id: str,
        output_base_dir: Path
    ) -> bool:
        """
        Process a complete lecture set with video, slides, audio, and transcript
        
        Args:
            video_path: Path to video file (optional if only using slides + transcript)
            slides_path: Path to PDF slides
            audio_path: Path to audio file (optional, transcript is more important)
            transcript_path: Path to transcript file
            lecture_id: Unique identifier for this lecture
            output_base_dir: Base directory for outputs
            
        Returns:
            True if successful
        """
        print(f"\n{'='*60}")
        print(f"📚 Processing Lecture: {lecture_id}")
        print(f"{'='*60}")
        
        try:
            # Create output directory for this lecture
            lecture_output_dir = output_base_dir / lecture_id
            lecture_output_dir.mkdir(parents=True, exist_ok=True)
            
            # Step 1: Process PDF slides (primary source)
            print(f"\n1️⃣  Processing PDF slides: {slides_path.name}")
            await self.rag.process_document_complete(
                file_path=str(slides_path),
                output_dir=str(lecture_output_dir / "slides_output"),
                parse_method="auto"
            )
            
            # Step 2: Extract and process video frames (if video provided and enabled)
            if video_path and video_path.exists() and self.extract_frames:
                print(f"\n2️⃣  Extracting frames from video: {video_path.name}")
                frames_dir = lecture_output_dir / "video_frames"
                extracted_frames = self.extract_video_frames(
                    video_path, 
                    frames_dir,
                    num_frames=self.frames_per_video
                )
                
                # Process each frame as an image
                for frame_path in extracted_frames:
                    await self.rag.process_document_complete(
                        file_path=str(frame_path),
                        output_dir=str(lecture_output_dir / "frame_outputs"),
                        parse_method="auto"
                    )
            
            # Step 3: Process transcript
            print(f"\n3️⃣  Processing transcript: {transcript_path.name}")
            transcript_text = self.load_transcript(transcript_path)
            
            if transcript_text:
                # Create a content list with transcript and metadata
                content_list = [
                    {
                        "type": "text",
                        "text": f"# Lecture {lecture_id} - Transcript\n\n{transcript_text}",
                        "page_idx": 0
                    }
                ]
                
                # Insert transcript content
                await self.rag.insert_content_list(
                    content_list=content_list,
                    file_path=f"{lecture_id}_transcript.txt",
                    display_stats=True
                )
            
            print(f"\n✅ Successfully processed lecture: {lecture_id}")
            return True
            
        except Exception as e:
            print(f"\n❌ Error processing lecture {lecture_id}: {e}")
            return False


async def main():
    """
    Main function demonstrating how to process your video lecture dataset
    """
    print("🎓 Video Lecture RAG Processor for RAG-Anything")
    print("=" * 60)
    
    # Configuration
    api_key = os.getenv("OPENAI_API_KEY", "your-api-key-here")
    base_url = os.getenv("OPENAI_BASE_URL", None)
    
    if api_key == "your-api-key-here":
        print("\n⚠️  Warning: Please set OPENAI_API_KEY in .env file")
        print("   For testing without API, you can still parse documents.")
    
    # Initialize RAGAnything
    from lightrag.llm.openai import openai_complete_if_cache, openai_embed
    from lightrag.utils import EmbeddingFunc
    
    config = RAGAnythingConfig(
        working_dir="./rag_storage",
        parser="mineru",
        parse_method="auto",
        enable_image_processing=True,
        enable_table_processing=True,
        enable_equation_processing=True,
    )
    
    # Define model functions (only needed for full RAG, not parsing)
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
                "gpt-4o",
                "",
                system_prompt=None,
                history_messages=[],
                messages=messages,
                api_key=api_key,
                base_url=base_url,
                **kwargs,
            )
        elif image_data:
            return openai_complete_if_cache(
                "gpt-4o",
                "",
                system_prompt=None,
                history_messages=[],
                messages=[
                    {"role": "system", "content": system_prompt} if system_prompt else None,
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_data}"}}
                        ],
                    } if image_data else {"role": "user", "content": prompt},
                ],
                api_key=api_key,
                base_url=base_url,
                **kwargs,
            )
        else:
            return llm_model_func(prompt, system_prompt, history_messages, **kwargs)
    
    embedding_func = EmbeddingFunc(
        embedding_dim=3072,
        max_token_size=8192,
        func=lambda texts: openai_embed(
            texts,
            model="text-embedding-3-large",
            api_key=api_key,
            base_url=base_url,
        ),
    )
    
    rag = RAGAnything(
        config=config,
        llm_model_func=llm_model_func,
        vision_model_func=vision_model_func,
        embedding_func=embedding_func,
    )
    
    # Initialize video processor
    processor = VideoLectureProcessor(
        rag=rag,
        extract_frames=True,
        frames_per_video=10,
        frame_extraction_method="uniform"
    )
    
    # Example: Process your lecture data
    # Adjust these paths to match your actual file structure
    print("\n📁 Expected folder structure:")
    print("   lectures/")
    print("   ├── lecture_01/")
    print("   │   ├── video.mp4")
    print("   │   ├── slides.pdf")
    print("   │   ├── audio.mp3")
    print("   │   └── transcript.txt")
    print("   ├── lecture_02/")
    print("   │   └── ...")
    print("   └── ...")
    
    # Example processing (modify paths as needed)
    lectures_dir = Path("./lectures")
    output_dir = Path("./processed_lectures")
    
    if not lectures_dir.exists():
        print(f"\n⚠️  Lectures directory not found: {lectures_dir}")
        print("   Please create the directory and add your lecture files.")
        print("\n💡 You can also process individual files:")
        print("   - PDF slides: Use rag.process_document_complete()")
        print("   - Transcripts: Use rag.insert_content_list()")
        print("   - Video frames: Extract manually and process as images")
        return
    
    # Find all lecture folders
    lecture_folders = [f for f in lectures_dir.iterdir() if f.is_dir()]
    
    if not lecture_folders:
        print(f"\n⚠️  No lecture folders found in {lectures_dir}")
        return
    
    print(f"\n🔍 Found {len(lecture_folders)} lecture folders")
    
    # Process each lecture
    for lecture_folder in lecture_folders:
        lecture_id = lecture_folder.name
        
        # Find files (adjust patterns based on your naming convention)
        video_file = None
        slides_file = None
        audio_file = None
        transcript_file = None
        
        for file in lecture_folder.iterdir():
            if file.suffix.lower() in ['.mp4', '.avi', '.mov', '.mkv']:
                video_file = file
            elif file.suffix.lower() == '.pdf':
                slides_file = file
            elif file.suffix.lower() in ['.mp3', '.wav', '.m4a']:
                audio_file = file
            elif file.suffix.lower() in ['.txt', '.json', '.srt', '.vtt']:
                transcript_file = file
        
        if not slides_file:
            print(f"⚠️  Skipping {lecture_id}: No slides PDF found")
            continue
        
        if not transcript_file:
            print(f"⚠️  Skipping {lecture_id}: No transcript found")
            continue
        
        # Process the lecture set
        await processor.process_lecture_set(
            video_path=video_file,
            slides_path=slides_file,
            audio_path=audio_file,
            transcript_path=transcript_file,
            lecture_id=lecture_id,
            output_base_dir=output_dir
        )
    
    print("\n" + "="*60)
    print("✅ All lectures processed!")
    print(f"📊 RAG knowledge base stored in: {config.working_dir}")
    
    # Example query
    if api_key != "your-api-key-here":
        print("\n💬 Example query:")
        result = await rag.aquery(
            "What are the main topics covered in these lectures?",
            mode="hybrid"
        )
        print(f"Result: {result}")


if __name__ == "__main__":
    print("\n" + "="*60)
    print("📖 How to use this script:")
    print("="*60)
    print("\n1️⃣  Organize your data in folders:")
    print("   lectures/lecture_01/video.mp4, slides.pdf, transcript.txt")
    print("   lectures/lecture_02/...")
    
    print("\n2️⃣  Install opencv for video processing (optional):")
    print("   pip install opencv-python")
    
    print("\n3️⃣  Set your API key in .env file")
    
    print("\n4️⃣  Run this script:")
    print("   python multimodal_video_processor.py")
    
    print("\n" + "="*60)
    print()
    
    # Run the main function
    # asyncio.run(main())
    
    print("💡 Uncomment the asyncio.run(main()) line above to execute")
    print("   Or import this module and use the VideoLectureProcessor class")
