#!/usr/bin/env -S uv run --script
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "accelerate==1.12.0",
#   "av==16.1.0",
#   "pillow==12.0.0",
#   "transformers==4.57.3",
#   "torch==2.9.0",
#   "torchvision",
#   "torchcodec==0.9.1; platform_machine != 'aarch64'",

"""
Segmented inference example for Cosmos-Reason2 to handle long videos.
This script splits the video into chunks (e.g., 60 seconds) and processes them sequentially
to avoid Out-Of-Memory (OOM) errors.
It also saves the generated captions to a text file.

Usage:
    python scripts/inference_segmented.py --video_path /path/to/video.mp4 --output_file captions.txt
    python scripts/inference_segmented.py --model_path "H:/huggingface/Cosmos-Reason2-2B"
"""

import argparse
import gc
import os
import sys
from typing import List

import av
import torch
from PIL import Image
from tqdm import tqdm
from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor
from transformers.generation.streamers import BaseStreamer

# Constants
ROOT = os.path.dirname(os.path.abspath(__file__))
# Sample rate (frames per second) for the model
TARGET_FPS = 4
# Duration of each segment in seconds (1 minute)
SEGMENT_DURATION_SEC = 60

class ProgressStreamer(BaseStreamer):
    """
    Custom Streamer to display token generation progress and ETA using tqdm.
    """
    def __init__(self, max_new_tokens: int):
        # leave=True keeps the progress bar on screen after completion
        self.pbar = tqdm(total=max_new_tokens, desc="    [Debug] Generation Progress", unit="token", leave=True)
        self.is_prompt = True

    def put(self, value):
        # The first call usually contains the input prompt (passed all at once)
        if self.is_prompt:
            self.is_prompt = False
        else:
            # Subsequent calls represent newly generated tokens
            self.pbar.update(1)

    def end(self):
        self.pbar.close()

def get_video_duration(video_path: str) -> float:
    """
    Get the total duration of the video in seconds.

    Args:
        video_path (str): Path to the video file.

    Returns:
        float: Duration in seconds.
    """
    try:
        with av.open(video_path) as container:
            video_stream = container.streams.video[0]
            # Calculate duration based on stream metadata
            if video_stream.duration:
                return float(video_stream.duration * video_stream.time_base)
            else:
                print("Warning: Could not determine video duration from metadata.")
                return 0.0
    except Exception as e:
        print(f"Error checking video duration: {e}")
        return 0.0

def frame_generator(video_path: str, start_sec: float, end_sec: float, fps: int) -> List[Image.Image]:
    """
    Extract frames from a specific time segment of the video.

    Args:
        video_path (str): Path to the video file.
        start_sec (float): Start time in seconds.
        end_sec (float): End time in seconds.
        fps (int): Frames per second to sample.

    Returns:
        List[Image.Image]: List of PIL images for this segment.
    """
    frames = []
    try:
        print("    [Debug] frame_generator: Opening video container...")
        with av.open(video_path) as container:
            stream = container.streams.video[0]
            
            # Disabled AUTO thread_type. Multi-threading in FFmpeg can cause deadlocks 
            # if the video file has corrupted frames or unusual encoding at specific timestamps.
            # stream.thread_type = 'AUTO' 
            
            # Calculate the time base interval for seeking
            seek_target = int(start_sec / stream.time_base)
            
            print(f"    [Debug] frame_generator: Seeking to target timestamp: {seek_target}...")
            # Seek to the start point (closest keyframe)
            container.seek(seek_target, stream=stream)
            print("    [Debug] frame_generator: Seek completed. Starting to decode frames...")
            
            last_captured_time = -1.0
            min_interval = 1.0 / fps
            frame_count = 0

            for frame in container.decode(stream):
                frame_count += 1
                current_time = float(frame.time)

                if frame_count % 300 == 0:
                     print(f"    [Debug] frame_generator: Still decoding... Current frame time is {current_time:.2f}s")

                # Stop if we passed the end of the segment
                if current_time > end_sec:
                    print(f"    [Debug] frame_generator: Reached segment end ({end_sec}s). Stopping decode.")
                    break
                
                # Skip frames before the actual start time (due to keyframe seeking)
                if current_time < start_sec:
                    continue

                # Capture frame if enough time has passed since last capture
                if last_captured_time < 0 or (current_time - last_captured_time) >= min_interval:
                    pil_image = frame.to_image()
                    frames.append(pil_image)
                    last_captured_time = current_time
                    
            print(f"    [Debug] frame_generator: Successfully finished decoding sequence.")
    except Exception as e:
        print(f"    [Debug] frame_generator Error: {e}")
        
    return frames

def main():
    """
    Main function to run segmented inference.
    """
    # 1. Parse Arguments
    parser = argparse.ArgumentParser(description="Run segmented inference on a video.")
    parser.add_argument(
        "--video_path", 
        type=str, 
        default="nvidia/Cosmos-Reason2",
        help="HuggingFace model ID or local path."
    )
    args = parser.parse_args()

    # 2. Check Video Path
    if not os.path.exists(args.video_path):
        print(f"Error: Video file not found at {args.video_path}")
        sys.exit(1)

    # 3. Initialize Model
    print(f"Loading model from {args.model_path}...")
    try:
        processor = Qwen3VLProcessor.from_pretrained(args.model_path, trust_remote_code=True)
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            args.model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16
        ).cuda().eval()
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Please ensure you provided the correct model ID or path.")
        sys.exit(1)

    # 4. Calculate Segmentation
    total_duration = get_video_duration(args.video_path)
    print(f"Total video duration: {total_duration:.2f} seconds")
    
    if total_duration == 0:
        print("Could not detect video duration, will continue reading segments until the end of the video...")
        total_duration = float('inf')

    # 5. Open Output File and Process
    print(f"Results will be saved to: {args.output_file}")
    
    # Open file in 'w' mode to overwrite existing file
    with open(args.output_file, "w", encoding="utf-8") as f_out:
        f_out.write(f"Inference Results for: {args.video_path}\n")
        f_out.write("=" * 50 + "\n\n")

        current_time = 0.0
        chunk_index = 0

        while current_time < total_duration:
            end_time = min(current_time + SEGMENT_DURATION_SEC, total_duration)
            print(f"\n--- Processing Segment {chunk_index + 1}: {current_time:.1f}s to {end_time:.1f}s ---")

            # A. Extract frames
            segment_frames = frame_generator(args.video_path, current_time, end_time, TARGET_FPS)
            
            if not segment_frames:
                print("No frames extracted for this segment (reached end of video or an error occurred).")
                break

            print(f"Extracted {len(segment_frames)} frames.")

            # Check if this is the last chunk (by comparing expected frame count)
            expected_frames = int((end_time - current_time) * TARGET_FPS)
            is_last_chunk = False
            # If we extracted fewer than 90% of expected frames, assume the video has ended
            if len(segment_frames) < (expected_frames * 0.9):
                is_last_chunk = True
                print("Notice: Extracted fewer frames than expected. Assuming end of video.")

            # B. Prepare Conversation
            conversation = [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": "You are a helpful assistant."}],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "video",
                            "video": segment_frames,
                            "fps": TARGET_FPS,
                            "video_processor": processor.video_processor,
                        },
                        {"type": "text", "text": f"Please describe the events happening in this video segment ({current_time:.0f}s - {end_time:.0f}s) in detail."},
                    ],
                },
            ]

            # C. Model Generation
            try:
                print("    [Debug] Emptying CUDA cache to prevent memory fragmentation...")
                torch.cuda.empty_cache()
                
                print("    [Debug] Applying chat template and tokenizing inputs...")
                inputs = processor.apply_chat_template(
                    conversation,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                    fps=TARGET_FPS,
                )
                
                print("    [Debug] Moving inputs to GPU...")
                inputs = inputs.to(model.device)

                print("    [Debug] Starting model generation (this may take a while)...")
                
                # Initialize Progress Bar Streamer
                max_new_tokens = 512
                streamer = ProgressStreamer(max_new_tokens)
                
                with torch.no_grad():
                    generated_ids = model.generate(
                        **inputs, 
                        max_new_tokens=max_new_tokens,
                        use_cache=True,
                        streamer=streamer  # Pass the streamer to the generate function
                    )
                
                print("    [Debug] Decoding generated tokens...")
                generated_ids_trimmed = [
                    out_ids[len(in_ids):]
                    for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
                ]
                output_text = processor.batch_decode(
                    generated_ids_trimmed, 
                    skip_special_tokens=True, 
                    clean_up_tokenization_spaces=False
                )[0]

                # D. Print and Save
                print(f"Output:\n{output_text}")
                
                # Write to file immediately and force flush
                f_out.write(f"### Segment {chunk_index + 1} ({current_time:.1f}s - {end_time:.1f}s)\n")
                f_out.write(output_text + "\n\n")
                f_out.flush() 

            except Exception as e:
                print(f"Error processing segment {chunk_index}: {e}")
                f_out.write(f"### Segment {chunk_index + 1} (Error)\n")
                f_out.write(f"Error: {e}\n\n")
                f_out.flush() 

            # E. Cleanup Memory
            del inputs
            if 'generated_ids' in locals():
                del generated_ids
            if 'generated_ids_trimmed' in locals():
                del generated_ids_trimmed
            del segment_frames
            del conversation
            if 'streamer' in locals():
                del streamer
            
            gc.collect()
            torch.cuda.empty_cache()

            # F. End Check
            if is_last_chunk:
                print("\nReached the end of the video stream.")
                break

            current_time = end_time
            chunk_index += 1

    print("\nProcessing complete. Results saved.")
    sys.exit(0)

if __name__ == "__main__":
    main()