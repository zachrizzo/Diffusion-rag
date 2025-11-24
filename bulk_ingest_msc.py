"""
Bulk Ingestion Script for MSC Dataset into Defusion RAG

Uses Ollama (qwen3:32b + nomic-embed-text) for efficient local processing.
Processes conversations from HuggingFace MSC dataset and stores as ChatNEP memories.

Features:
- Batch processing (100 conversations at a time)
- Auto-save every 1000 memories
- Progress tracking with tqdm
- Error handling and logging
- Resume capability
"""

import os
import uuid
import json
import argparse
import asyncio
from datetime import datetime
from typing import List, Dict, Any
from tqdm import tqdm
from datasets import load_dataset

from schema import ChatNEP
from vector_store import VectorStore, vector_store as global_vector_store
from ollama_extractor import OllamaExtractor
from ollama_embeddings import OllamaEmbedder
from ingest import generate_nep_node
from config import config


class BulkIngester:
    """Handles bulk ingestion of MSC dataset into Defusion RAG."""

    def __init__(
        self,
        output_dir: str = "data",
        batch_size: int = 100,
        autosave_interval: int = 1000,
        extraction_model: str = "qwen3:32b",
        embedding_model: str = "nomic-embed-text",
        engine: str = "openai",
        max_concurrent: int = 5
    ):
        """
        Initialize the bulk ingester.

        Args:
            output_dir: Directory to save vector store data
            batch_size: Number of conversations to process in each batch
            autosave_interval: Save every N memories
            extraction_model: Ollama model for entity extraction
            embedding_model: Ollama model for embeddings
            engine: 'openai' to reuse the existing ingestion pipeline, 'ollama' for local models
            max_concurrent: Maximum number of concurrent requests (default 5 for Ollama)
        """
        self.output_dir = output_dir
        self.batch_size = batch_size
        self.autosave_interval = autosave_interval
        self.engine = engine.lower()
        self.max_concurrent = max_concurrent

        if self.engine not in {"openai", "anthropic", "ollama"}:
            raise ValueError("Engine must be 'openai', 'anthropic', or 'ollama'")

        # ALWAYS use Ollama embeddings (768-dim) for cost savings
        # Only the LLM/extractor changes based on engine
        print("[BulkIngester] Initializing with Ollama embeddings (768-dim)...")
        self.embedder = OllamaEmbedder(model=embedding_model)

        if self.engine == "ollama":
            print(f"[BulkIngester] Using Ollama extraction model: {extraction_model}")
            self.extractor = OllamaExtractor(model=extraction_model)
        else:
            print(f"[BulkIngester] Using {self.engine.upper()} for extraction with structured output")
            self.extractor = None

        # Always use global vector store (768-dim Ollama embeddings)
        self.vector_store = global_vector_store

        if self.vector_store.load(output_dir):
            print(f"[BulkIngester] Loaded existing store with {len(self.vector_store.neps)} memories")
        else:
            print("[BulkIngester] No existing store found, starting fresh")

        # Stats tracking
        self.stats = {
            "total_processed": 0,
            "successful": 0,
            "failed": 0,
            "skipped": 0,
            "start_time": datetime.now()
        }

        # Error log
        self.error_log = []
        
        # Deduplication tracking
        self.processed_samples = set()
        self.processed_samples_file = os.path.join(output_dir, "processed_samples.json")
        self._load_processed_samples()

    def _load_processed_samples(self):
        """Load the set of already processed sample hashes."""
        if os.path.exists(self.processed_samples_file):
            try:
                with open(self.processed_samples_file, 'r') as f:
                    data = json.load(f)
                    self.processed_samples = set(data.get("processed", []))
                print(f"[BulkIngester] Loaded {len(self.processed_samples)} processed sample hashes")
            except Exception as e:
                print(f"[BulkIngester] Warning: Could not load processed samples: {e}")
                self.processed_samples = set()
        else:
            print("[BulkIngester] No processed samples file found, starting fresh")
    
    def _save_processed_samples(self):
        """Save the set of processed sample hashes."""
        try:
            with open(self.processed_samples_file, 'w') as f:
                json.dump({"processed": list(self.processed_samples)}, f)
        except Exception as e:
            print(f"[BulkIngester] Warning: Could not save processed samples: {e}")
    
    def _get_sample_hash(self, conversation: Dict[str, Any]) -> str:
        """Generate a hash for a conversation sample to track if it's been processed."""
        import hashlib
        # Create a stable string representation of the conversation
        conv_str = json.dumps(conversation, sort_keys=True)
        return hashlib.md5(conv_str.encode()).hexdigest()
    
    def load_msc_dataset(self, split: str = "train", max_samples: int = None) -> List[Dict[str, Any]]:
        """
        Load conversational dataset from HuggingFace.

        Args:
            split: Dataset split (train/validation/test)
            max_samples: Limit number of samples to load (None = all)

        Returns:
            List of conversation samples
        """
        print(f"[BulkIngester] Loading conversational dataset (split={split})...")

        # Try multiple datasets in order of preference
        datasets_to_try = [
            ("empathetic_dialogues", "train"),
            ("Anthropic/hh-rlhf", "train"),
            ("daily_dialog", "train"),
        ]

        for dataset_name, dataset_split in datasets_to_try:
            try:
                print(f"[BulkIngester] Trying {dataset_name}...")

                # Handle split name differences
                actual_split = dataset_split if split == "train" else split

                dataset = load_dataset(dataset_name, split=actual_split, trust_remote_code=False)

                samples = []
                for i, item in enumerate(dataset):
                    if max_samples and i >= max_samples:
                        break
                    samples.append(item)

                print(f"[BulkIngester] Loaded {len(samples)} conversations from {dataset_name}")
                return samples

            except Exception as e:
                print(f"[BulkIngester] Failed to load {dataset_name}: {e}")
                continue

        print("[BulkIngester] All datasets failed. Trying final fallback...")

        # Final fallback: use tiny-shakespeare which is always available
        try:
            dataset = load_dataset("tiny_shakespeare", split="train")
            samples = []
            # Split text into chunks to simulate conversations
            text = dataset[0]['text']
            chunks = [text[i:i+500] for i in range(0, len(text), 500)]

            for i, chunk in enumerate(chunks):
                if max_samples and i >= max_samples:
                    break
                samples.append({"text": chunk})

            print(f"[BulkIngester] Loaded {len(samples)} text chunks from tiny_shakespeare")
            return samples

        except Exception as e:
            print(f"[BulkIngester] Final fallback failed: {e}")
            return []

    def process_conversation(self, conversation: Dict[str, Any]) -> bool:
        """
        Process a single conversation and store as ChatNEP.

        Args:
            conversation: Conversation data from dataset

        Returns:
            True if successful, False otherwise
        """
        try:
            # Check for duplicates
            sample_hash = self._get_sample_hash(conversation)
            if sample_hash in self.processed_samples:
                self.stats["skipped"] += 1
                return False
            # Extract conversation text
            # Handle different dataset formats
            text = None

            if "dialog" in conversation:
                # daily_dialog format
                dialog = conversation["dialog"]
                if isinstance(dialog, list):
                    text = " ".join(str(u) for u in dialog)
                else:
                    text = str(dialog)

            elif "prompt" in conversation and "chosen" in conversation:
                # Anthropic/hh-rlhf format
                text = f"{conversation['prompt']} {conversation['chosen']}"

            elif "utterance" in conversation:
                # empathetic_dialogues format
                text = conversation["utterance"]

            elif "context" in conversation and "response" in conversation:
                # Generic dialogue format
                text = f"{conversation['context']} {conversation['response']}"

            elif "text" in conversation:
                # Generic text format (e.g., tiny_shakespeare)
                text = conversation["text"]

            else:
                # Try to extract any text field
                for key in ["content", "message", "conversation", "dialogue"]:
                    if key in conversation:
                        text = str(conversation[key])
                        break

            # If still no text, convert the whole conversation to string
            if not text:
                text = str(conversation)

            # Skip empty or very short conversations
            if not text or len(text.strip()) < 20:
                self.stats["skipped"] += 1
                return False

            # Unified ingestion path for both OpenAI and Ollama
            # We pass the custom extractor/embedder if using Ollama
            
            ingest_state = {
                "user_input": text,
                "save_directory": self.output_dir,
                # Pass the vector store instance to ensure we use the correct one (e.g. 768 dim for Ollama)
                "vector_store": self.vector_store
            }
            
            # Run the unified ingestion pipeline
            # Always pass Ollama embedder, only pass extractor for Ollama engine
            result = asyncio.run(generate_nep_node(
                ingest_state,
                custom_extractor=self.extractor if self.engine == "ollama" else None,
                custom_embedder=self.embedder  # Always use Ollama embeddings
            ))

            if not result or "error" in result or "generated_nep" not in result:
                error_msg = result.get("error", "unknown error") if isinstance(result, dict) else "unknown error"
                raise RuntimeError(f"Ingestion pipeline failed: {error_msg}")

            self.stats["successful"] += 1
            self.processed_samples.add(sample_hash)
            return True

        except Exception as e:
            self.stats["failed"] += 1
            self.error_log.append({
                "conversation": str(conversation)[:200],
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            })
            return False

    async def process_conversation_async(self, conv: Dict[str, Any], semaphore: asyncio.Semaphore) -> bool:
        """
        Process a single conversation asynchronously with semaphore control.

        Args:
            conv: Conversation data
            semaphore: Semaphore to limit concurrent requests

        Returns:
            True if successful, False otherwise
        """
        async with semaphore:
            # Run the synchronous process_conversation in a thread pool
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(None, self.process_conversation, conv)

    async def ingest_batch_async(self, conversations: List[Dict[str, Any]]) -> int:
        """
        Process a batch of conversations concurrently.

        Args:
            conversations: List of conversation samples

        Returns:
            Number of successfully processed conversations
        """
        semaphore = asyncio.Semaphore(self.max_concurrent)

        # Create tasks for all conversations
        tasks = [
            self.process_conversation_async(conv, semaphore)
            for conv in conversations
        ]

        # Process with progress bar
        successful = 0
        for i, task in enumerate(tqdm(asyncio.as_completed(tasks), total=len(tasks), desc=f"Processing batch (max {self.max_concurrent} concurrent)", leave=False)):
            result = await task
            if result:
                successful += 1

            self.stats["total_processed"] += 1

            # Auto-save checkpoint
            if self.stats["total_processed"] % self.autosave_interval == 0:
                self.save_checkpoint()

        return successful

    def ingest_batch(self, conversations: List[Dict[str, Any]]) -> int:
        """
        Process a batch of conversations (wrapper for async version).

        Args:
            conversations: List of conversation samples

        Returns:
            Number of successfully processed conversations
        """
        return asyncio.run(self.ingest_batch_async(conversations))

    def save_checkpoint(self):
        """Save current progress to disk."""
        print(f"\n[BulkIngester] Saving checkpoint at {self.stats['total_processed']} memories...")
        self.vector_store.save(self.output_dir)

        # Save stats
        stats_path = os.path.join(self.output_dir, "ingestion_stats.json")
        with open(stats_path, "w") as f:
            json.dump({
                **self.stats,
                "start_time": self.stats["start_time"].isoformat(),
                "checkpoint_time": datetime.now().isoformat()
            }, f, indent=2)

        print(f"[BulkIngester] Checkpoint saved to {self.output_dir}/")
        
        # Save processed samples
        self._save_processed_samples()

    def run(self, max_samples: int = None, split: str = "train"):
        """
        Run the bulk ingestion process.

        Args:
            max_samples: Maximum number of samples to process (None = all)
            split: Dataset split to use
        """
        print("\n" + "="*70)
        print("DEFUSION RAG BULK INGESTION - MSC Dataset")
        print("="*70)
        print(f"Output directory: {self.output_dir}")
        print(f"Batch size: {self.batch_size}")
        print(f"Auto-save interval: {self.autosave_interval}")
        if self.engine == "ollama":
            print(f"Extraction model: {self.extractor.model}")
            print(f"Embedding model: {self.embedder.model} (768 dims)")
        else:
            print("Extraction model: gpt-4o-mini (OpenAI structured output)")
            print("Embedding model: text-embedding-3-small (1536 dims)")
        print(f"Ingestion engine: {self.engine}")
        print("="*70 + "\n")

        # Load dataset
        conversations = self.load_msc_dataset(split=split, max_samples=max_samples)

        if not conversations:
            print("[BulkIngester] No conversations loaded. Exiting.")
            return

        # Process in batches
        total_batches = (len(conversations) + self.batch_size - 1) // self.batch_size

        with tqdm(total=len(conversations), desc="Overall progress") as pbar:
            for batch_idx in range(total_batches):
                start_idx = batch_idx * self.batch_size
                end_idx = min(start_idx + self.batch_size, len(conversations))
                batch = conversations[start_idx:end_idx]

                print(f"\n[Batch {batch_idx + 1}/{total_batches}] Processing {len(batch)} conversations...")
                successful = self.ingest_batch(batch)
                pbar.update(len(batch))

                print(f"[Batch {batch_idx + 1}/{total_batches}] {successful}/{len(batch)} successful")

        # Final save
        print("\n[BulkIngester] Ingestion complete! Saving final state...")
        self.save_checkpoint()

        # Save error log if any
        if self.error_log:
            error_log_path = os.path.join(self.output_dir, "error_log.json")
            with open(error_log_path, "w") as f:
                json.dump(self.error_log, f, indent=2)
            print(f"[BulkIngester] Error log saved to {error_log_path}")

        # Print final stats
        self.print_stats()

    def print_stats(self):
        """Print final ingestion statistics."""
        elapsed = datetime.now() - self.stats["start_time"]
        elapsed_mins = elapsed.total_seconds() / 60

        print("\n" + "="*70)
        print("INGESTION STATISTICS")
        print("="*70)
        print(f"Total processed:     {self.stats['total_processed']}")
        print(f"Successful:          {self.stats['successful']}")
        print(f"Failed:              {self.stats['failed']}")
        print(f"Skipped:             {self.stats['skipped']}")
        print(f"Final memory count:  {len(self.vector_store.neps)}")
        print(f"Time elapsed:        {elapsed_mins:.2f} minutes")
        print(f"Average rate:        {self.stats['total_processed'] / elapsed_mins:.2f} conversations/min")
        print("="*70 + "\n")


def main():
    """Main entry point for bulk ingestion."""
    parser = argparse.ArgumentParser(description="Bulk ingest MSC dataset into Defusion RAG")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Maximum number of samples to process (default: all)")
    parser.add_argument("--batch-size", type=int, default=100,
                        help="Batch size for processing (default: 100)")
    parser.add_argument("--autosave-interval", type=int, default=1000,
                        help="Auto-save every N memories (default: 1000)")
    parser.add_argument("--output-dir", type=str, default="data",
                        help="Output directory for vector store (default: data/)")
    parser.add_argument("--split", type=str, default="train",
                        choices=["train", "validation", "test"],
                        help="Dataset split to use (default: train)")
    parser.add_argument("--engine", type=str, default=config.engine,
                        choices=["openai", "ollama", "anthropic"],
                        help=f"Ingestion engine to use (default: {config.engine})")

    args = parser.parse_args()

    # Create ingester
    ingester = BulkIngester(
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        autosave_interval=args.autosave_interval,
        engine=args.engine
    )

    # Run ingestion
    try:
        ingester.run(max_samples=args.max_samples, split=args.split)
    except KeyboardInterrupt:
        print("\n[BulkIngester] Interrupted by user. Saving progress...")
        ingester.save_checkpoint()
        print("[BulkIngester] Progress saved. You can resume later.")
    except Exception as e:
        print(f"\n[BulkIngester] Fatal error: {e}")
        print("[BulkIngester] Attempting to save progress...")
        ingester.save_checkpoint()
        raise


if __name__ == "__main__":
    main()
