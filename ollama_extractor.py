"""
Ollama-based Entity and Fact Extractor for ChatNEP

Uses qwen3:32b for high-quality extraction without API costs.
Extracts: entities, facts, relationships, intent, importance
"""

import requests
import json
from typing import Dict, List, Any
from schema import ExtractionPayload, Entity, Fact, Relationship


class OllamaExtractor:
    """
    Extract ChatNEP structured data using Ollama qwen3:32b.

    Features:
    - Entity extraction (people, places, orgs, etc.)
    - Fact extraction with confidence scores
    - Relationship mapping
    - Intent classification
    - Importance scoring
    """

    def __init__(self, model: str = "qwen3:32b", base_url: str = "http://localhost:11434"):
        self.model = model
        self.base_url = base_url
        print(f"[OllamaExtractor] Initialized with model: {model}")

    def extract(self, text: str) -> ExtractionPayload:
        """
        Extract structured data from conversation text.

        Args:
            text: Conversation utterance or text to extract from

        Returns:
            ExtractionPayload with entities, facts, relationships, etc.
        """
        # Create extraction prompt
        prompt = self._build_extraction_prompt(text)

        # Call Ollama
        response = self._call_ollama(prompt)

        # Parse response into ExtractionPayload
        try:
            payload = self._parse_response(response, text)
            return payload
        except Exception as e:
            print(f"[OllamaExtractor] Parse error: {e}")
            # Return minimal payload
            return self._create_fallback_payload(text)

    def _build_extraction_prompt(self, text: str) -> str:
        """Build the extraction prompt for qwen3:32b."""
        return f"""You are an expert Knowledge Graph Engineer. Extract structured information from the text below.

CRITICAL INSTRUCTIONS:
1. Include ALL specific details: names, places, dates, numbers, organizations
2. DO NOT use generic terms - use concrete, specific values
3. Extract facts with realistic confidence scores (0.0 to 1.0)

TEXT TO ANALYZE:
"{text}"

Extract and return JSON with this EXACT structure:
{{
  "summary": "Detailed summary including ALL specific names/places/details mentioned",
  "entities": [
    {{"name": "specific entity name", "type": "person|place|organization|concept", "attributes": {{}}}}
  ],
  "facts": [
    {{"content": "descriptive fact about the text", "confidence": 0.0-1.0}}
  ],
  "relationships": [
    {{"source": "entity1", "relation": "works_at|lives_in|knows|etc", "target": "entity2"}}
  ],
  "sentiment": 0.0-1.0,
  "intent": "sharing_info|query|correction|preference",
  "importance": 1-10
}}

EXAMPLES OF GOOD vs BAD:
✅ GOOD: "User's name is Alex, lives in Seattle, works at Microsoft"
❌ BAD: "User shares personal information"

✅ GOOD entity: {{"name": "Alex", "type": "person", "attributes": {{}}}}
❌ BAD entity: {{"name": "user", "type": "person", "attributes": {{}}}}

Return ONLY the JSON, no additional text:"""

    def _call_ollama(self, prompt: str, max_retries: int = 2) -> str:
        """Call Ollama API with retry logic."""
        for attempt in range(max_retries):
            try:
                response = requests.post(
                    f"{self.base_url}/api/generate",
                    json={
                        "model": self.model,
                        "prompt": prompt,
                        "stream": False,
                        "options": {
                            "temperature": 0.1,  # Low temperature for consistent extraction
                            "top_p": 0.9,
                            "num_predict": 1000
                        }
                    },
                    timeout=120  # qwen3:32b can be slow
                )

                if response.status_code != 200:
                    raise Exception(f"Ollama returned status {response.status_code}")

                data = response.json()
                return data.get("response", "")

            except requests.exceptions.Timeout:
                if attempt < max_retries - 1:
                    print(f"[OllamaExtractor] Timeout, retrying ({attempt + 1}/{max_retries})...")
                    continue
                raise Exception("Ollama request timed out after retries")
            except Exception as e:
                if attempt < max_retries - 1:
                    continue
                raise e

        return ""

    def _parse_response(self, response: str, original_text: str) -> ExtractionPayload:
        """Parse Ollama's JSON response into ExtractionPayload."""
        # Extract JSON from response (sometimes model adds extra text)
        json_str = response.strip()

        # Try to find JSON block
        if "```json" in json_str:
            json_str = json_str.split("```json")[1].split("```")[0].strip()
        elif "```" in json_str:
            json_str = json_str.split("```")[1].split("```")[0].strip()

        # Find JSON object bounds
        start = json_str.find("{")
        end = json_str.rfind("}") + 1

        if start == -1 or end == 0:
            raise ValueError("No JSON object found in response")

        json_str = json_str[start:end]

        # Parse JSON
        data = json.loads(json_str)

        # Convert to ExtractionPayload with correct schema
        entities = [
            Entity(
                name=e.get("name", "Unknown"),
                type=e.get("type", "concept"),
                attributes=e.get("attributes", {})
            )
            for e in data.get("entities", [])
        ]

        facts = [
            Fact(
                content=f.get("content", ""),
                confidence=float(f.get("confidence", 0.7))
            )
            for f in data.get("facts", [])
        ]

        relationships = [
            Relationship(
                source=r.get("source", ""),
                relation=r.get("relation", "related_to"),
                target=r.get("target", "")
            )
            for r in data.get("relationships", [])
        ]

        summary = data.get("summary", original_text[:200])
        sentiment = float(data.get("sentiment", 0.5))
        intent = data.get("intent", "sharing_info")
        importance = int(data.get("importance", 5))

        return ExtractionPayload(
            summary=summary,
            entities=entities,
            facts=facts,
            relationships=relationships,
            sentiment=sentiment,
            intent=intent,
            importance=importance
        )

    def _create_fallback_payload(self, text: str) -> ExtractionPayload:
        """Create a minimal fallback payload if extraction fails."""
        return ExtractionPayload(
            summary=text[:200],
            entities=[],
            facts=[],
            relationships=[],
            sentiment=0.5,
            intent="sharing_info",
            importance=5
        )


# Global instance
extractor = None


def init_ollama_extractor(model: str = "qwen3:32b"):
    """Initialize the global Ollama extractor."""
    global extractor
    extractor = OllamaExtractor(model=model)
    return extractor


if __name__ == "__main__":
    # Test the extractor
    print("Testing Ollama Extractor with qwen3:32b...")
    print("This may take a moment to load the model...\n")

    extractor = OllamaExtractor()

    # Test text
    test_text = "My name is Alice and I work at Google in Mountain View. I love building AI systems with Python and TensorFlow."

    print(f"Input text:\n{test_text}\n")
    print("Extracting...")

    result = extractor.extract(test_text)

    print("\n" + "="*60)
    print("EXTRACTION RESULTS:")
    print("="*60)
    print(f"\nSummary: {result.summary}")
    print(f"Intent: {result.intent}")
    print(f"Importance: {result.importance}/10")

    print(f"\nSentiment: {result.sentiment:.2f}")

    print(f"\nEntities ({len(result.entities)}):")
    for e in result.entities:
        print(f"  - {e.name} ({e.type})")

    print(f"\nFacts ({len(result.facts)}):")
    for f in result.facts:
        print(f"  - {f.content} [confidence: {f.confidence:.2f}]")

    print(f"\nRelationships ({len(result.relationships)}):")
    for r in result.relationships:
        print(f"  - {r.source} --[{r.relation}]--> {r.target}")

    print("\n✅ Ollama Extractor test complete!")
