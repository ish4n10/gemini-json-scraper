import json
import os
import sys
import argparse
import re
from pathlib import Path
from datetime import datetime

try:
    from google import genai
except ImportError:
    print("Install: pip install google-genai")
    sys.exit(1)


class GeminiScraper:
    def __init__(self, api_key=None, output_file="training_data.json"):
        api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("Set GEMINI_API_KEY env var or pass --api-key")
        self.client = genai.Client(api_key=api_key)
        self.output_file = Path(output_file)
        self.data = self.load_data()
    
    def load_data(self):
        if self.output_file.exists():
            try:
                with open(self.output_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    return data if isinstance(data, list) else []
            except (json.JSONDecodeError, ValueError):
                return []
        return []
    
    def save_data(self):
        with open(self.output_file, 'w', encoding='utf-8') as f:
            json.dump(self.data, f, indent=2, ensure_ascii=False)
    
    def extract_json(self, text):
        text = re.sub(r'```json\s*', '', text, flags=re.IGNORECASE)
        text = re.sub(r'```\s*', '', text)
        text = text.strip()
        
        try:
            start = text.find('{')
            end = text.rfind('}') + 1
            if start >= 0 and end > start:
                json_str = text[start:end]
                return json.loads(json_str)
        except json.JSONDecodeError:
            pass
        
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            raise ValueError(f"Could not parse JSON from response: {text[:200]}")
    
    def query(self, prompt, document, model="gemini-2.5-flash", temperature=0.7):
        print(f"Querying {model}...")
        response = self.client.models.generate_content(
            model=model,
            contents=prompt,
            config={"temperature": temperature}
        )
        
        try:
            parsed_json = self.extract_json(response.text)
        except Exception as e:
            print(f"Warning: Could not parse JSON: {e}")
            print(f"Raw response: {response.text[:500]}")
            raise
        
        result = {
            "document": document,
            "response": parsed_json,
            "timestamp": datetime.now().isoformat()
        }
        
        self.data.append(result)
        self.save_data()
        print(f"Saved to {self.output_file} ({len(self.data)} entries)")
        return result


def main():
    parser = argparse.ArgumentParser(description="Gemini Scraper for ML training data")
    parser.add_argument("--api-key", help="Gemini API key (or set GEMINI_API_KEY)")
    parser.add_argument("--model", default="gemini-2.5-flash", help="Model name")
    parser.add_argument("--output", default="training_data.json", help="Output JSON file")
    parser.add_argument("--temperature", type=float, default=0.7, help="Temperature")
    
    args = parser.parse_args()
    document = """Themida is a commercial software protector that employs multiple layers of obfuscation to hinder reverse engineering.
One of its most effective techniques is code virtualization, where original machine instructions are translated into a custom bytecode format.
This bytecode is then executed by a virtual machine embedded within the protected binary.

Unlike simple packing or encryption, virtualization fundamentally alters the execution model of the program.
Instead of executing native instructions directly, the CPU executes a dispatcher loop that interprets virtual opcodes.
Each virtual opcode corresponds to one or more original instructions, making static analysis significantly more complex.

The virtual machine used by Themida typically consists of a fetch-decode-execute loop.
A virtual instruction pointer tracks the current position within the bytecode stream.
Handlers are implemented as native code blocks that emulate the behavior of original instructions.

One of the main challenges in reversing Themida virtualization is identifying the boundaries between virtual instructions.
Virtual opcode handlers may be heavily obfuscated and interleaved with junk code.
As a result, naive disassembly often fails to reveal meaningful structure.

To analyze the virtual machine, reverse engineers often begin by locating the dispatcher.
This dispatcher is responsible for reading virtual opcodes and transferring control to the appropriate handler.
Recognizing dispatcher patterns is a crucial step in understanding the virtualization scheme.

Once the dispatcher is identified, the next step is mapping virtual opcodes to their corresponding semantics.
This process typically involves dynamic analysis and extensive tracing.
By observing register and memory changes, analysts can infer the behavior of individual handlers.

Automation becomes essential when dealing with large virtualized code regions.
Scripts can be written to log virtual opcode execution and reconstruct higher-level representations.
Some approaches attempt to lift virtual bytecode into an intermediate representation for further analysis.

However, Themida employs additional countermeasures to complicate analysis.
These include opaque predicates, control flow flattening, and anti-debugging checks.
Such techniques are often intertwined with virtualization logic, further obscuring program behavior.

Despite these challenges, successful devirtualization is possible.
By reconstructing the virtual instruction set and control flow, analysts can recover logic close to the original program.
This process is time-consuming but can greatly simplify vulnerability research and malware analysis.

It is important to note that virtualization schemes evolve over time.
New versions of Themida may introduce changes to opcode formats, handler structures, or dispatcher logic.
As a result, reverse engineering techniques must be continuously adapted.

"""
    prompt = """You are generating TRAINING DATA for a machine learning model.

The task is REEL BOUNDARY DETECTION.

Given a technical or educational document, you must split it into sentences and decide
AFTER EACH SENTENCE whether a short educational reel should END or CONTINUE.

IMPORTANT:
- This is NOT summarization.
- This is NOT narration writing.
- This is NOT slide generation.
- You are ONLY labeling sentence boundaries.

A reel should typically:
- cover one coherent idea
- be suitable for a 20–40 second spoken explanation
- avoid abrupt topic jumps
- end after definitions, comparisons, or examples
- NOT split in the middle of a single idea

Label rules:
- Label = "CONTINUE" if the next sentence is part of the same idea.
- Label = "SPLIT" if the next sentence should start a new reel.

Output STRICT JSON only. No explanations. No markdown.

JSON SCHEMA (must match exactly):

{{
  "doc_id": "<unique_id>",
  "source": {{
    "type": "pdf | article | notes",
    "title": "<short title>",
    "domain": "<subject area>"
  }},
  "sentences": [
    {{
      "sid": <int>,
      "text": "<sentence text>",
      "label": "CONTINUE | SPLIT"
    }}
  ]
}}

CONSTRAINTS:
- Sentences must remain in original order.
- Every sentence MUST have a label.
- Use "SPLIT" sparingly (only when conceptually justified).
- Do NOT split inside definitions or tightly connected explanations.
- Assume the audience is a student watching short explainer reels.

Now generate training data for the following document:

{document}
"""
    try:
        scraper = GeminiScraper(api_key=args.api_key, output_file=args.output)
        formatted_prompt = prompt.format(document=document)
        result = scraper.query(formatted_prompt, document, args.model, args.temperature)
        print(f"\nResponse:\n{json.dumps(result['response'], indent=2)}\n")
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
