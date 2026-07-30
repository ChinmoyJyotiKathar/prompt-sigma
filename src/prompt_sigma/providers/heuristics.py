import re
import json
from typing import Any, Optional
from pydantic import ValidationError
from prompt_sigma.core.interfaces import EvaluatorProtocol, EvalScore

class PydanticHeuristicProvider:
    """Evaluates if the output conforms to a given Pydantic schema."""
    
    async def evaluate(self, output: str, expected_schema: Optional[Any] = None) -> EvalScore:
        if expected_schema is None:
            return EvalScore(score=1.0, reasoning="No schema provided, format valid.", metadata={"status": "skipped"})
            
        try:
            # Try parsing the string output as JSON
            parsed_json = json.loads(output)
            # Validate against Pydantic schema
            expected_schema.model_validate(parsed_json)
            return EvalScore(score=1.0, reasoning="Output exactly matches the expected Pydantic schema.")
        except json.JSONDecodeError as e:
            return EvalScore(score=0.0, reasoning=f"Invalid JSON format: {str(e)}", metadata={"error": "json_decode_error"})
        except ValidationError as e:
            return EvalScore(score=0.0, reasoning=f"Schema validation failed: {str(e)}", metadata={"error": "pydantic_validation_error"})

class RegexHeuristicProvider:
    """Evaluates if the output contains prohibited PII or missing required patterns."""
    
    def __init__(self, prohibit_pii: bool = True, require_citations: bool = False):
        self.prohibit_pii = prohibit_pii
        self.require_citations = require_citations
        # Simple regex for demonstration: SSN and Email
        self.pii_patterns = [
            r"\b\d{3}-\d{2}-\d{4}\b", # SSN
            r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b" # Email
        ]
        self.citation_pattern = r"\[\d+\]" # e.g. [1], [2]
        
    async def evaluate(self, output: str, expected_schema: Optional[Any] = None) -> EvalScore:
        if self.prohibit_pii:
            for pattern in self.pii_patterns:
                if re.search(pattern, output):
                    return EvalScore(score=0.0, reasoning="PII detected in output.", metadata={"violation": "pii_found"})
                    
        if self.require_citations:
            if not re.search(self.citation_pattern, output):
                return EvalScore(score=0.0, reasoning="Required citations not found in output.", metadata={"violation": "missing_citations"})
                
        return EvalScore(score=1.0, reasoning="All regex heuristics passed.")
