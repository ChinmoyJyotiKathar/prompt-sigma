import json
import httpx
import re
from tenacity import retry, stop_after_attempt, wait_exponential
from prompt_sigma.core.interfaces import JudgeLLMProtocol, EvalScore

# G-Eval prompt template
G_EVAL_PROMPT = """
You are an expert evaluator. You will be given a context, an output, and a specific evaluation criteria.
Your task is to evaluate the output based on the criteria.

Criteria: {criteria}
Context: {context}
Output: {output}

Please evaluate the output. First, provide a step-by-step reasoning for your evaluation.
Then, on a new line, provide a single numerical score between 1 and {scoring_scale} (inclusive).
Format your response exactly as follows:
Reasoning: <your step by step reasoning>
Score: <number>
"""

class BaseJudgeProvider:
    """Base class handling shared logic like prompt formatting and score parsing."""
    
    def format_prompt(self, context: str, output: str, criteria: str, scoring_scale: int) -> str:
        return G_EVAL_PROMPT.format(
            criteria=criteria,
            context=context,
            output=output,
            scoring_scale=scoring_scale
        )
        
    def parse_response(self, response_text: str) -> EvalScore:
        """Parses the text output expecting 'Reasoning: ... \n Score: ...'"""
        reasoning = ""
        score = 0.0
        
        # Try to extract Score
        score_match = re.search(r'Score:\s*([\d.]+)', response_text)
        if score_match:
            score = float(score_match.group(1))
            
        # Try to extract Reasoning
        reasoning_match = re.search(r'Reasoning:\s*(.*?)(?:Score:|$)', response_text, re.DOTALL)
        if reasoning_match:
            reasoning = reasoning_match.group(1).strip()
            
        return EvalScore(score=score, reasoning=reasoning, metadata={"raw_response": response_text})

class OllamaJudgeProvider(BaseJudgeProvider):
    """Judge using local Ollama model."""
    
    def __init__(self, model_name: str = "llama3", temperature: float = 0.0, host: str = "http://localhost:11434"):
        self.model_name = model_name
        self.temperature = temperature
        self.host = host

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    async def score_output(self, context: str, output: str, criteria: str, scoring_scale: int = 5) -> EvalScore:
        prompt = self.format_prompt(context, output, criteria, scoring_scale)
        
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{self.host}/api/generate",
                json={
                    "model": self.model_name,
                    "prompt": prompt,
                    "temperature": self.temperature,
                    "stream": False
                },
                timeout=60.0
            )
            response.raise_for_status()
            data = response.json()
            
        return self.parse_response(data.get("response", ""))

class OpenAIJudgeProvider(BaseJudgeProvider):
    """Judge using OpenAI API."""
    
    def __init__(self, model_name: str = "gpt-4o", temperature: float = 0.0, api_key: str = ""):
        self.model_name = model_name
        self.temperature = temperature
        self.api_key = api_key
        
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    async def score_output(self, context: str, output: str, criteria: str, scoring_scale: int = 5) -> EvalScore:
        prompt = self.format_prompt(context, output, criteria, scoring_scale)
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        async with httpx.AsyncClient() as client:
            response = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers=headers,
                json={
                    "model": self.model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": self.temperature
                },
                timeout=60.0
            )
            response.raise_for_status()
            data = response.json()
            
        content = data["choices"][0]["message"]["content"]
        return self.parse_response(content)

class GroqJudgeProvider(BaseJudgeProvider):
    """Judge using Groq API."""
    
    def __init__(self, model_name: str = "llama3-70b-8192", temperature: float = 0.0, api_key: str = ""):
        self.model_name = model_name
        self.temperature = temperature
        self.api_key = api_key
        
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    async def score_output(self, context: str, output: str, criteria: str, scoring_scale: int = 5) -> EvalScore:
        prompt = self.format_prompt(context, output, criteria, scoring_scale)
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        async with httpx.AsyncClient() as client:
            response = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers=headers,
                json={
                    "model": self.model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": self.temperature
                },
                timeout=60.0
            )
            response.raise_for_status()
            data = response.json()
            
        content = data["choices"][0]["message"]["content"]
        return self.parse_response(content)
