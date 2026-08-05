from typing import Any, Optional
import time
from langfuse import Langfuse
from prompt_sigma.core.interfaces import TelemetryProtocol

class LangfuseTelemetryProvider:
    """Telemetry provider using Langfuse for tracing and observability."""
    
    def __init__(self, public_key: Optional[str] = None, secret_key: Optional[str] = None, host: str = "https://cloud.langfuse.com"):
        self.public_key = public_key
        self.secret_key = secret_key
        self.host = host
        
        # Initialize only if keys are provided (useful for local dev where telemetry might be disabled)
        self.langfuse = None
        if self.public_key and self.secret_key:
            self.langfuse = Langfuse(
                public_key=self.public_key,
                secret_key=self.secret_key,
                host=self.host
            )
            
    async def log_trace(self, trace_name: str, input_data: Any, output_data: Any, duration_ms: float, cost: float = 0.0) -> None:
        """Logs a trace to Langfuse."""
        if not self.langfuse:
            # Telemetry disabled/unconfigured
            return
            
        # In a fully async environment, we'd use langfuse async wrappers, but the python SDK 
        # manages background threads for uploading traces, so calling it here is generally non-blocking.
        trace = self.langfuse.trace(
            name=trace_name,
            input=input_data,
            output=output_data,
        )
        
        # We can add a span to represent the specific evaluation duration/cost
        start_time = time.time() - (duration_ms / 1000.0)
        
        # The Langfuse SDK handles date times, we can just pass generation or span data
        trace.span(
            name=f"{trace_name}_execution",
            input=input_data,
            output=output_data,
            start_time=start_time,
            end_time=time.time()
        )
        
        # Ensure flush if we're in a serverless environment, but typically the background thread handles it
        # self.langfuse.flush()
