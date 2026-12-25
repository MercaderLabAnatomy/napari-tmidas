# napari_tmidas/_registry.py
"""
Registry for batch processing functions.
"""
import threading
from typing import Any


class BatchProcessingRegistry:
    """
    A registry to manage and track available processing functions with parameter support
    """

    _processing_functions = {}
    _lock = threading.RLock()  # Add thread lock

    @classmethod
    def register(
        cls,
        name: str,
        suffix: str = "_processed",
        description: str = "",
        parameters: dict[str, dict[str, Any]] | None = None,
    ):
        """
        Decorator to register processing functions

        Args:
            name: Name of the processing function
            suffix: Suffix to append to processed files
            description: Description of what the function does
            parameters: Dictionary of parameters with their metadata
                {
                    "param_name": {
                        "type": type,
                        "default": default_value,
                        "min": min_value,  # optional, for numeric types
                        "max": max_value,  # optional, for numeric types
                        "description": "Parameter description"
                    },
                    ...
                }
        """
        if parameters is None:
            parameters = {}

        def decorator(func):
            with cls._lock:  # Thread-safe registration
                cls._processing_functions[name] = {
                    "func": func,
                    "suffix": suffix,
                    "description": description,
                    "parameters": parameters,
                }
            return func

        return decorator

    @classmethod
    def get_function_info(cls, name: str) -> dict | None:
        """Thread-safe retrieval"""
        with cls._lock:
            return cls._processing_functions.get(name)

    @classmethod
    def list_functions(cls) -> list[str]:
        """Thread-safe listing, returns alphabetically sorted list"""
        with cls._lock:
            return sorted(cls._processing_functions.keys())
