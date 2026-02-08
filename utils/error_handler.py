"""
Error handling and logging utilities for LabelMate.

Provides robust error handling, graceful degradation, and comprehensive logging
for all LabelMate operations.

Author: LabelMate Contributors
Version: 1.0
"""

import logging
import sys
import os
from functools import wraps
from typing import Optional, Callable, Any
from datetime import datetime
import traceback


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('labelmate.log'),
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)


class LabelMateError(Exception):
    """Base exception class for LabelMate errors."""
    pass


class APIError(LabelMateError):
    """Exception raised for API-related errors."""
    pass


class ValidationError(LabelMateError):
    """Exception raised for data validation errors."""
    pass


class ProcessingError(LabelMateError):
    """Exception raised during data processing."""
    pass


def handle_errors(retry_count: int = 3, backoff: float = 1.0):
    """
    Decorator for automatic error handling and retry logic.
    
    Args:
        retry_count: Number of times to retry on failure
        backoff: Backoff multiplier for retry delays
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            import time
            
            last_exception = None
            for attempt in range(retry_count):
                try:
                    return func(*args, **kwargs)
                except APIError as e:
                    last_exception = e
                    if attempt < retry_count - 1:
                        wait_time = backoff ** attempt
                        logger.warning(
                            f"API Error in {func.__name__} (attempt {attempt + 1}): {str(e)}. "
                            f"Retrying in {wait_time}s..."
                        )
                        time.sleep(wait_time)
                    else:
                        logger.error(f"API Error in {func.__name__} after {retry_count} attempts: {str(e)}")
                except (ValidationError, ProcessingError) as e:
                    logger.error(f"Error in {func.__name__}: {str(e)}")
                    raise
                except Exception as e:
                    logger.error(f"Unexpected error in {func.__name__}: {str(e)}\n{traceback.format_exc()}")
                    raise LabelMateError(f"Unexpected error: {str(e)}")
            
            if last_exception:
                raise last_exception
        
        return wrapper
    return decorator


def validate_input(validator: Callable[[Any], bool], error_msg: str):
    """
    Decorator for input validation.
    
    Args:
        validator: Function that returns True if input is valid
        error_msg: Error message to raise on validation failure
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(data: Any, *args: Any, **kwargs: Any) -> Any:
            if not validator(data):
                logger.error(f"Validation error in {func.__name__}: {error_msg}")
                raise ValidationError(error_msg)
            return func(data, *args, **kwargs)
        
        return wrapper
    return decorator


def log_performance(func: Callable) -> Callable:
    """Decorator to log function execution time and performance metrics."""
    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        import time
        start_time = time.time()
        start_memory = 0  # Can be enhanced with psutil
        
        try:
            result = func(*args, **kwargs)
            elapsed_time = time.time() - start_time
            logger.info(
                f"{func.__name__} completed in {elapsed_time:.2f}s"
            )
            return result
        except Exception as e:
            elapsed_time = time.time() - start_time
            logger.error(
                f"{func.__name__} failed after {elapsed_time:.2f}s: {str(e)}"
            )
            raise
    
    return wrapper


def safe_api_call(api_func: Callable, *args: Any, **kwargs: Any) -> Optional[Any]:
    """
    Safely execute an API call with error handling.
    
    Returns None on failure instead of raising exception.
    """
    try:
        return api_func(*args, **kwargs)
    except ConnectionError:
        logger.error("Connection error during API call")
        return None
    except TimeoutError:
        logger.error("API call timeout")
        return None
    except Exception as e:
        logger.error(f"API call failed: {str(e)}")
        return None


def log_execution(func: Callable) -> Callable:
    """Decorator to log function start, completion, and errors."""
    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        func_name = func.__name__
        logger.info(f"Starting execution of {func_name}")
        
        try:
            result = func(*args, **kwargs)
            logger.info(f"Successfully completed {func_name}")
            return result
        except Exception as e:
            logger.error(f"Error in {func_name}: {str(e)}\n{traceback.format_exc()}")
            raise
    
    return wrapper
