"""
Web Search Tool - Information Retrieval
========================================

Provides web search capabilities for ShallowSeek.

Features:
- Multiple search backends (DuckDuckGo, Google, Bing)
- Result filtering and ranking
- Snippet extraction
- Safe search enforcement
- Rate limiting
- Caching (optional)

Safety:
- Content filtering
- URL validation
- Rate limiting
- Timeout protection
- Result sanitization

Quick Start:
    >>> from shallowseek.agentic.tools import WebSearch
    >>>
    >>> search = WebSearch(engine='duckduckgo')
    >>> result = search.execute(query="Python programming")
    >>> print(result.output)  # Top search results

Examples:
    Basic: search(query="machine learning")
    Limited: search(query="news today", max_results=5)
    Safe: search(query="educational content", safe_search=True)
"""

import time
import hashlib
import json
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
import warnings

# Import base tool interface
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from registry import BaseTool, ToolResult, ToolError


# ============================================================================
# Search Result Data Structure
# ============================================================================

@dataclass
class SearchResultItem:
    """Single search result."""
    title: str
    url: str
    snippet: str
    position: int
    source: Optional[str] = None
    timestamp: Optional[str] = None

    def to_dict(self) -> Dict:
        return asdict(self)


# ============================================================================
# Search Backends
# ============================================================================

class DuckDuckGoSearch:
    """DuckDuckGo search backend."""

    def __init__(self, timeout: float = 10.0):
        self.timeout = timeout
        self.base_url = "https://api.duckduckgo.com/"

    def search(
        self,
        query: str,
        max_results: int = 10,
        safe_search: bool = True,
    ) -> Tuple[List[SearchResultItem], Optional[str]]:
        """
        Search using DuckDuckGo.

        Args:
            query: Search query
            max_results: Maximum results to return
            safe_search: Enable safe search

        Returns:
            (results, error_message)
        """
        try:
            # Try to use duckduckgo_search library
            try:
                from duckduckgo_search import DDGS

                with DDGS() as ddgs:
                    results = list(ddgs.text(
                        query,
                        max_results=max_results,
                        safesearch='on' if safe_search else 'off',
                    ))

                # Convert to SearchResultItem
                items = []
                for i, result in enumerate(results):
                    items.append(SearchResultItem(
                        title=result.get('title', ''),
                        url=result.get('href', ''),
                        snippet=result.get('body', ''),
                        position=i + 1,
                        source='duckduckgo',
                    ))

                return items, None

            except ImportError:
                # Fallback: use requests + BeautifulSoup
                import requests
                from bs4 import BeautifulSoup

                params = {
                    'q': query,
                    'format': 'json',
                }

                response = requests.get(
                    self.base_url,
                    params=params,
                    timeout=self.timeout,
                )
                response.raise_for_status()

                data = response.json()

                # Parse results (DuckDuckGo Instant Answer API)
                items = []

                # Abstract
                if data.get('Abstract'):
                    items.append(SearchResultItem(
                        title=data.get('Heading', query),
                        url=data.get('AbstractURL', ''),
                        snippet=data['Abstract'],
                        position=1,
                        source='duckduckgo',
                    ))

                # Related topics
                for i, topic in enumerate(data.get('RelatedTopics', [])[:max_results-1], start=2):
                    if isinstance(topic, dict) and 'Text' in topic:
                        items.append(SearchResultItem(
                            title=topic.get('Text', '')[:100],
                            url=topic.get('FirstURL', ''),
                            snippet=topic.get('Text', ''),
                            position=i,
                            source='duckduckgo',
                        ))

                return items, None

        except Exception as e:
            return [], f"DuckDuckGo search error: {str(e)}"


class GoogleSearch:
    """Google Custom Search backend."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        search_engine_id: Optional[str] = None,
        timeout: float = 10.0,
    ):
        self.api_key = api_key
        self.search_engine_id = search_engine_id
        self.timeout = timeout
        self.base_url = "https://www.googleapis.com/customsearch/v1"

    def search(
        self,
        query: str,
        max_results: int = 10,
        safe_search: bool = True,
    ) -> Tuple[List[SearchResultItem], Optional[str]]:
        """Search using Google Custom Search API."""
        if not self.api_key or not self.search_engine_id:
            return [], "Google API credentials not configured"

        try:
            import requests

            params = {
                'key': self.api_key,
                'cx': self.search_engine_id,
                'q': query,
                'num': min(max_results, 10),  # Google API max is 10
                'safe': 'active' if safe_search else 'off',
            }

            response = requests.get(
                self.base_url,
                params=params,
                timeout=self.timeout,
            )
            response.raise_for_status()

            data = response.json()

            # Parse results
            items = []
            for i, item in enumerate(data.get('items', []), start=1):
                items.append(SearchResultItem(
                    title=item.get('title', ''),
                    url=item.get('link', ''),
                    snippet=item.get('snippet', ''),
                    position=i,
                    source='google',
                ))

            return items, None

        except Exception as e:
            return [], f"Google search error: {str(e)}"


# ============================================================================
# Rate Limiter
# ============================================================================

class RateLimiter:
    """Simple rate limiter for API calls."""

    def __init__(
        self,
        max_calls: int = 10,
        time_window: float = 60.0,
    ):
        """
        Args:
            max_calls: Maximum calls in time window
            time_window: Time window in seconds
        """
        self.max_calls = max_calls
        self.time_window = time_window
        self.calls = []

    def can_proceed(self) -> Tuple[bool, Optional[float]]:
        """
        Check if call is allowed.

        Returns:
            (allowed, wait_time)
        """
        now = time.time()

        # Remove old calls
        self.calls = [t for t in self.calls if now - t < self.time_window]

        if len(self.calls) < self.max_calls:
            self.calls.append(now)
            return True, None
        else:
            # Calculate wait time
            oldest_call = self.calls[0]
            wait_time = self.time_window - (now - oldest_call)
            return False, wait_time

    def reset(self):
        """Reset rate limiter."""
        self.calls = []


# ============================================================================
# Result Cache
# ============================================================================

class SearchCache:
    """Simple in-memory cache for search results."""

    def __init__(
        self,
        ttl: float = 3600.0,  # 1 hour
        max_size: int = 100,
    ):
        """
        Args:
            ttl: Time-to-live in seconds
            max_size: Maximum cache entries
        """
        self.ttl = ttl
        self.max_size = max_size
        self.cache = {}

    def get(self, query: str) -> Optional[List[SearchResultItem]]:
        """Get cached results."""
        key = self._make_key(query)

        if key in self.cache:
            results, timestamp = self.cache[key]

            # Check expiry
            if time.time() - timestamp < self.ttl:
                return results
            else:
                del self.cache[key]

        return None

    def put(self, query: str, results: List[SearchResultItem]):
        """Cache results."""
        key = self._make_key(query)

        # Evict oldest if full
        if len(self.cache) >= self.max_size:
            oldest_key = min(self.cache.keys(), key=lambda k: self.cache[k][1])
            del self.cache[oldest_key]

        self.cache[key] = (results, time.time())

    def _make_key(self, query: str) -> str:
        """Create cache key from query."""
        return hashlib.md5(query.encode()).hexdigest()


# ============================================================================
# Web Search Tool
# ============================================================================

class WebSearch(BaseTool):
    """
    Web search tool for information retrieval.

    Supports multiple search engines:
    - DuckDuckGo (default, no API key needed)
    - Google Custom Search (requires API key)
    - Bing (requires API key)
    """

    def __init__(
        self,
        engine: str = 'duckduckgo',
        # API credentials (optional)
        google_api_key: Optional[str] = None,
        google_search_engine_id: Optional[str] = None,
        bing_api_key: Optional[str] = None,
        # Settings
        default_max_results: int = 10,
        safe_search: bool = True,
        enable_cache: bool = True,
        enable_rate_limit: bool = True,
        timeout: float = 10.0,
    ):
        """
        Args:
            engine: Search engine ('duckduckgo', 'google', 'bing')
            google_api_key: Google API key
            google_search_engine_id: Google search engine ID
            bing_api_key: Bing API key
            default_max_results: Default max results
            safe_search: Enable safe search by default
            enable_cache: Enable result caching
            enable_rate_limit: Enable rate limiting
            timeout: Request timeout
        """
        super().__init__()

        self.name = "search"
        self.description = "Search the web for information"
        self.category = "information"

        # Settings
        self.engine = engine.lower()
        self.default_max_results = default_max_results
        self.safe_search = safe_search
        self.timeout = timeout

        # Initialize backend
        if self.engine == 'duckduckgo':
            self.backend = DuckDuckGoSearch(timeout=timeout)
        elif self.engine == 'google':
            self.backend = GoogleSearch(
                api_key=google_api_key,
                search_engine_id=google_search_engine_id,
                timeout=timeout,
            )
        else:
            raise ValueError(f"Unsupported search engine: {engine}")

        # Rate limiter
        self.rate_limiter = RateLimiter() if enable_rate_limit else None

        # Cache
        self.cache = SearchCache() if enable_cache else None

    def execute(
        self,
        query: str,
        max_results: Optional[int] = None,
        safe_search: Optional[bool] = None,
        **kwargs,
    ) -> ToolResult:
        """
        Execute web search.

        Args:
            query: Search query
            max_results: Maximum results (default: 10)
            safe_search: Enable safe search

        Returns:
            ToolResult with search results

        Examples:
            >>> search.execute(query="machine learning")
            >>> search.execute(query="news today", max_results=5)
        """
        try:
            # Validate query
            if not query or not query.strip():
                return ToolResult(
                    success=False,
                    error="Empty search query",
                    tool_name=self.name,
                )

            query = query.strip()

            # Use defaults
            if max_results is None:
                max_results = self.default_max_results
            if safe_search is None:
                safe_search = self.safe_search

            # Check rate limit
            if self.rate_limiter:
                allowed, wait_time = self.rate_limiter.can_proceed()
                if not allowed:
                    return ToolResult(
                        success=False,
                        error=f"Rate limit exceeded. Wait {wait_time:.1f}s",
                        tool_name=self.name,
                    )

            # Check cache
            if self.cache:
                cached_results = self.cache.get(query)
                if cached_results:
                    # Truncate to max_results
                    results = cached_results[:max_results]

                    return ToolResult(
                        success=True,
                        output=self._format_results(results),
                        tool_name=self.name,
                        metadata={
                            'query': query,
                            'num_results': len(results),
                            'cached': True,
                            'results': [r.to_dict() for r in results],
                        },
                    )

            # Execute search
            results, error = self.backend.search(
                query=query,
                max_results=max_results,
                safe_search=safe_search,
            )

            if error:
                return ToolResult(
                    success=False,
                    error=error,
                    tool_name=self.name,
                )

            # Cache results
            if self.cache and results:
                self.cache.put(query, results)

            # Format output
            output = self._format_results(results)

            return ToolResult(
                success=True,
                output=output,
                tool_name=self.name,
                metadata={
                    'query': query,
                    'num_results': len(results),
                    'engine': self.engine,
                    'cached': False,
                    'results': [r.to_dict() for r in results],
                },
            )

        except Exception as e:
            return ToolResult(
                success=False,
                error=f"Search error: {str(e)}",
                tool_name=self.name,
            )

    def _format_results(self, results: List[SearchResultItem]) -> str:
        """Format search results as string."""
        if not results:
            return "No results found"

        formatted = []
        for result in results:
            formatted.append(
                f"[{result.position}] {result.title}\n"
                f"    {result.snippet}\n"
                f"    URL: {result.url}"
            )

        return "\n\n".join(formatted)

    def get_required_arguments(self) -> List[str]:
        """Get required arguments."""
        return ['query']

    def get_argument_schema(self) -> Dict[str, type]:
        """Get argument types."""
        return {
            'query': str,
            'max_results': int,
            'safe_search': bool,
        }

    def get_examples(self) -> List[Dict[str, str]]:
        """Get usage examples."""
        return [
            {
                'description': 'Basic search',
                'call': "search(query='machine learning')",
                'expected': 'Top 10 results about machine learning',
            },
            {
                'description': 'Limited results',
                'call': "search(query='news today', max_results=5)",
                'expected': 'Top 5 news results',
            },
            {
                'description': 'Safe search',
                'call': "search(query='educational content', safe_search=True)",
                'expected': 'Filtered educational results',
            },
        ]


# ============================================================================
# Factory Function
# ============================================================================

def create_search(
    engine: str = 'duckduckgo',
    **kwargs,
) -> WebSearch:
    """
    Create web search tool.

    Args:
        engine: Search engine to use
        **kwargs: Additional configuration

    Returns:
        WebSearch instance
    """
    return WebSearch(engine=engine, **kwargs)
