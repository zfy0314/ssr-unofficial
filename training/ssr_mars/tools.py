import asyncio, os
from verl.tools.text_search_tool import TextSearchTool
from .runtime import rpc

class RetrievalTextSearchTool(TextSearchTool):
    """Retrieve shared passages and request a fresh summary for this tool call."""
    async def _search(self, query, instance_id=None):
        return await asyncio.to_thread(rpc, os.environ['SSR_RUN'], 'search',
            dict(op='search', query=query, scope=self._dedup_scope(instance_id)), timeout=self.timeout)
