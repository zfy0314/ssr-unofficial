"""Group-scoped passage retrieval and independently sampled text summaries."""
import asyncio
import copy
import threading
import time
from .dedup import SingleFlight
from .runtime import rpc, serve, event


class RetrievalCache(SingleFlight):
    def __init__(self):
        super().__init__()

    def retrieve(self, key, work):
        try:
            return copy.deepcopy(self.run(key, work))
        except BaseException:
            # In-flight callers share the failure; a later retry may recover.
            with self.lock:
                future = self.entries.get(key)
                if future is not None and future.done() and future.exception() is not None:
                    self.entries.pop(key, None)
            raise


def search_handler(config, run, summarize, retrieve=None):
    from ssr_native_summary import format_all_content
    cache = RetrievalCache()
    retrieve = retrieve or (lambda query: rpc(run, 'retriever',
                            {'op': 'search', 'query': query, 'topk': config['topk']}))

    def handle(request):
        if request['op'] == 'stats':
            return dict(cache.stats)
        if request['op'] == 'clear':
            with cache.lock:
                if any(not f.done() for f in cache.entries.values()):
                    raise RuntimeError('Cannot clear in-flight retrievals')
                cache.entries.clear()
            return {'status': 'cleared'}
        if request['op'] != 'search':
            raise ValueError('Unsupported search operation')
        query, scope = request['query'], request['scope']
        if not scope or not query.strip():
            raise ValueError('Query and group scope are required')
        key = (scope, query, config['wiki'], config['e5_model'], config['topk'],
               config['retriever_dtype'], config['retriever_max_length'])
        passages = cache.retrieve(key, lambda: retrieve(query))
        if not passages:
            return f'No search results found for query: {query}'

        async def pipeline():
            async def document_summary(doc):
                if not doc.get('content'):
                    return None
                value = await summarize(query, doc['content'])
                return value if value and not value.startswith('summary error') else None

            results = await asyncio.gather(*[document_summary(doc) for doc in passages],
                                           return_exceptions=True)
            summaries = [None if isinstance(value, BaseException) else value for value in results]
            combined = format_all_content(None, query, passages, summaries)
            try:
                final = await summarize(query, combined)
            except Exception:
                final = None
            if not final or final.startswith('summary error'):
                raise RuntimeError(f'Error: Failed to generate final summary for query: {query}')
            return f'Final summary generated for query: {query}\n{final}'

        # Every caller runs this pipeline, including callers that share passages.
        return asyncio.run(pipeline())
    return handle


def summary_client(config):
    from openai import OpenAI
    return OpenAI(base_url=config['summary_url']+'/v1', api_key='EMPTY',
                  timeout=config['summary_timeout'])


def summary_generator(config, client):
    from ssr_native_summary import LLMGenerator
    gate = threading.BoundedSemaphore(config['summary_concurrency'])

    class Generator(LLMGenerator):
        def __init__(self):
            pass

        async def generate(self, messages, model, **kwargs):
            def request():
                with gate:
                    for attempt in range(config['summary_attempts']):
                        try:
                            value = client.chat.completions.create(
                                model='Qwen3-32B', messages=messages,
                                temperature=config['summary_temperature'], top_p=config['summary_top_p'],
                                max_tokens=config['summary_max_tokens'],
                                extra_body={'top_k': config['summary_top_k'],
                                            'chat_template_kwargs': {'enable_thinking': False}})
                            text = value.choices[0].message.content
                            event('summary_response', prompt_tokens=value.usage.prompt_tokens if value.usage else 0,
                                  output_tokens=value.usage.completion_tokens if value.usage else 0,
                                  finish_reason=value.choices[0].finish_reason)
                            return text
                        except Exception:
                            if attempt+1 < config['summary_attempts']:
                                time.sleep(1)
                    return ''
            return await asyncio.to_thread(request)

    return Generator()


def search_main(config, run):
    client = summary_client(config)
    generator = summary_generator(config, client)
    async def summarize(query, content):
        return await generator.generate_summary(query, content, 'Qwen3-32B',
            prompt_type='mmsearch_r1', content_limit=config['summary_content_limit'], enable_thinking=False)
    try:
        serve(run, 'search', search_handler(config, run, summarize), workers=32)
    finally:
        client.close()
