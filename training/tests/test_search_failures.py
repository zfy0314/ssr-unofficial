import asyncio
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

from ssr_mars.search_service import search_handler, summary_client, summary_generator


CONFIG = dict(wiki='index', e5_model='e5', topk=3, retriever_dtype='float16',
              retriever_max_length=256, summary_url='http://localhost:31000',
              summary_timeout=300, summary_concurrency=12, summary_attempts=3,
              summary_temperature=.6, summary_top_p=.95, summary_top_k=20,
              summary_max_tokens=12288)
REQUEST = dict(op='search', query='query', scope='question')


class SearchFailureTests(unittest.TestCase):
    def test_partial_summaries_preserve_order_and_document_identity(self):
        combined = []
        async def summarize(query, content):
            if content == 'bad':
                raise TimeoutError('unavailable')
            if content == 'good':
                return 'Useful fact'
            combined.append(content)
            return 'Combined fact'
        docs = [dict(doc_id=1, title='First', content='bad'),
                dict(doc_id=2, title='Second', content='good'),
                dict(doc_id=3, title='Third', content='')]
        handler = search_handler(CONFIG, '.', summarize, lambda q: docs)
        self.assertEqual(handler(REQUEST), 'Final summary generated for query: query\nCombined fact')
        self.assertEqual(len(combined), 1)
        self.assertIn('Useful fact', combined[0])
        self.assertIn('Second', combined[0])
        self.assertNotIn('unavailable', combined[0])

    def test_all_document_failures_still_attempt_combination(self):
        calls = []
        async def summarize(query, content):
            calls.append(content)
            return 'summary error: busy' if content == 'page' else 'Final answer'
        docs = [dict(doc_id=1, title='A title', content='page')]
        handler = search_handler(CONFIG, '.', summarize, lambda q: docs)
        self.assertTrue(handler(REQUEST).endswith('Final answer'))
        self.assertEqual(len(calls), 2)
        self.assertNotIn('summary error', calls[-1])

    def test_no_results_avoids_summary(self):
        async def summarize(*args):
            self.fail('Empty retrieval must not call the summarizer')
        handler = search_handler(CONFIG, '.', summarize, lambda q: [])
        self.assertEqual(handler(REQUEST), 'No search results found for query: query')

    def test_final_summary_failure_remains_a_tool_error(self):
        async def summarize(query, content):
            return 'summary error: busy'
        handler = search_handler(CONFIG, '.', summarize,
                                 lambda q: [dict(doc_id=1, title='Title', content='page')])
        with self.assertRaisesRegex(RuntimeError, 'Failed to generate final summary'):
            handler(REQUEST)

    def test_ordinary_error_word_is_not_infrastructure_failure(self):
        async def summarize(*args):
            return 'Error correction is used in this device.'
        handler = search_handler(CONFIG, '.', summarize,
                                 lambda q: [dict(doc_id=1, title='Coding', content='page')])
        self.assertTrue(handler(REQUEST).startswith('Final summary generated'))

    def test_failed_combination_retries_through_tool_boundary(self):
        from ssr_mars.tools import RetrievalTextSearchTool
        from unittest.mock import AsyncMock
        async def summarize(query, content):
            return 'summary error: unavailable'
        handler = search_handler(CONFIG, '.', summarize,
                                 lambda q: [dict(doc_id=1, title='Title', content='page')])
        tool = RetrievalTextSearchTool.__new__(RetrievalTextSearchTool)
        tool._instance_dict = {'request': {'dedup_scope': 'question'}}
        tool._semaphore = asyncio.Semaphore(1)
        tool.max_attempts, tool.timeout = 3, 300
        def call(run, service, payload, **kwargs):
            self.assertEqual(kwargs['timeout'], 300)
            return handler(payload)
        with patch.dict('os.environ', {'SSR_RUN': '/tmp/search-test'}), \
             patch('ssr_mars.tools.rpc', side_effect=call) as rpc, \
             patch('verl.tools.text_search_tool.asyncio.sleep', new_callable=AsyncMock):
            with self.assertRaisesRegex(RuntimeError, 'failed after 3 attempts'):
                asyncio.run(tool.execute('request', {'query': 'query'}))
            self.assertEqual(rpc.call_count, 3)

    def test_client_uses_sdk_retry_default_and_300_seconds(self):
        from openai import DEFAULT_MAX_RETRIES
        client = summary_client(CONFIG)
        try:
            self.assertEqual(client.max_retries, DEFAULT_MAX_RETRIES)
            self.assertEqual(client.timeout, 300)
        finally:
            client.close()

    def test_retry_delay_and_exhaustion(self):
        client = Mock()
        client.chat.completions.create.side_effect = [TimeoutError(), TimeoutError(), TimeoutError()]
        generator = summary_generator(CONFIG, client)
        with patch('ssr_mars.search_service.time.sleep') as sleep:
            self.assertEqual(asyncio.run(generator.generate([], 'Qwen3-32B')), '')
        self.assertEqual(client.chat.completions.create.call_count, 3)
        self.assertEqual([call.args for call in sleep.call_args_list], [(1,), (1,)])

    def test_retry_recovers_and_empty_response_does_not_retry(self):
        response = SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content='Recovered'), finish_reason='stop')], usage=None)
        client = Mock()
        client.chat.completions.create.side_effect = [TimeoutError(), response]
        with patch('ssr_mars.search_service.time.sleep') as sleep, patch('ssr_mars.search_service.event'):
            self.assertEqual(asyncio.run(summary_generator(CONFIG, client).generate([], 'model')), 'Recovered')
            sleep.assert_called_once_with(1)
        client.chat.completions.create.reset_mock(side_effect=True)
        response.choices[0].message.content = ''
        client.chat.completions.create.return_value = response
        with patch('ssr_mars.search_service.event'):
            self.assertEqual(asyncio.run(summary_generator(CONFIG, client).generate([], 'model')), '')
        client.chat.completions.create.assert_called_once()


class ManifestTests(unittest.TestCase):
    def test_missing_validation_is_not_replaced(self):
        from ssr_mars.assets import check_manifest
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'val.json'
            path.write_text('{"heldout":{"root":"images","annotation":"absent.jsonl","length":1}}')
            with self.assertRaises(FileNotFoundError):
                check_manifest(path)

    def test_images_thumbnails_and_row_counts(self):
        import json
        from ssr_mars.assets import check_manifest
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root/'val.json'
            manifest.write_text(json.dumps({'heldout': dict(root='.', annotation='data.jsonl', length=1)}))
            (root/'data.jsonl').write_text(json.dumps(dict(image=['question.jpg'],
                                            image_search_thumbnail_list=['thumbnail.jpg']))+'\n')
            with self.assertRaisesRegex(FileNotFoundError, 'question.jpg'):
                check_manifest(manifest)
            (root/'question.jpg').touch()
            with self.assertRaisesRegex(FileNotFoundError, 'thumbnail.jpg'):
                check_manifest(manifest)
            (root/'thumbnail.jpg').touch()
            self.assertEqual(check_manifest(manifest), ['heldout'])
            (root/'data.jsonl').write_text('')
            with self.assertRaisesRegex(ValueError, 'expected 1 rows'):
                check_manifest(manifest)
