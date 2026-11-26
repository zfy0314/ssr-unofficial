"""Dataset-backed image search preserves model-visible results without network access."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from PIL import Image

from verl.tools.image_search_tool import ImageSearchTool
from verl.tools.schemas import OpenAIFunctionToolSchema


class ImageSearchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        schema = OpenAIFunctionToolSchema.model_validate({
            'type': 'function',
            'function': {'name': 'image_search_tool', 'description': 'Search cached images'},
        })
        self.tool = ImageSearchTool({'use_image_search_summary': True}, schema)

    async def test_cached_results_preserve_titles_images_and_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'thumbnail.png'
            Image.new('RGB', (64, 64), 'red').save(path)
            instance, _ = await self.tool.create(create_kwargs={
                'image_search_title_list': ['A result'],
                'image_search_thumbnail_list': [str(path)],
                'image_search_summary': 'A summary.',
            })
            with patch('socket.socket.connect', side_effect=AssertionError('Unexpected network access')):
                response, reward, info = await self.tool.execute(instance, {})
            content = response.interleaved_content
            self.assertEqual([item['type'] for item in content], ['text', 'text', 'image', 'text'])
            self.assertEqual(content[0]['text'], 'Reverse Image Search Results:')
            self.assertEqual(content[1]['text'], '\n\nTitle 1: A result\nThumbnail 1: ')
            self.assertEqual(content[2]['image'].getpixel((0, 0)), (255, 0, 0))
            self.assertEqual(content[3]['text'], '\n\nSummary of search results: A summary.')
            self.assertEqual(reward, 0.)
            self.assertEqual(info, {'success': True, 'num_results': 1})
            await self.tool.release(instance)
            self.assertNotIn(instance, self.tool._instance_dict)

    async def test_missing_cache_returns_empty_result_without_network_access(self):
        instance, _ = await self.tool.create(images=[Image.new('RGB', (64, 64))])
        with patch('socket.socket.connect', side_effect=AssertionError('Unexpected network access')):
            response, reward, info = await self.tool.execute(instance, {})
        self.assertEqual(response.text, 'No matching images were found.')
        self.assertIsNone(response.interleaved_content)
        self.assertEqual(reward, 0.)
        self.assertEqual(info, {'success': True, 'num_results': 0})
