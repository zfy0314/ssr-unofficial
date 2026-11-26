import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ssr_mars.paths import resolve_paths, same_existing_path


class PortablePathsTests(unittest.TestCase):
    def test_retriever_interpreter_keeps_virtual_environment_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            binary = root/'system-python'
            binary.write_text('fixture')
            interpreter = root/'retriever/.venv/bin/python'
            interpreter.parent.mkdir(parents=True)
            interpreter.symlink_to(binary)
            config = resolve_paths({'retriever_python': 'retriever/.venv/bin/python'}, root)
            self.assertEqual(config['retriever_python'], str(interpreter))
            self.assertNotEqual(config['retriever_python'], str(binary))

    def test_paths_follow_checkout_not_cwd(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            config = {'root': 'ignored', 'actor_model': 'assets/model',
                      'manifest': 'config/train-manifest.json'}
            for checkout in (base/'first', base/'moved'):
                result = resolve_paths(config, checkout)
                self.assertEqual(result['actor_model'], str(checkout/'assets/model'))
                self.assertEqual(result['root'], str(checkout))
            self.assertEqual(config['root'], 'ignored')

    def test_external_assets_and_unset_variables(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(os.environ, SSR_TEST_MODELS=directory):
                result = resolve_paths({'aux_model': '${SSR_TEST_MODELS}/aux'})
                self.assertEqual(result['aux_model'], str(Path(directory).resolve()/'aux'))
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(ValueError):
                    resolve_paths({'aux_model': '${SSR_TEST_MODELS}/aux'})


class ResumePathTests(unittest.TestCase):
    def test_relocated_asset_alias_and_different_asset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root/'data-model'
            target.mkdir()
            old = root/'scratch-model'
            old.symlink_to(target, target_is_directory=True)
            other = root/'other-model'
            other.mkdir()
            self.assertTrue(same_existing_path(str(old), str(target)))
            self.assertFalse(same_existing_path(str(old), str(other)))
            old.unlink()
            old.symlink_to(root/'missing', target_is_directory=True)
            self.assertFalse(same_existing_path(str(old), str(root/'missing')))
            self.assertFalse(same_existing_path(None, str(target)))
