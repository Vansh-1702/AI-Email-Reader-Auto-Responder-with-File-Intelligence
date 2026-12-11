"""Portable vector storage and whole-app execution with NumPy imports denied."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from rag.chunking import Chunk
from rag.retriever import Retriever
from rag.store import VectorStore
from rag.vector_math import backend_name, dot, normalize, similarities

ROOT = Path(__file__).resolve().parent.parent


class VectorMathTests(unittest.TestCase):
    def setUp(self):
        self.backend = patch.dict(os.environ, {"RAG_VECTOR_BACKEND": "python"})
        self.backend.start()
        self.addCleanup(self.backend.stop)

    def test_standard_library_backend_is_default(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(backend_name(), 'python')

    def test_normalized_vectors_and_zero_vector(self):
        rows = normalize([[3, 4], [0, 0]])
        self.assertAlmostEqual(rows[0][0], 0.6)
        self.assertAlmostEqual(rows[0][1], 0.8)
        self.assertEqual(rows[1], [0, 0])
        self.assertEqual(normalize([]), [])

    def test_cosine_and_dot(self):
        self.assertEqual(dot([1, 2], [3, 4]), 11)
        self.assertEqual(similarities([[1, 0], [0, 1]], [1, 0]), [1, 0])
        self.assertEqual(similarities([], [1]), [])

    def test_dimension_mismatch_is_explicit(self):
        with self.assertRaisesRegex(ValueError, 'dimension mismatch'):
            dot([1], [1, 2])
        with self.assertRaisesRegex(ValueError, 'dimension mismatch'):
            similarities([[1, 2]], [1])

    def test_invalid_backend(self):
        with patch.dict(os.environ, {'RAG_VECTOR_BACKEND': 'unknown'}):
            with self.assertRaises(ValueError):
                normalize([[1]])

    def test_missing_optional_accelerator_has_clear_error(self):
        with patch.dict(os.environ, {'RAG_VECTOR_BACKEND': 'numpy'}), patch.dict(sys.modules, {'numpy': None}):
            with self.assertRaisesRegex(RuntimeError, 'RAG_VECTOR_BACKEND=python'):
                normalize([[1]])

    def test_equal_scores_have_stable_order(self):
        self.assertEqual(Retriever._rank([0.5, 0.5, 0], 3), [0, 1, 2])

    def test_json_vectors_roundtrip_and_removal(self):
        with tempfile.TemporaryDirectory() as folder:
            store = VectorStore(folder)
            chunks = [Chunk('1', 'a.md', '', 'A', 0), Chunk('2', 'b.md', '', 'B', 0)]
            store.add(chunks, [[1.0, 0.0], [0.0, 1.0]])
            store.save()
            self.assertTrue((Path(folder) / 'vectors.json').exists())
            loaded = VectorStore.load(folder)
            self.assertEqual(loaded.similarities([1, 0]), [1, 0])
            loaded.remove_source('a.md')
            self.assertEqual(loaded.vectors, [[0, 1]])

    def test_nonfinite_vectors_rejected(self):
        store = VectorStore('unused')
        for row in ([float('nan')], [float('inf')], [], [True]):
            with self.subTest(row=row):
                with self.assertRaises(ValueError):
                    store.add([Chunk('1', 'a.md', '', 'A', 0)], [row])

    def test_legacy_numpy_index_requires_rebuild_without_importing_it(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'meta.json').write_text('{}')
            (root / 'chunks.json').write_text('[]')
            (root / 'vectors.npy').write_bytes(b'old format')
            self.assertEqual(len(VectorStore.load(root)), 0)

    def test_cli_runs_with_numpy_imports_forbidden(self):
        script = '''
import builtins, os, runpy, sys
real_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name == 'numpy' or name.startswith('numpy.'):
        raise AssertionError('The default demo attempted to import NumPy')
    return real_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
os.environ['RAG_VECTOR_BACKEND'] = 'python'
sys.argv = ['placement_cli.py', '--offline', '--student', 'S001', '--company', 'Atlas Systems', '--draft-email', '--json']
runpy.run_path('placement_cli.py', run_name='__main__')
'''
        run = subprocess.run([sys.executable, '-c', script], cwd=ROOT, capture_output=True, text=True, timeout=45)
        self.assertEqual(run.returncode, 0, run.stderr)
        result = json.loads(run.stdout)
        self.assertEqual(result['eligibility']['outcome'], 'eligible')
        self.assertEqual(result['notice']['id'], 'ATLAS-2027-V2')
        self.assertTrue(result['email_draft'])


if __name__ == '__main__':
    unittest.main()
