import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from civitmatrix.hash_blake3 import file_blake3_hex
from civitmatrix.heal_library import heal_library, _mark_remote_unavailable, _mark_hash_mismatch_kept
from civitmatrix.sm_sidecars import build_cm_info, write_cm_info


class UserMetadataTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.weight = self.root / 'foo.safetensors'
        self.weight.write_bytes(b'fixture weight')
        self.digest = file_blake3_hex(self.weight)
        self.info = self.root / 'foo.cm-info.json'
        self.user = {'Categories': ['Characters', 'お気に入り'], 'ExcludeFromMetadataSearch': False,
                     'FutureSetting': {'nested': [None, False, 0]}}
        self.model = {'id': 10, 'name': 'Fresh remote name', 'type': 'LORA', 'creator': {'username': 'alice'}}
        self.file = {'id': 30, 'name': 'foo.safetensors', 'hashes': {'BLAKE3': self.digest}}
        self.version = {'id': 20, 'modelId': 10, 'baseModel': 'Anima', 'files': [self.file]}
        self.client = MagicMock(base_url='https://example.test')
        self.client.get_version_by_hash.return_value = self.version
        self.client.get_json.return_value = self.version
        self.client.get_model.return_value = self.model

    def test_category_only_sidecar_survives_public_heal(self):
        self.info.write_text(json.dumps({'User': self.user}))
        with patch('civitmatrix.heal_library.time.sleep'):
            heal_library(client=self.client, out_dir=self.root, build_cm_info=build_cm_info,
                         log=lambda _: None, library_cleanup=False)
        actual = json.loads(self.info.read_text())
        self.assertEqual(actual['ModelName'], self.model['name'])
        self.assertEqual(actual['ModelId'], 10)
        self.assertEqual(actual['User'], self.user)

    def test_fallback_rebuilds_preserve_user_block(self):
        for marker, extra in [(_mark_remote_unavailable, {'reason': 'download_404'}),
                              (_mark_hash_mismatch_kept, {'local_blake3': self.digest,
                                                         'published_blake3': 'A' * 64})]:
            with self.subTest(marker=marker.__name__):
                self.user['ExcludeFromMetadataSearch'] = True
                old = {'User': self.user}
                self.info.write_text(json.dumps(old))
                marker(self.root, 'foo', old, model=self.model, version=self.version,
                       file_info=self.file, build_cm_info=build_cm_info, base_url=self.client.base_url,
                       dry_run=False, write_swarm=True, log=lambda _: None, **extra)
                actual = json.loads(self.info.read_text())
                self.assertEqual(actual['ModelName'], self.model['name'])
                self.assertEqual(actual['User'], self.user)
                self.assertNotIn('User', json.loads((self.root / 'foo.swarm.json').read_text()))

    def test_save_uses_latest_user_block_not_stale_payload(self):
        stale = {'ModelName': 'Fresh', 'User': self.user}
        latest = {'Categories': [], 'ExcludeFromMetadataSearch': True, 'FutureSetting': {}}
        self.info.write_text(json.dumps({'User': latest}))
        saved = write_cm_info(self.info, stale)
        self.assertEqual(saved['User'], latest)
        self.assertEqual(json.loads(self.info.read_text()), saved)
        self.assertEqual(stale['User'], self.user)
        self.info.write_text('{}')
        self.assertNotIn('User', write_cm_info(self.info, stale))

    def test_new_and_legacy_sidecars_do_not_gain_user_defaults(self):
        for initial in (None, '{broken', '{"ModelName": "Legacy"}'):
            with self.subTest(initial=initial):
                self.info.unlink(missing_ok=True)
                if initial is not None:
                    self.info.write_text(initial)
                saved = write_cm_info(self.info, {'ModelName': 'Fresh'})
                self.assertEqual(saved, {'ModelName': 'Fresh'})
                self.assertEqual(json.loads(self.info.read_text()), saved)
