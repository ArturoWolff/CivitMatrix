import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from civitmatrix.client import CivitClient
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

    def complete(self, **fields):
        cm = build_cm_info(self.model, self.version, self.file, 'foo', self.root,
                           base_url=self.client.base_url)
        cm.update(ImportedAt='yesterday', User=self.user, UserTitle='Local', InferenceDefaults={'Steps': 10})
        cm.update(fields)
        self.info.write_text(json.dumps(cm))
        return cm

    def refresh(self, **kwargs):
        with patch('civitmatrix.heal_library.time.sleep'):
            return heal_library(client=self.client, out_dir=self.root, build_cm_info=build_cm_info,
                                log=lambda _: None, library_cleanup=False, refresh_sidecars=True, **kwargs)

    def test_refresh_compares_remote_fields_not_import_time_or_user_settings(self):
        before = self.complete(ModelName='Old')
        swarm = self.root / 'foo.swarm.json'
        swarm.write_bytes(b'custom')
        self.assertEqual(self.refresh().get('heal_sidecars_refreshed'), 1)
        updated = json.loads(self.info.read_text())
        self.assertEqual(updated['ModelName'], self.model['name'])
        for key in ('User', 'UserTitle', 'InferenceDefaults'):
            self.assertEqual(updated[key], before[key])
        self.assertEqual(swarm.read_bytes(), b'custom')
        with patch('civitmatrix.sm_sidecars.utc_now', return_value='tomorrow'), \
             patch('civitmatrix.sm_sidecars.write_cm_info') as save:
            self.assertEqual(self.refresh().get('heal_sidecars_fresh'), 1)
            save.assert_not_called()

    def test_refresh_rejects_ambiguous_stem_before_and_after_io(self):
        sibling = self.root / 'foo.GGUF'
        self.version['images'] = [{'url': 'https://example.test/p'}]
        for when in ('already present', 'during lookup', 'during preview'):
            with self.subTest(when=when):
                sibling.unlink(missing_ok=True)
                (self.root / 'foo.preview.gif').unlink(missing_ok=True)
                (self.root / 'foo.swarm.json').unlink(missing_ok=True)
                self.complete(ModelName='Old')
                before = self.info.read_bytes()

                def lookup(mid):
                    if when == 'during lookup':
                        sibling.write_bytes(b'other')
                    return self.model

                def preview(url, dest, **kwargs):
                    if when == 'during preview':
                        sibling.write_bytes(b'other')
                    dest.write_bytes(b'GIF89a')

                if when == 'already present':
                    sibling.write_bytes(b'other')
                self.client.get_model.side_effect = lookup
                self.client.download.side_effect = preview
                counts = self.refresh(write_swarm=True)
                self.assertEqual(sibling.read_bytes(), b'other')
                self.assertEqual(self.info.read_bytes(), before)
                self.assertNotIn('heal_sidecars_refreshed', counts)
                self.assertFalse((self.root / 'foo.swarm.json').exists())
                self.assertFalse((self.root / 'foo.preview.gif').exists())

    def test_hash_miss_does_not_attach_marker_to_newly_ambiguous_stem(self):
        self.info.write_text('{}')

        def lookup(digest):
            (self.root / 'foo.SFT').write_bytes(b'other')
            return None

        self.client.get_version_by_hash.side_effect = lookup
        self.refresh()
        self.assertEqual(self.info.read_bytes(), b'{}')

    def test_refresh_downloads_missing_preview_even_when_metadata_matches(self):
        self.complete()
        self.version['images'] = [{'url': 'https://example.test/preview'}]
        self.client.download.side_effect = lambda url, dest, **kw: dest.write_bytes(b'GIF89a')
        self.assertEqual(self.refresh().get('heal_sidecars_refreshed'), 1)
        preview = self.root / 'foo.preview.gif'
        self.assertEqual(preview.read_bytes(), b'GIF89a')
        self.assertEqual(json.loads(self.info.read_text())['ThumbnailImageUrl'], str(preview))

    def test_heal_preview_ignores_linked_legacy_partial(self):
        self.complete()
        self.version['images'] = [{'url': 'https://example.test/preview'}]
        unrelated = self.root / 'unrelated'
        unrelated.touch()
        partial = self.root / 'foo.preview.download.partial'
        partial.symlink_to(unrelated)
        real = CivitClient(self.client.base_url, '')
        self.addCleanup(real.session.close)
        self.addCleanup(real.download_session.close)
        self.client.download.side_effect = real.download
        response = MagicMock(status_code=200, headers={'Content-Length': '6'})
        response.iter_content.return_value = [b'GIF89a']
        with patch.object(real.download_session, 'get') as get:
            get.return_value.__enter__.return_value = response
            counts = self.refresh()
        self.assertEqual(unrelated.read_bytes(), b'')
        self.assertTrue(partial.is_symlink())
        self.assertEqual(counts.get('heal_sidecars_refreshed'), 1)
        self.assertEqual((self.root / 'foo.preview.gif').read_bytes(), b'GIF89a')
        dest = self.client.download.call_args.args[1]
        self.assertFalse(self.client.download.call_args.kwargs['resume'])
        self.assertEqual(dest.parent.parent, self.root)
        self.assertFalse(dest.parent.exists())

    def test_heal_preview_never_clobbers_arriving_image(self):
        self.complete()
        self.version['images'] = [{'url': 'https://example.test/preview'}]
        preview = self.root / 'foo.preview.gif'

        def arrive(url, dest, **kwargs):
            dest.write_bytes(b'GIF89a')
            preview.write_bytes(b'mine')

        self.client.download.side_effect = arrive
        self.refresh()
        self.assertEqual(preview.read_bytes(), b'mine')

    def test_refresh_updates_stale_swarm_only_when_enabled(self):
        self.complete()
        swarm = self.root / 'foo.swarm.json'
        swarm.write_text(json.dumps({'modelspec.title': 'Old'}))
        self.assertEqual(self.refresh(write_swarm=True).get('heal_sidecars_refreshed'), 1)
        self.assertEqual(json.loads(swarm.read_text())['modelspec.title'], self.model['name'])
        with patch('civitmatrix.sm_sidecars.utc_now', return_value='tomorrow'):
            self.assertEqual(self.refresh(write_swarm=True).get('heal_sidecars_fresh'), 1)

    def test_failed_model_lookup_keeps_incomplete_receipt_without_release_identity(self):
        self.client.get_model.side_effect = OSError('offline')
        for missing in ('VersionId', 'ModelId'):
            with self.subTest(missing=missing):
                cm = self.complete(ModelName='old', ModelDescription='keep me', Tags=['keep me'])
                del cm[missing]
                self.info.write_text(json.dumps(cm))
                before = self.info.read_bytes()
                counts = self.refresh(write_swarm=True)
                self.assertEqual(self.info.read_bytes(), before)
                self.assertEqual(counts.get('heal_unresolved'), 1)
                self.assertNotIn('heal_repaired', counts)
                self.assertFalse((self.root / 'foo.swarm.json').exists())

    def test_failed_model_lookup_refuses_lossy_sparse_rebuild(self):
        self.client.get_model.side_effect = OSError('offline')
        self.version.pop('baseModel')
        self.version['images'] = [{'url': 'https://example.test/preview'}]
        fields = {'VersionName': 'v1', 'VersionDescription': 'keep me',
                  'TrainedWords': ['trigger'], 'BaseModel': 'Anima', 'AuthorUsername': 'alice'}
        for key, value in fields.items():
            for missing in ('VersionId', 'ModelId', 'Hashes', 'SourceUrl'):
                with self.subTest(field=key, missing=missing):
                    (self.root / 'foo.swarm.json').unlink(missing_ok=True)
                    cm = {'ModelId': 10, 'VersionId': 20, 'Hashes': {'BLAKE3': self.digest},
                          'SourceUrl': 'https://example.test/models/10', key: value}
                    del cm[missing]
                    self.info.write_text(json.dumps(cm))
                    before = self.info.read_bytes()
                    self.client.reset_mock()
                    counts = self.refresh(write_swarm=True)
                    self.client.get_version_by_hash.assert_called_once()
                    self.client.get_model.assert_called_once_with(10)
                    self.assertEqual(self.info.read_bytes(), before, counts)
                    self.assertEqual(counts.get('heal_unresolved'), 1)
                    self.assertNotIn('heal_repaired', counts)
                    self.client.download.assert_not_called()
                    self.assertFalse((self.root / 'foo.swarm.json').exists())

    def test_failed_model_lookup_blocks_loss_before_verified_weight_publication(self):
        self.file['downloadUrl'] = 'https://example.test/weight'
        self.version['images'] = [{'url': 'https://example.test/preview'}]
        self.complete(VersionName='keep me')
        before = self.info.read_bytes()
        self.weight.write_bytes(b'damaged')
        self.client.download.side_effect = lambda url, dest, **kw: dest.write_bytes(b'fixture weight')
        self.client.get_model.side_effect = OSError('offline')
        counts = self.refresh(write_swarm=True, allow_deletions=True)
        self.client.get_model.assert_called_once_with(10)
        self.assertEqual(self.weight.read_bytes(), b'damaged', counts)
        self.assertEqual(self.info.read_bytes(), before)
        self.assertEqual(counts.get('heal_redownload_failed'), 1)
        self.assertEqual(self.client.download.call_count, 1)
        self.assertEqual(set(self.root.iterdir()), {self.weight, self.info})

    def test_failed_model_lookup_allows_category_only_and_lossless_exact_repair(self):
        self.client.get_model.side_effect = OSError('offline')
        self.info.write_text(json.dumps({'User': self.user}))
        self.assertEqual(self.refresh().get('heal_repaired'), 1)
        self.assertEqual(json.loads(self.info.read_text())['User'], self.user)

        self.version.update(name='v1', description='keep me', trainedWords=['trigger'])
        self.file['downloadUrl'] = 'https://example.test/weight'
        before = self.complete()
        self.weight.write_bytes(b'damaged')
        self.client.download.side_effect = lambda url, dest, **kw: dest.write_bytes(b'fixture weight')
        counts = self.refresh(write_swarm=True, allow_deletions=True)
        self.assertEqual(counts.get('heal_redownloaded'), 1)
        self.assertEqual(self.weight.read_bytes(), b'fixture weight')
        after = json.loads(self.info.read_text())
        for key in ('VersionName', 'VersionDescription', 'TrainedWords', 'BaseModel', 'AuthorUsername'):
            self.assertEqual(after[key], before[key])
        self.assertEqual(json.loads((self.root / 'foo.swarm.json').read_text())['modelspec.author'], 'alice')

    def test_failed_model_fetch_does_not_erase_metadata_to_add_swarm(self):
        before = self.complete(ModelDescription='keep me', Tags=['style'], Nsfw=True)
        self.client.get_model.side_effect = OSError('offline')
        self.refresh(write_swarm=True)
        after = json.loads(self.info.read_text())
        for key in ('ModelName', 'ModelDescription', 'Tags', 'Nsfw', 'AuthorUsername'):
            self.assertEqual(after[key], before[key])

    def test_refresh_cannot_reassign_model_or_changed_file(self):
        before = self.complete()
        self.client.get_model.return_value = {'id': 11, 'name': 'other model'}
        self.refresh(write_swarm=True)
        self.assertEqual(json.loads(self.info.read_text()), before)
        self.assertFalse((self.root / 'foo.swarm.json').exists())
        self.client.get_model.return_value = self.model
        self.file['id'] = 31
        self.refresh(write_swarm=True)
        self.assertEqual(json.loads(self.info.read_text()), before)

    def test_refresh_ignores_non_model_file_with_same_hash(self):
        self.complete(RemoteFileType='Model', ModelName='Old')
        before = self.info.read_bytes()
        self.file['type'] = 'Training Data'
        self.assertEqual(self.refresh().get('heal_unresolved'), 1)
        self.assertEqual(self.info.read_bytes(), before)

    def test_refresh_never_assigns_a_different_weight_format(self):
        before = self.complete(RemoteFileName=None)
        self.file['name'] = 'foo.gguf'
        counts = self.refresh()
        self.assertEqual(json.loads(self.info.read_text()), before)
        self.assertNotIn('heal_sidecars_fresh', counts)

    def test_refresh_refuses_conflicting_publisher_base_or_variant(self):
        for fields in ({'AuthorUsername': 'not-alice'}, {'BaseModel': 'Other'},
                       {'FileMetadata': {'format': 'GGUF'}}):
            with self.subTest(fields=fields):
                self.file['metadata'] = {'format': 'SafeTensor'}
                before = self.complete(**fields)
                counts = self.refresh()
                self.assertEqual(json.loads(self.info.read_text()), before)
                self.assertNotIn('heal_sidecars_fresh', counts)

    def test_unresolved_marker_does_not_overwrite_changed_sidecar(self):
        self.info.write_text('{}')

        def changed(digest):
            self.info.write_text('{"ModelId": 99}')
            return None

        self.client.get_version_by_hash.side_effect = changed
        self.refresh()
        self.assertEqual(json.loads(self.info.read_text()), {'ModelId': 99})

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

    def test_local_settings_survive_utf8_bom_without_merging_untrusted_fields(self):
        settings = {'User': self.user, 'UserTitle': 'お気に入り', 'InferenceDefaults': {'Steps': 12}}
        self.info.write_text(json.dumps({**settings, 'RemoteFileId': 77}), encoding='utf-8-sig')
        saved = write_cm_info(self.info, {'UserTitle': None, 'InferenceDefaults': None})
        self.assertEqual(saved, settings)
        self.assertEqual(json.loads(self.info.read_text()), settings)

    def test_encoding_failure_preserves_original_and_cleans_temp(self):
        self.info.write_text(json.dumps({'User': self.user}))
        before = self.info.read_bytes()
        with self.assertRaises(UnicodeEncodeError):
            write_cm_info(self.info, {'ModelName': '\ud800'})
        self.assertEqual(self.info.read_bytes(), before)
        self.assertEqual(set(self.root.iterdir()), {self.info, self.weight})

    def test_linked_sidecar_cannot_redirect_rebuild(self):
        target = self.root / 'private.json'
        target.write_bytes(b'{}')
        for link in (self.info.symlink_to, self.info.hardlink_to):
            with self.subTest(link=link):
                self.info.unlink(missing_ok=True)
                link(target)
                with self.assertRaises(OSError):
                    write_cm_info(self.info, {'ModelName': 'Fresh'})
                self.assertEqual(target.read_bytes(), b'{}')
                self.assertTrue(self.info.samefile(target))

    def test_new_and_legacy_sidecars_do_not_gain_user_defaults(self):
        for initial in (None, '{broken', '{"ModelName": "Legacy"}'):
            with self.subTest(initial=initial):
                self.info.unlink(missing_ok=True)
                if initial is not None:
                    self.info.write_text(initial)
                saved = write_cm_info(self.info, {'ModelName': 'Fresh'})
                self.assertEqual(saved, {'ModelName': 'Fresh'})
                self.assertEqual(json.loads(self.info.read_text()), saved)
