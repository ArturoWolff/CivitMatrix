import inspect
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

from civitmatrix.hash_blake3 import file_blake3_hex
from civitmatrix.heal_library import _redownload_version, heal_library
from civitmatrix.index_health import index_diagnostics
from civitmatrix.indexer import load_local_index, load_local_install_identities, load_local_model_max_versions
from civitmatrix.sm_parity import check_sm_parity, import_sm_manifest
from civitmatrix.sm_sidecars import build_cm_info
from civitmatrix.version_prune import iter_model_sidecars


class WeightRepairTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.weight = self.root / 'foo.safetensors'
        self.weight.write_bytes(b'right')
        self.digest = file_blake3_hex(self.weight)
        self.weight.write_bytes(b'original')
        self.info = self.root / 'foo.cm-info.json'
        self.cm = {'ModelId': 1, 'VersionId': 2, 'RemoteFileId': 3,
                   'Hashes': {'BLAKE3': self.digest}}
        self.info.write_text(json.dumps(self.cm))
        self.file = {'id': 3, 'name': 'foo.safetensors', 'downloadUrl': 'https://example.test/3',
                     'hashes': {'BLAKE3': self.digest}}
        self.client = MagicMock(base_url='https://example.test')
        self.client.get_json.return_value = {'id': 2, 'modelId': 1, 'files': [self.file]}
        self.client.get_model.return_value = {'id': 1, 'name': 'Foo'}
        self.client.download.side_effect = lambda url, dest, **kw: dest.write_bytes(b'right')

    def redownload(self, *, authorized=True):
        result = _redownload_version(self.client, self.root, 'foo', 2, build_cm_info=build_cm_info,
                                     log=lambda _: None, dry_run=False, existing_cm=self.cm,
                                     allow_deletions=authorized)
        self.assertFalse(list(self.root.glob('*heal-new*')))
        return result

    def heal(self, *, log=lambda _: None, **kwargs):
        return heal_library(client=self.client, out_dir=self.root, build_cm_info=build_cm_info,
                            log=log, allow_deletions=True, library_cleanup=False, **kwargs)

    def test_direct_orphan_repair_reads_omitted_credit_before_publication(self):
        model = self.client.get_model.return_value
        model.update(type='LORA')
        version = self.client.get_json.return_value
        version.update(baseModel='Anima')
        self.file['metadata'] = {'format': 'SafeTensor'}
        saved = build_cm_info(dict(model, creator={'username': 'artist'}), version, self.file,
                              'foo', self.root, base_url=self.client.base_url)
        saved['User'] = {'Categories': ['mine']}
        swarm = self.root / 'foo.swarm.json'
        for explicit in (True, False):
            with self.subTest(explicit=explicit):
                self.weight.unlink()
                swarm.unlink(missing_ok=True)
                self.info.write_text(json.dumps(saved))
                kwargs: dict[str, Any] = {'existing_cm': saved} if explicit else {}
                status = _redownload_version(self.client, self.root, 'foo', 2, build_cm_info=build_cm_info,
                                             log=lambda _: None, dry_run=False, write_swarm=True, **kwargs)
                self.assertEqual(status, 'ok')
                self.assertEqual(self.weight.read_bytes(), b'right')
                current = json.loads(self.info.read_bytes())
                self.assertEqual(current['AuthorUsername'], 'artist')
                self.assertEqual(current['User'], saved['User'])
                self.assertEqual(json.loads(swarm.read_bytes())['modelspec.author'], 'artist')

    def test_direct_orphan_repair_refuses_untrusted_omitted_cm(self):
        original = Path.read_text
        for case in ('malformed', 'invalid_fields', 'unreadable', 'changed'):
            with self.subTest(case=case):
                self.weight.unlink(missing_ok=True)
                (self.root / 'foo.swarm.json').unlink(missing_ok=True)
                self.client.reset_mock()
                invalid = {'malformed': b'{', 'invalid_fields': b'{"ModelId":true}'}
                expected = invalid.get(case, json.dumps(self.cm).encode())
                self.info.write_bytes(expected)

                def read(path, *args, **kwargs):
                    if path == self.info and case == 'unreadable':
                        raise OSError('receipt unreadable')
                    value = original(path, *args, **kwargs)
                    if path == self.info and case == 'changed':
                        path.write_bytes(b'{"VersionId":99}')
                    return value

                with patch.object(Path, 'read_text', read):
                    status = _redownload_version(self.client, self.root, 'foo', 2, build_cm_info=build_cm_info,
                                                 log=lambda _: None, dry_run=False, write_swarm=True)
                self.assertEqual(status, 'failed')
                self.client.download.assert_not_called()
                self.assertEqual(set(self.root.iterdir()), {self.info})
                self.assertEqual(self.info.read_bytes(), b'{"VersionId":99}' if case == 'changed' else expected)

    def test_orphan_cm_changed_during_version_lookup_blocks_download(self):
        self.weight.unlink()
        changed = json.dumps(dict(self.cm, RemoteFileId=999)).encode()

        def lookup(url):
            self.info.write_bytes(changed)
            return self.client.get_json.return_value

        self.client.get_json.side_effect = lookup
        for explicit in (True, False):
            with self.subTest(explicit=explicit):
                self.client.reset_mock()
                self.info.write_text(json.dumps(self.cm))
                kwargs: dict[str, Any] = {'existing_cm': self.cm} if explicit else {}
                status = _redownload_version(self.client, self.root, 'foo', 2, build_cm_info=build_cm_info,
                                             log=lambda _: None, dry_run=False, write_swarm=True, **kwargs)
                self.client.get_json.assert_called_once()
                self.assertEqual(status, 'failed')
                self.assertEqual(set(self.root.iterdir()), {self.info})
                self.assertEqual(self.info.read_bytes(), changed)
                self.client.download.assert_not_called()

    def test_offline_fallback_validates_and_publishes_one_build(self):
        model = {'id': 1, 'name': 'Foo', 'type': 'LORA', 'creator': {'username': 'artist'}}
        version = self.client.get_json.return_value
        version.update(baseModel='Anima', name='v2')
        self.file['metadata'] = {'format': 'SafeTensor'}
        self.client.get_model.side_effect = OSError('offline')
        saved = build_cm_info(model, version, self.file, 'foo', self.root, base_url=self.client.base_url)
        self.info.write_text(json.dumps(saved))
        observations = []

        def observe(*args, **kwargs):
            observations.append((self.weight.read_bytes(), args[2]['hashes']['BLAKE3']))
            return build_cm_info(*args, **kwargs)

        result = _redownload_version(self.client, self.root, 'foo', 2, build_cm_info=observe,
                                     log=lambda _: None, dry_run=False, existing_cm=saved,
                                     allow_deletions=True)
        self.assertEqual(result, 'ok')
        self.assertEqual(observations, [(b'original', self.digest)])
        self.assertEqual(json.loads(self.info.read_bytes())['AuthorUsername'], 'artist')

    def test_unbuildable_selected_metadata_refused_before_replacement_or_preview(self):
        model = self.client.get_model.return_value
        model.update(type='LORA')
        version = self.client.get_json.return_value
        version.update(baseModel='Anima', images=[{'url': 'https://example.test/preview'}])
        self.client.get_version_by_hash.return_value = version
        self.file['metadata'] = {'format': 'SafeTensor'}
        original = build_cm_info(dict(model, creator={'username': 'artist'}), version, self.file,
                                 'foo', self.root, base_url=self.client.base_url)
        original.update(User={'Categories': ['mine']})
        self.info.write_text(json.dumps(original))
        model['stats'] = [1]
        for mode in ('replace', 'refresh'):
            with self.subTest(mode=mode):
                self.weight.write_bytes(b'original' if mode == 'replace' else b'right')
                before = {self.weight: self.weight.read_bytes(), self.info: self.info.read_bytes()}
                self.client.download.reset_mock()
                with patch('civitmatrix.heal_library.time.sleep'):
                    counts = self.heal(refresh_sidecars=True, write_swarm=True)
                self.assertEqual({p: p.read_bytes() for p in self.root.iterdir()}, before, counts)
                self.assertEqual(self.client.download.call_count, int(mode == 'replace'))
                self.assertIn('heal_redownload_failed' if mode == 'replace' else 'heal_unresolved', counts)

    def test_writer_does_not_depend_on_a_second_cache_lookup_for_credit(self):
        model = self.client.get_model.return_value
        model.update(type='LORA')
        version = self.client.get_json.return_value
        version.update(baseModel='Anima')
        self.file['metadata'] = {'format': 'SafeTensor'}
        self.client.get_version_by_hash.return_value = version
        original = build_cm_info(dict(model, creator={'username': 'artist'}), version, self.file,
                                 'foo', self.root, base_url=self.client.base_url)
        original.update(User={'Categories': ['mine']}, ModelName='Old')
        read = Path.read_text

        def deny_lookup(path, *args, **kwargs):
            if path == self.info:
                frames = [f.function for f in inspect.stack(context=0)]
                if 'load_cm_info' in frames and '_write_cm_and_swarm' in frames:
                    raise OSError('second cache read failed')
            return read(path, *args, **kwargs)

        for mode in ('refresh', 'replace'):
            with self.subTest(mode=mode):
                self.info.write_text(json.dumps(original))
                self.weight.write_bytes(b'right' if mode == 'refresh' else b'original')
                with patch.object(Path, 'read_text', deny_lookup), patch('civitmatrix.heal_library.time.sleep'):
                    counts = self.heal(refresh_sidecars=True, write_swarm=True)
                saved = json.loads(self.info.read_bytes())
                self.assertEqual(saved['AuthorUsername'], 'artist', counts)
                self.assertEqual(saved['User'], original['User'])
                self.assertEqual(self.weight.read_bytes(), b'right')
                self.assertEqual(json.loads((self.root / 'foo.swarm.json').read_bytes())['modelspec.author'], 'artist')
                self.assertIn('heal_sidecars_refreshed' if mode == 'refresh' else 'heal_redownloaded', counts)

    def test_orphan_credit_with_missing_format_requires_the_actual_local_digest(self):
        model = self.client.get_model.return_value
        model.update(type='LORA')
        version = self.client.get_json.return_value
        version.update(baseModel='Anima')
        self.weight.unlink()
        original = build_cm_info(dict(model, creator={'username': 'artist'}), version, self.file,
                                 'foo', self.root, base_url=self.client.base_url)
        original.update(User={'Categories': ['mine']})
        self.info.write_text(json.dumps(original))
        before = self.info.read_bytes()
        version['images'] = [{'url': 'https://example.test/preview'}]
        self.client.download.side_effect = lambda url, dest, **kw: dest.write_bytes(b'different')
        counts = self.heal(refresh_sidecars=True, write_swarm=True)
        self.assertEqual(set(self.root.iterdir()), {self.info}, counts)
        self.assertEqual(self.info.read_bytes(), before)
        self.assertEqual(self.client.download.call_count, 1)
        self.assertEqual(counts.get('heal_redownload_failed'), 1)

        version['images'] = []
        self.client.download.side_effect = lambda url, dest, **kw: dest.write_bytes(b'right')
        counts = self.heal(refresh_sidecars=True, write_swarm=True)
        self.assertEqual(counts.get('heal_redownloaded'), 1)
        self.assertEqual(self.weight.read_bytes(), b'right')
        saved = json.loads(self.info.read_bytes())
        self.assertEqual(saved['AuthorUsername'], 'artist')
        self.assertEqual(saved['User'], original['User'])
        self.assertEqual(json.loads((self.root / 'foo.swarm.json').read_bytes())['modelspec.author'], 'artist')

    def test_bad_creator_during_refresh_preserves_credit_without_aborting_heal(self):
        self.weight.write_bytes(b'right')
        cm = dict(self.cm, AuthorUsername='artist', ModelType='LORA', BaseModel='Anima',
                  RemoteFileName=self.file['name'], FileMetadata={'format': 'SafeTensor'},
                  SourceUrl='https://example.test/models/1')
        self.info.write_text(json.dumps(cm))
        self.file['metadata'] = cm['FileMetadata']
        self.client.get_version_by_hash.return_value = dict(self.client.get_json.return_value, baseModel='Anima')
        self.client.get_model.return_value = dict(id=1, type='LORA', creator=['artist'])
        with patch('civitmatrix.heal_library.time.sleep'):
            counts = self.heal(refresh_sidecars=True)
        self.assertEqual(counts.get('heal_unresolved'), 1)
        self.assertEqual(json.loads(self.info.read_bytes()), cm)

    def test_heal_cannot_publish_lossy_credit_or_identity(self):
        self.client.get_json.return_value.update(baseModel='Anima')
        self.client.get_version_by_hash.return_value = self.client.get_json.return_value
        for mode in ('refresh', 'repair', 'replace'):
            for omitted in ('type', 'format', 'none'):
                with self.subTest(mode=mode, omitted=omitted):
                    self.weight.write_bytes(b'original' if mode == 'replace' else b'right')
                    cm = dict(self.cm, AuthorUsername='artist', ModelType='LORA', BaseModel='Anima',
                              RemoteFileName=self.file['name'], FileMetadata={'format': 'SafeTensor'},
                              User={'Categories': ['mine']})
                    if mode == 'refresh':
                        cm.update(SourceUrl='https://example.test/models/1')
                    self.info.write_text(json.dumps(cm))
                    model = {'id': 1, 'name': 'Foo'}
                    if omitted != 'type':
                        model.update(type='LORA')
                    self.client.get_model.return_value = model
                    self.file['metadata'] = {} if omitted == 'format' else cm['FileMetadata']
                    self.client.get_json.return_value['images'] = (
                        [] if omitted == 'none' else [{'url': 'https://example.test/preview'}])
                    before = {p: p.read_bytes() for p in self.root.iterdir()}
                    self.client.download.reset_mock()
                    with patch('civitmatrix.heal_library.time.sleep'):
                        counts = self.heal(refresh_sidecars=True, write_swarm=omitted != 'none')
                    if omitted == 'none':
                        self.assertEqual(self.weight.read_bytes(), b'right', counts)
                        after = json.loads(self.info.read_bytes())
                        for key in ('AuthorUsername', 'ModelType', 'User'):
                            self.assertEqual(after[key], cm[key])
                        self.assertEqual(after['FileMetadata']['format'], 'SafeTensor')
                        self.assertIn({'refresh': 'heal_sidecars_refreshed', 'repair': 'heal_repaired',
                                       'replace': 'heal_redownloaded'}[mode], counts)
                    else:
                        self.assertEqual({p: p.read_bytes() for p in self.root.iterdir()}, before, counts)
                        self.assertIn('heal_redownload_failed' if mode == 'replace' else 'heal_unresolved', counts)
                        self.assertTrue(all(c.args[0] == self.file['downloadUrl']
                                            for c in self.client.download.call_args_list))

    def test_heal_rejects_foreign_or_mislabeled_files_even_with_sparse_cm(self):
        version = self.client.get_json.return_value
        self.client.get_version_by_hash.return_value = version
        for action in ('replace', 'refresh'):
            for extra in ({'modelId': 999}, {'modelVersionId': 999}, {'format': 'GGUF'},
                          {'metadata': {'format': 'PickleTensor'}}, {}):
                with self.subTest(action=action, extra=extra), patch('time.sleep'):
                    self.client.download.reset_mock()
                    version['files'] = [{**self.file, **extra}]
                    self.weight.write_bytes(b'right' if action == 'refresh' else b'original')
                    self.info.write_text(json.dumps(dict(self.cm, SourceUrl='https://example.test/models/1')))
                    before = self.weight.read_bytes(), self.info.read_bytes()
                    counts = self.heal(refresh_sidecars=True)
                    if extra:
                        self.client.download.assert_not_called()
                        self.assertEqual((self.weight.read_bytes(), self.info.read_bytes()), before, counts)
                    else:
                        self.assertIn('heal_redownloaded' if action == 'replace' else 'heal_sidecars_refreshed', counts)

    def test_public_heal_preserves_known_variant_before_download_or_refresh(self):
        self.client.get_version_by_hash.return_value = self.client.get_json.return_value
        for action in ('replace', 'refresh'):
            for variant in ('Q8', None, 'Q4', 'enrich'):
                with self.subTest(action=action, variant=variant):
                    self.client.download.reset_mock()
                    self.weight.write_bytes(b'right' if action == 'refresh' else b'original')
                    old = {'format': 'SafeTensor', 'fp': None, 'size': None, 'isRequired': False}
                    if variant != 'enrich':
                        old['quantization'] = 'Q4'
                    self.file['metadata'] = {'format': 'SafeTensor'}
                    if variant:
                        self.file['metadata']['quantization'] = 'Q4' if variant == 'enrich' else variant
                    cm = dict(self.cm, FileMetadata=old, RemoteFileName=self.file['name'],
                              User={'Categories': ['mine']}, SourceUrl='https://example.test/models/1')
                    self.info.write_text(json.dumps(cm))
                    before = self.weight.read_bytes(), self.info.read_bytes()
                    with patch('civitmatrix.heal_library.time.sleep'):
                        counts = self.heal(refresh_sidecars=True)
                    if variant in ('Q8', None):
                        self.client.download.assert_not_called()
                        self.assertEqual((self.weight.read_bytes(), self.info.read_bytes()), before, counts)
                        self.assertNotIn('heal_sidecars_refreshed', counts)
                        self.assertNotIn('heal_redownloaded', counts)
                    else:
                        self.assertEqual(self.weight.read_bytes(), b'right', counts)
                        after = json.loads(self.info.read_bytes())
                        self.assertEqual(after['FileMetadata']['quantization'], 'Q4')
                        self.assertEqual(after['User'], cm['User'])
                        self.assertIn('heal_redownloaded' if action == 'replace' else 'heal_sidecars_refreshed', counts)

    def test_verified_exact_repair_requires_authorization(self):
        self.assertEqual(self.redownload(authorized=False), 'replacement_requires_authorization')
        self.assertEqual(self.weight.read_bytes(), b'original')
        self.assertEqual(self.redownload(), 'ok')
        self.assertEqual(self.weight.read_bytes(), b'right')

    def test_bad_local_digest_is_neither_install_credit_nor_repair_authority(self):
        for digest in ('not-a-hash', 'A' * 63, 'A' * 65, 'g' * 64, self.digest + ' '):
            with self.subTest(digest=digest):
                self.weight.write_bytes(b'original')
                self.info.write_text(json.dumps({**self.cm, 'Hashes': {'BLAKE3': digest},
                                                 'SourceUrl': 'https://example.test'}))
                before = self.info.read_bytes()
                index = load_local_index(self.root)
                counts = self.heal(refresh_sidecars=True)
                self.assertEqual((index, self.weight.read_bytes()), ((set(), set(), {'foo'}), b'original'))
                self.assertEqual(self.info.read_bytes(), before)
                self.assertNotIn('heal_redownloaded', counts)
                self.client.download.assert_not_called()
        self.info.write_text(json.dumps({**self.cm, 'Hashes': {'BLAKE3': self.digest.lower()}}))
        self.assertEqual(load_local_index(self.root), ({self.digest}, {2}, {'foo'}))

    def test_missing_hash_never_verifies_a_replacement(self):
        self.file['hashes'] = {}
        self.assertEqual(self.redownload(), 'failed')
        self.assertEqual(self.weight.read_bytes(), b'original')

    def test_verifier_exception_cleans_staging(self):
        with patch('civitmatrix.heal_library.verify_weight_blake3', side_effect=OSError('read')):
            self.assertEqual(self.redownload(), 'failed')
        self.assertEqual(self.weight.read_bytes(), b'original')

    def test_same_stem_siblings_are_not_replacement_candidates(self):
        sibling = self.root / 'foo.gguf'
        sibling.write_bytes(b'sibling')
        self.assertEqual(self.redownload(), 'failed')
        self.assertEqual(sibling.read_bytes(), b'sibling')
        self.assertEqual(self.weight.read_bytes(), b'original')

    def test_different_format_is_not_the_damaged_weight(self):
        self.file['name'] = 'foo.gguf'
        self.assertEqual(self.redownload(), 'failed')
        self.assertEqual(self.weight.read_bytes(), b'original')
        self.assertFalse((self.root / 'foo.gguf').exists())

    def test_repair_requires_model_file_type_even_with_matching_ids_and_name(self):
        for recorded, remote in (({'RemoteFileType': 'Model'}, 'Training Data'),
                                 ({'FileType': 'Training Data'}, 'Model'),
                                 ({'RemoteFileType': 'Training Data'}, None),
                                 ({}, 'Training Data')):
            with self.subTest(recorded=recorded, remote=remote):
                self.weight.write_bytes(b'original')
                self.info.write_text(json.dumps({**self.cm, **recorded, 'RemoteFileName': self.file['name']}))
                before = self.info.read_bytes()
                self.file['type'] = remote
                self.client.download.reset_mock()
                counts = self.heal(refresh_sidecars=True)
                self.assertEqual(self.weight.read_bytes(), b'original')
                self.assertEqual(self.info.read_bytes(), before)
                self.assertNotIn('heal_redownloaded', counts)
                self.client.download.assert_not_called()

    def test_duplicate_remote_matches_are_ambiguous(self):
        self.client.get_json.return_value['files'].append(dict(self.file))
        self.assertEqual(self.redownload(), 'failed')
        self.assertEqual(self.weight.read_bytes(), b'original')

    def test_linked_weight_is_not_replaced(self):
        alias = self.root / 'alias'
        alias.hardlink_to(self.weight)
        self.assertEqual(self.redownload(), 'failed')
        self.assertTrue(alias.samefile(self.weight))
        self.weight.unlink()
        self.weight.symlink_to(alias)
        self.assertEqual(self.redownload(), 'failed')
        self.assertTrue(self.weight.is_symlink())

    def test_orphan_target_arriving_during_download_is_not_overwritten(self):
        self.weight.unlink()

        def download(url, dest, **kwargs):
            dest.write_bytes(b'right')
            self.weight.write_bytes(b'arrived')

        self.client.download.side_effect = download
        self.assertEqual(self.redownload(authorized=False), 'failed')
        self.assertEqual(self.weight.read_bytes(), b'arrived')

    def test_orphan_create_is_exclusive_even_after_final_recheck(self):
        self.weight.unlink()
        link = Path.hardlink_to

        def arrive(path, target):
            path.write_bytes(b'arrived')
            link(path, target)

        with patch.object(Path, 'hardlink_to', arrive):
            self.assertEqual(self.redownload(authorized=False), 'failed')
        self.assertEqual(self.weight.read_bytes(), b'arrived')

    def test_hash_error_and_skipped_are_not_mismatch_receipts(self):
        self.weight.unlink()
        for verdict in (('skipped', None, 'flag'), ('fail', None, 'hash_error:denied')):
            with self.subTest(verdict=verdict), patch('civitmatrix.heal_library.verify_weight_blake3',
                                                      return_value=verdict):
                self.assertEqual(self.redownload(authorized=False), 'failed')
                self.assertFalse(self.weight.exists())
                self.assertEqual(json.loads(self.info.read_text()), self.cm)

    def test_recheck_both_files_after_hash_and_model_lookup(self):
        for target in ('weight', 'stage', 'info'):
            with self.subTest(target=target):
                self.weight.write_bytes(b'original')
                self.info.write_text(json.dumps(self.cm))

                def mutate(mid):
                    stage = self.client.download.call_args.args[1]
                    path = {'weight': self.weight, 'stage': stage, 'info': self.info}[target]
                    path.write_bytes(b'changed')
                    return {'id': 1}

                self.client.get_model.side_effect = mutate
                self.assertEqual(self.redownload(), 'failed')
                self.assertEqual(self.weight.read_bytes(), b'changed' if target == 'weight' else b'original')

    def test_empty_weight_survives_failed_repair_and_mismatch(self):
        self.weight.write_bytes(b'')
        self.client.download.side_effect = PermissionError('gated')
        self.heal()
        self.assertEqual(self.weight.read_bytes(), b'')
        self.client.download.side_effect = lambda url, dest, **kw: dest.write_bytes(b'wrong')
        self.assertEqual(self.redownload(), 'failed')
        self.assertEqual(self.weight.read_bytes(), b'')
        self.weight.unlink()
        self.assertEqual(self.redownload(authorized=False), 'hash_mismatch_kept')
        self.assertTrue(json.loads(self.info.read_text())['CivitMatrix']['hashMismatchKept'])

    def test_preview_lookup_cannot_overwrite_a_new_bundle_receipt(self):
        self.client.get_json.return_value['images'] = [{'url': 'https://example.test/p'}]

        def download(url, dest, **kwargs):
            if url == self.file['downloadUrl']:
                dest.write_bytes(b'right')
            else:
                self.info.write_bytes(b'{"VersionId": 777}')
                dest.write_bytes(b'GIF89a')

        self.client.download.side_effect = download
        self.assertEqual(self.redownload(), 'failed')
        self.assertEqual(self.weight.read_bytes(), b'right')
        self.assertEqual(self.info.read_bytes(), b'{"VersionId": 777}')

    def test_version_404_does_not_mark_changed_bundle_or_raise_on_failed_save(self):
        def gone(url):
            self.info.write_text('{}')
            raise FileNotFoundError('HTTP 404')

        self.client.get_json.side_effect = gone
        self.assertEqual(self.redownload(), 'failed')
        self.assertEqual(self.info.read_bytes(), b'{}')
        self.info.write_text(json.dumps(self.cm))
        self.client.get_json.side_effect = FileNotFoundError('HTTP 404')
        with patch('civitmatrix.sm_sidecars.write_cm_info', side_effect=OSError('full')):
            self.assertEqual(self.redownload(), 'failed')

    def test_only_a_real_mismatch_can_get_the_orphan_marker(self):
        self.weight.unlink()
        self.file['hashes'] = {'BLAKE3': ['not a digest']}
        self.assertEqual(self.redownload(authorized=False), 'failed')
        self.assertFalse(self.weight.exists())
        self.assertEqual(json.loads(self.info.read_text()), self.cm)

    def test_stat_failure_is_not_an_empty_weight(self):
        stat = Path.stat

        def fail_weight(path, **kwargs):
            if path == self.weight:
                raise PermissionError('denied')
            return stat(path, **kwargs)

        with patch.object(Path, 'stat', fail_weight):
            counts = self.heal()
        self.assertEqual(self.weight.read_bytes(), b'original')
        self.assertNotIn('heal_bad_weight', counts)
        self.client.download.assert_not_called()

    def test_authorized_purge_removes_only_orphan_companions(self):
        self.weight.unlink()
        preview = self.root / 'foo.preview.gif'
        preview.write_bytes(b'GIF89a')
        partial = self.root / 'foo.safetensors.partial'
        partial.write_bytes(b'partial')
        self.assertEqual(self.heal(purge_orphans=True).get('heal_purged_orphan'), 1)
        self.assertEqual(list(self.root.iterdir()), [partial])

    def test_purge_does_not_remove_arriving_weight_or_its_metadata(self):
        self.weight.unlink()

        def arrive(message):
            if 'purge orphan' in message:
                self.weight.write_bytes(b'arrived')

        counts = self.heal(log=arrive, purge_orphans=True)
        self.assertEqual(self.weight.read_bytes(), b'arrived')
        self.assertTrue(self.info.exists())
        self.assertNotIn('heal_purged_orphan', counts)


class LocalMetadataTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        weight = self.root / 'z.safetensors'
        weight.write_bytes(b'healthy')
        self.digest = file_blake3_hex(weight)
        self.good = {'ModelId': 1, 'VersionId': 2, 'RemoteFileId': 3, 'Source': 0,
                     'SourceUrl': 'https://example.test', 'Hashes': {'BLAKE3': self.digest},
                     'RemoteFileName': 'foo.safetensors', 'AuthorUsername': 'A', 'BaseModel': 'B',
                     'ModelType': 'LORA', 'FileMetadata': {'format': 'SafeTensor'}}
        (self.root / 'z.cm-info.json').write_text(json.dumps(self.good), encoding='utf-8-sig')
        self.info = self.root / 'a.cm-info.json'
        self.weight = self.root / 'a.safetensors'
        self.weight.write_bytes(b'bad')
        self.info.write_text(json.dumps({**self.good, 'Hashes': 'invalid', 'VersionId': 99}))

    def test_hash_shape_does_not_abort_diagnostics_index_or_parity(self):
        diag = index_diagnostics(self.root)
        self.assertEqual(diag['missingBlake3'], ['a'])
        self.assertEqual(diag['versions'], 1)
        self.assertEqual(load_local_index(self.root), ({self.digest}, {2}, {'a', 'z'}))
        self.assertEqual(load_local_model_max_versions(self.root), {1: 2})
        report = check_sm_parity(self.root)
        self.assertEqual([issue.stem for issue in report.missing_fields], ['a'])
        identities = load_local_install_identities(self.root)
        self.assertEqual(len(identities), 1)
        self.assertEqual(len(identities.source_records), 1)

    def test_malformed_input_preserved_and_healthy_neighbor_processed(self):
        client = MagicMock(base_url='https://example.test')
        invalid = [b'\xff', b'{broken', b'[]', self.info.read_bytes()]
        invalid.extend(json.dumps({**self.good, **fields}).encode() for fields in (
            {'VersionId': True}, {'VersionId': 2.5}, {'ModelId': []}, {'ModelId': -1},
            {'RemoteFileId': '3.0'}, {'VersionId': float('inf')}, {'Hashes': {'BLAKE3': [1]}},
            {'Hashes': {'BLAKE3': ' '}}, {'CivitMatrix': 'bad'}, {'FileMetadata': ['bad']},
            {'FileMetadata': {'fp': []}}, {'RemoteFileType': {}}, {'RemoteFileName': ''},
        ))
        for raw in invalid:
            with self.subTest(raw=raw[:65]):
                self.info.write_bytes(raw)
                counts = heal_library(client=client, out_dir=self.root, build_cm_info=build_cm_info,
                                      log=lambda _: None, allow_deletions=True, purge_orphans=True)
                self.assertEqual(counts.get('heal_ok'), 1)
                self.assertEqual(self.info.read_bytes(), raw)
                self.assertEqual(self.weight.read_bytes(), b'bad')
                self.assertEqual(load_local_index(self.root), ({self.digest}, {2}, {'a', 'z'}))
                self.assertEqual(load_local_model_max_versions(self.root, by_base=True), {(1, 'B'): 2})
                self.assertEqual([p.name for p, _ in iter_model_sidecars(self.root)], ['z.cm-info.json'])
                self.assertEqual(import_sm_manifest(self.root, self.root / 'out', dry_run=True)['skippedIncomplete'], 1)
        self.assertFalse(client.method_calls)

    def test_corrupt_or_user_only_orphan_is_not_purge_authority(self):
        self.weight.unlink()
        for raw in (b'{bad', b'{"VersionId":false}', b'{"User":{"Categories":["Mine"]}}'):
            with self.subTest(raw=raw):
                self.info.write_bytes(raw)
                heal_library(client=MagicMock(), out_dir=self.root, build_cm_info=build_cm_info,
                             log=lambda _: None, allow_deletions=True, purge_orphans=True)
                self.assertEqual(self.info.read_bytes(), raw)

    def test_boolean_id_cannot_authorize_automatic_duplicate_deletion(self):
        self.weight.write_bytes(b'healthy')
        self.info.write_text(json.dumps({**self.good, 'ModelId': True}))
        (self.root / 'z.cm-info.json').write_text(json.dumps(self.good))
        heal_library(client=MagicMock(), out_dir=self.root, build_cm_info=build_cm_info, log=lambda _: None)
        self.assertEqual(len(list(self.root.glob('*.safetensors'))), 2)

    def test_manifest_skips_unencodable_row_then_imports_healthy_neighbor(self):
        manifest = self.root / 'manifest.jsonl'
        self.info.write_text(json.dumps({**self.good, 'ModelName': '\ud800'}))
        before = self.info.read_bytes()
        for dry_run in (True, False):
            with self.subTest(dry_run=dry_run):
                counts = import_sm_manifest(self.root, manifest, dry_run=dry_run)
                self.assertEqual(counts, {'scanned': 2, 'skippedIncomplete': 1,
                                          'skippedDup': 0, 'appended': 1})
                self.assertEqual(self.info.read_bytes(), before)
                if dry_run:
                    self.assertFalse(manifest.exists())
                else:
                    self.assertEqual(json.loads(manifest.read_bytes())['localStem'], 'z')

    def test_manifest_destination_io_failure_is_not_a_bad_input(self):
        with self.assertRaises(OSError):
            import_sm_manifest(self.root, self.root)

    def test_manifest_skips_bad_rows_and_malformed_tags(self):
        manifest = self.root / 'manifest.jsonl'
        manifest.write_bytes(b'[]\n\xff\n')
        self.info.write_text(json.dumps({**self.good, 'VersionId': 5, 'Tags': [123]}))
        counts = import_sm_manifest(self.root, manifest)
        self.assertEqual(counts['appended'], 1)
        self.assertEqual(json.loads(manifest.read_bytes().splitlines()[-1])['localStem'], 'z')
