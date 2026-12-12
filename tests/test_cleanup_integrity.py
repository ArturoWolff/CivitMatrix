"""Synthetic payloads on disk; real hashing, sidecar writes and cleanup."""
import hashlib
import inspect
import json
import os
from pathlib import Path
import tempfile
from typing import Any
import unittest
from unittest.mock import MagicMock, patch

from blake3 import blake3

from civitmatrix.categorize import apply_categorize, plan_categorize
from civitmatrix.download_one import process_one
from civitmatrix.hash_blake3 import file_blake3_hex
from civitmatrix.heal_library import _preserve_accepted_payload, _redownload_version
from civitmatrix.indexer import cm_install_identity, file_binding, load_local_index
from civitmatrix.library_cleanup import cleanup_working_library
from civitmatrix.release_policy import classify_supersession
from civitmatrix.sm_sidecars import build_cm_info, preserve_cached_publisher
from civitmatrix.version_prune import _verified_identity


class CleanupIntegrity(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.client = MagicMock(base_url='https://fixture.test')
        self.model = {'id': 7, 'name': 'Forest', 'type': 'LORA', 'creator': {'username': 'artist'}}

    def install(self, stem, version, **fields) -> dict[str, Any]:
        weight = self.root / f'{stem}.safetensors'
        weight.parent.mkdir(parents=True, exist_ok=True)
        weight.write_bytes(f'payload {version}'.encode())
        data = dict(ModelId=7, ModelName='Forest', ModelType='LORA', AuthorUsername='artist',
                    VersionId=version, VersionName=f'v{version}', BaseModel='Anima',
                    RemoteFileName='forest.safetensors', RemoteFileId=100 + version,
                    FileMetadata={'format': 'SafeTensor'}, Hashes={'BLAKE3': file_blake3_hex(weight)})
        data.update(fields)
        weight.with_suffix('.cm-info.json').write_text(json.dumps(data))
        return data

    def snapshot(self):
        return {p: p.read_bytes() for p in self.root.rglob('*') if p.is_file()}

    def download(self, *, body=b'payload 2', **file_fields):
        file = {'name': 'forest.safetensors', 'id': 102, 'metadata': {'format': 'SafeTensor'},
                'hashes': {'BLAKE3': blake3(body).hexdigest()},
                'downloadUrl': 'https://fixture.test/file', **file_fields}
        version = {'id': 2, 'modelId': 7, 'baseModel': 'Anima', 'name': 'v2', 'files': [file]}
        self.client.download.side_effect = lambda url, dest, **kw: dest.write_bytes(body)
        return process_one(self.client, {**self.model, 'modelVersions': [version]}, self.root,
                           *load_local_index(self.root), MagicMock(), base_model='Anima',
                           match_base_version=True, dry_run=False)

    def test_late_unclassified_sidecar_vetoes_deletion(self):
        for case in ('invalid_digest', 'partial', 'valid', 'stable_unrelated'):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                self.root = Path(tmp)
                self.install('old', 1, SourceUrl='https://a.test/models/7')
                self.install('new', 2)
                info = self.root / 'copy.cm-info.json'
                if case in ('partial', 'stable_unrelated'):
                    info.write_bytes(b'{broken')
                events = []
                complete = b''
                read = Path.read_text

                def inject(path):
                    nonlocal complete
                    if not events:
                        events.append('hash')
                        if case != 'stable_unrelated':
                            self.install('copy', 2, SourceUrl='https://b.test/models/7',
                                         VersionDescription='not a replacement')
                            if case == 'invalid_digest':
                                data = json.loads(info.read_bytes())
                                data['Hashes']['BLAKE3'] = 'DEAD'
                                info.write_text(json.dumps(data))
                            elif case == 'partial':
                                complete = info.read_bytes()
                                info.write_bytes(complete[:20])
                    return file_blake3_hex(path)

                def finish_write(path, *args, **kwargs):
                    text = read(path, *args, **kwargs)
                    if path == info and case == 'partial' and events == ['hash']:
                        info.write_bytes(complete)
                        events.append('finished')
                    return text

                with (patch('civitmatrix.version_prune.file_blake3_hex', inject),
                      patch.object(Path, 'read_text', finish_write)):
                    cleanup_working_library(self.root)
                self.assertEqual(events, ['hash', 'finished'] if case == 'partial' else ['hash'])
                self.assertTrue((self.root / 'new.safetensors').exists())
                for suffix in ('.safetensors', '.cm-info.json'):
                    self.assertEqual((self.root / f'old{suffix}').exists(), case != 'stable_unrelated')
                if case == 'partial':
                    self.assertEqual(json.loads(info.read_bytes())['VersionDescription'], 'not a replacement')

    def test_clone_cannot_bypass_another_receipts_contradictory_size(self):
        hashes = {'BLAKE3': blake3(b'advertised').hexdigest()}
        file = {'id': 102, 'name': 'forest.safetensors', 'metadata': {'format': 'SafeTensor'}}
        self.client.get_version_by_hash.return_value = dict(id=2, modelId=7, baseModel='Anima', files=[file])
        validator = {'etag': '"data"', 'size': len(b'payload 2')}
        with patch('civitmatrix.download_one._remote_validator', return_value=validator):
            self.assertEqual(self.download(hashes=hashes), 'ok')
        self.install('old', 1)
        self.install('longer', 2)
        info = self.root / 'forest.cm-info.json'
        saved = json.loads(info.read_bytes())
        (self.root / 'longer.cm-info.json').write_bytes(info.read_bytes())
        saved['CivitMatrixAcceptance']['remoteValidator']['size'] = 101
        info.write_text(json.dumps(saved))
        before = self.snapshot()
        cleanup_working_library(self.root)
        self.assertEqual(self.snapshot(), before)

    def test_categorize_preflights_every_link_and_unwinds_around_foreign_names(self):
        for suffix in ('.safetensors', '.cm-info.json', '.swarm.json', '.preview.png'):
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as tmp:
                self.root = Path(tmp)
                self.install('forest', 1)
                (self.root / 'forest.preview.png').write_bytes(b'image')
                (self.root / 'forest.swarm.json').write_bytes(b'{}')
                plan = plan_categorize(self.root)
                before = self.snapshot()
                original_inodes = {path: path.stat().st_ino for path in before}
                target = self.root / 'uncategorized' / f'forest{suffix}'
                foreign = self.root / 'other'
                foreign.write_bytes(b'foreign')
                foreign_inode = foreign.stat().st_ino
                link = Path.hardlink_to
                unlink = Path.unlink
                removed = []

                def replace(path, source):
                    link(path, source)
                    if path == target:
                        foreign.replace(target)

                def observe(path, *args, **kwargs):
                    if path in before:
                        removed.append(path)
                    return unlink(path, *args, **kwargs)

                with patch.object(Path, 'hardlink_to', replace), patch.object(Path, 'unlink', observe):
                    counts = apply_categorize(self.root, plan, dry_run=False)
                self.assertEqual((counts['moved'], counts['files'], counts['errors']), (0, 0, 1))
                self.assertEqual(removed, [])
                self.assertEqual(self.snapshot(), {**before, target: b'foreign'})
                for p, ino in {**original_inodes, target: foreign_inode}.items():
                    self.assertEqual((p.stat().st_ino, p.stat().st_nlink), (ino, 1))
                self.assertEqual(counts['recovery_incomplete'], 0)

    def test_failed_variant_rebuild_cannot_reaccept_cached_orphan_receipt(self):
        hashes = {'BLAKE3': blake3(b'advertised').hexdigest()}
        meta = {'format': 'SafeTensor'}
        file = {'id': 102, 'name': 'forest.safetensors', 'metadata': meta, 'hashes': hashes,
                'downloadUrl': 'https://fixture.test/file'}
        version = dict(id=2, modelId=7, baseModel='Anima', name='v2', files=[file])
        self.client.get_version_by_hash.return_value = version
        self.client.get_json.return_value = version
        self.assertEqual(self.download(hashes=hashes), 'ok')
        info = self.root / 'forest.cm-info.json'
        saved = json.loads(info.read_bytes())
        self.assertIn('CivitMatrixAcceptance', saved)
        (self.root / 'forest.safetensors').unlink()
        self.install('old', 1)
        before = self.snapshot()
        file['metadata'] = dict(meta, quantization='Q8')
        self.client.get_model.return_value = dict(self.model, stats=[1])
        status = _redownload_version(self.client, self.root, 'forest', 2, build_cm_info=build_cm_info,
                                     log=lambda _: None, dry_run=False, existing_cm=saved, write_swarm=True)
        cleanup_working_library(self.root)
        self.assertEqual(before, self.snapshot(), status)
        self.assertEqual(status, 'failed')

        self.client.get_model.return_value = self.model
        status = _redownload_version(self.client, self.root, 'forest', 2, build_cm_info=build_cm_info,
                                     log=lambda _: None, dry_run=False, existing_cm=saved)
        self.assertEqual(status, 'hash_mismatch_kept')
        current = json.loads(info.read_bytes())
        self.assertEqual(current['FileMetadata']['quantization'], 'Q8')
        self.assertNotIn('CivitMatrixAcceptance', current)
        self.assertTrue(current['CivitMatrix']['hashMismatchKept'])
        self.assertEqual(cleanup_working_library(self.root), [])
        self.assertTrue((self.root / 'old.safetensors').exists())

    def test_invalid_validator_size_cannot_justify_direct_hit_or_cached_credit(self):
        hashes = {'BLAKE3': blake3(b'advertised').hexdigest()}
        file = {'id': 102, 'name': 'forest.safetensors', 'metadata': {'format': 'SafeTensor'}, 'hashes': hashes}
        self.client.get_version_by_hash.return_value = dict(id=2, modelId=7, baseModel='Anima', files=[file])
        validator = {'etag': '"data"', 'size': len(b'payload 2')}
        for mode in ('direct', 'credit', 'retry'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                self.root = Path(tmp)
                with patch('civitmatrix.download_one._remote_validator', return_value=validator):
                    self.assertEqual(self.download(hashes=hashes), 'ok')
                info = self.root / 'forest.cm-info.json'
                data = json.loads(info.read_bytes())
                bad = dict(validator, size=101)
                data['CivitMatrixAcceptance']['remoteValidator'] = bad
                info.write_text(json.dumps(data))
                self.client.download.reset_mock()
                with patch('civitmatrix.download_one._remote_validator', return_value=bad):
                    if mode == 'credit':
                        self.model.pop('creator')
                        try:
                            self.assertEqual(self.download(body=b'x' * 101), 'ok')
                        finally:
                            self.model['creator'] = {'username': 'artist'}
                        new = next(p for p in self.root.glob('*.cm-info.json') if p != info)
                        self.assertIsNone(json.loads(new.read_bytes())['AuthorUsername'])
                    elif mode == 'direct':
                        self.assertEqual(self.download(), 'ok')
                    else:
                        self.assertEqual(self.download(hashes=hashes), 'ok')
                        self.assertEqual(len(list(self.root.glob('*.safetensors'))), 1)
                        self.assertNotIn('remoteValidator', json.loads(info.read_bytes())['CivitMatrixAcceptance'])
                self.client.download.assert_called_once()

    def test_receipt_validator_must_match_the_local_weight_size(self):
        hashes = {'BLAKE3': blake3(b'advertised').hexdigest()}
        file = {'id': 102, 'name': 'forest.safetensors', 'metadata': {'format': 'SafeTensor'}, 'hashes': hashes}
        self.client.get_version_by_hash.return_value = dict(id=2, modelId=7, baseModel='Anima', files=[file])
        validator = {'etag': '"data"', 'size': len(b'payload 2')}
        for mode in ('reuse', 'cleanup', 'carry'):
            for altered in (False, True):
                with self.subTest(mode=mode, altered=altered), tempfile.TemporaryDirectory() as tmp:
                    self.root = Path(tmp)
                    with patch('civitmatrix.download_one._remote_validator', return_value=validator):
                        self.assertEqual(self.download(hashes=hashes), 'ok')
                    info = self.root / 'forest.cm-info.json'
                    saved = json.loads(info.read_bytes())
                    receipt = saved['CivitMatrixAcceptance']
                    self.assertEqual(receipt['remoteValidator'], validator)
                    if altered:
                        receipt['remoteValidator']['size'] = 101
                        info.write_text(json.dumps(saved))
                    if mode == 'carry':
                        selected = dict(saved, Hashes=hashes)
                        del selected['CivitMatrixAcceptance']
                        carried = _preserve_accepted_payload(self.root, 'forest', selected, file)
                        self.assertEqual('CivitMatrixAcceptance' in carried, not altered)
                    elif mode == 'cleanup':
                        self.install('old', 1)
                        cleanup_working_library(self.root)
                        self.assertEqual((self.root / 'old.safetensors').exists(), altered)
                    else:
                        self.client.download.reset_mock()
                        with patch('civitmatrix.download_one._remote_validator', return_value=validator):
                            if not altered:
                                self.assertEqual(self.download(hashes=hashes), 'skip_hash')
                                self.client.download.assert_not_called()
                        with patch('civitmatrix.download_one._remote_validator', return_value=dict(validator, size=101)):
                            self.assertEqual(self.download(hashes=hashes, body=b'x' * 101), 'ok')
                        self.client.download.assert_called_once()
                        self.assertIn(b'x' * 101, self.snapshot().values())

    def test_incomplete_final_directory_walk_cannot_authorize_deletion(self):
        for mode in ('startup', 'skip'):
            for kind in ('revision', 'duplicate'):
                with self.subTest(mode=mode, kind=kind), tempfile.TemporaryDirectory() as tmp:
                    self.root = Path(tmp)
                    self.install('a', 2)
                    self.install('longer', 1 if kind == 'revision' else 2)
                    sub = self.root / 'sub'
                    sub.mkdir()
                    scan = os.scandir
                    events = []

                    def inject(path):
                        if not events and (kind == 'revision' or any(
                                f.function == 'collapse_stem_collisions' for f in inspect.stack(context=0))):
                            self.install('sub/copy', 2, VersionDescription='not a replacement')
                            events.append('added')
                        return file_blake3_hex(path)

                    def fail_once(path):
                        if path == sub and events == ['added']:
                            events.append('denied')
                            raise OSError('subtree unavailable')
                        return scan(path)

                    with patch('os.scandir', fail_once), patch('civitmatrix.version_prune.file_blake3_hex', inject):
                        if mode == 'startup':
                            cleanup_working_library(self.root)
                        else:
                            self.assertEqual(self.download(), 'skip_hash')
                    self.assertEqual(events, ['added', 'denied'])
                    self.assertEqual(len(self.snapshot()), 6)
                    events.pop()
                    with patch('os.scandir', fail_once):
                        self.assertEqual(load_local_index(self.root)[2], {'a', 'longer', 'copy'})

    def test_unread_census_row_never_hides_origin_or_warning(self):
        for mode in ('startup', 'skip'):
            for kind in ('origin', 'revision', 'duplicate', 'persistent', 'malformed'):
                with self.subTest(mode=mode, kind=kind), tempfile.TemporaryDirectory() as tmp:
                    self.root = Path(tmp)
                    self.install('a', 2)
                    self.install('longer', 2 if kind == 'duplicate' else 1,
                                 SourceUrl='https://a.test/models/7' if kind == 'origin' else None)
                    fields = ({'SourceUrl': 'https://b.test/models/7'} if kind == 'origin'
                              else {'VersionDescription': 'not a replacement'})
                    self.install('sub/copy', 2, **fields)
                    target = self.root / 'sub/copy.cm-info.json'
                    if kind == 'malformed':
                        target.write_bytes(b'{broken')
                    before = self.snapshot()
                    original = Path.read_text
                    failed = []

                    def read(path, *args, **kwargs):
                        if path == target and kind != 'malformed' and (
                                kind == 'persistent' or not failed and any(
                                    f.function == ('collapse_stem_collisions' if kind == 'duplicate' and mode == 'skip'
                                                   else 'iter_model_sidecars') for f in inspect.stack(context=0))):
                            failed.append(path)
                            raise OSError('cannot read publication')
                        return original(path, *args, **kwargs)

                    with patch.object(Path, 'read_text', read):
                        if mode == 'startup':
                            cleanup_working_library(self.root)
                        else:
                            self.assertEqual(self.download(), 'skip_hash')
                    if kind == 'malformed':
                        self.assertFalse((self.root / 'longer.safetensors').exists())
                        self.assertEqual(target.read_bytes(), b'{broken')
                    else:
                        self.assertTrue(failed)
                        self.assertEqual(self.snapshot(), before)

    def test_downloaded_variant_cannot_prune_other_release(self):
        variants: list[dict[str, Any]] = [
            {'type': 'VAE'}, {'metadata': {'format': 'SafeTensor', 'quantization': 'Q4'}},
            {'metadata': {}}, {'metadata': {'fp': 'fp16'}}]
        for fields in variants:
            with self.subTest(fields=fields), tempfile.TemporaryDirectory() as tmp:
                self.root = Path(tmp)
                self.install('old', 1)
                self.assertEqual(self.download(**fields), 'ok')
                cleanup_working_library(self.root)
                self.assertTrue((self.root / 'old.safetensors').exists())
                saved = json.loads((self.root / 'forest.cm-info.json').read_bytes())
                self.assertEqual(saved.get('RemoteFileType'), fields.get('type'))
                for key, value in fields.get('metadata', {}).items():
                    self.assertEqual(saved['FileMetadata'][key], value)
                if 'metadata' in fields and 'format' not in fields['metadata']:
                    self.assertIsNone(cm_install_identity(saved))

    def test_download_without_model_type_never_invents_prune_authority(self):
        self.install('old', 1)
        del self.model['type']
        self.assertEqual(self.download(), 'ok')
        self.assertTrue((self.root / 'old.safetensors').exists())
        self.assertIsNone(cm_install_identity(json.loads((self.root / 'forest.cm-info.json').read_bytes())))

    def test_same_digest_different_variant_neither_skips_nor_discards_download(self):
        meta = {'format': 'SafeTensor', 'quantization': 'Q4'}
        for fields in ({'FileType': 'VAE'}, {'RemoteFileType': 'VAE'},
                       {'FileMetadata': {**meta, 'quantization': 'Q8'}},
                       {'SourceUrl': 'https://other.test/models/7'}):
            with self.subTest(fields=fields), tempfile.TemporaryDirectory() as tmp:
                self.root = Path(tmp)
                self.install('old', 2, **{'FileMetadata': meta, **fields})
                before = self.snapshot()
                self.assertEqual(self.download(metadata=meta), 'ok')
                self.assertEqual(len(list(self.root.glob('*.safetensors'))), 2)
                self.assertEqual(self.download(metadata=meta, type='Model'), 'skip_hash')
                for path, content in before.items():
                    self.assertEqual(path.read_bytes(), content)

    def test_recover_publisher_only_from_matching_variant(self):
        self.install('old', 2)
        del self.model['creator']
        self.assertEqual(self.download(metadata={'format': 'SafeTensor', 'quantization': 'Q4'}), 'ok')
        current = json.loads((self.root / 'forest.cm-info.json').read_bytes())
        self.assertIsNone(current['AuthorUsername'])

    def test_heal_can_keep_display_credit_without_inventing_file_format(self):
        old = self.install('old', 1, FileMetadata={'fp': None, 'size': None})
        new = {**old, 'AuthorUsername': None}
        restored = preserve_cached_publisher(new, [old])
        self.assertEqual(restored['AuthorUsername'], 'artist')
        self.assertIsNone(cm_install_identity(restored))
        for changed in ({'Hashes': {}}, {'Hashes': {'BLAKE3': blake3(b'new').hexdigest()}},
                        {'FileMetadata': {'format': 'SafeTensor'}}, {'RemoteFileId': 55}):
            self.assertIsNone(preserve_cached_publisher({**new, **changed}, [old])['AuthorUsername'])

    def test_optional_model_defaults_are_not_new_variants(self):
        self.install('old', 2)
        self.assertEqual(self.download(type='Model', metadata={'format': 'SafeTensor', 'fp': None,
                                                              'size': None, 'isRequired': False}), 'skip_hash')
        self.client.download.assert_not_called()
        self.install('copy', 2, FileMetadata={'format': 'SafeTensor', 'fp': None, 'size': None})
        self.assertEqual([r['kind'] for r in cleanup_working_library(self.root)], ['duplicate'])

    def test_stale_lookup_checks_file_parent_and_both_formats_before_pruning(self):
        advertised = {'BLAKE3': blake3(b'advertised').hexdigest()}
        for multi in (False, True):
            for extra in ({'modelId': 999}, {'modelVersionId': 999}, {'format': 'GGUF'},
                          {'metadata': {'format': 'PickleTensor'}}, {}):
                with self.subTest(multi=multi, extra=extra), tempfile.TemporaryDirectory() as tmp:
                    self.root = Path(tmp)
                    self.install('old', 1)
                    before = self.snapshot()
                    file = {'id': 102, 'name': 'forest.safetensors', 'metadata': {'format': 'SafeTensor'},
                            'hashes': {'BLAKE3': blake3(b'payload 2').hexdigest()}, **extra}
                    files = [file, dict(file, id=103)] if multi else [file]
                    self.client.get_version_by_hash.return_value = dict(id=2, modelId=7, baseModel='Anima', files=files)
                    status = self.download(hashes=advertised)
                    if extra:
                        self.assertEqual(status, 'verify_fail')
                        self.assertEqual(self.snapshot(), before)
                    else:
                        self.assertEqual(status, 'ok')
                        self.assertFalse((self.root / 'old.safetensors').exists())
                        self.assertIn('CivitMatrixAcceptance', json.loads((self.root / 'forest.cm-info.json').read_bytes()))

    def test_stale_lookup_and_receipt_must_bind_variant(self):
        meta = {'format': 'SafeTensor', 'quantization': 'Q4'}
        hashes = {'BLAKE3': blake3(b'advertised').hexdigest()}
        file = {'id': 102, 'name': 'forest.safetensors', 'metadata': meta}
        lookup = {'id': 2, 'modelId': 7, 'baseModel': 'Anima'}
        for other in ({**file, 'type': 'VAE'}, {**file, 'metadata': {**meta, 'quantization': 'Q8'}}):
            with self.subTest(other=other), tempfile.TemporaryDirectory() as tmp:
                self.root = Path(tmp)
                self.client.get_version_by_hash.return_value = {**lookup, 'files': [other]}
                self.assertEqual(self.download(hashes=hashes, metadata=meta), 'verify_fail')
                self.assertEqual(self.snapshot(), {})

        with tempfile.TemporaryDirectory() as tmp:
            self.root = Path(tmp)
            self.client.get_version_by_hash.return_value = {**lookup, 'files': [file]}
            self.assertEqual(self.download(hashes=hashes, metadata=meta), 'ok')
            self.assertEqual(self.download(hashes=hashes, metadata=meta), 'skip_hash')
            info = self.root / 'forest.cm-info.json'
            saved = json.loads(info.read_bytes())
            self.assertEqual(len(saved['CivitMatrixAcceptance']['identity']), 11)
            saved['FileMetadata']['quantization'] = 'Q8'
            info.write_text(json.dumps(saved))
            self.assertEqual(self.download(hashes=hashes, metadata=saved['FileMetadata']), 'verify_fail')

    def test_short_advertisement_never_earns_a_stale_receipt(self):
        self.client.get_version_by_hash.return_value = {
            'id': 2, 'modelId': 7, 'baseModel': 'Anima',
            'files': [{'id': 102, 'name': 'forest.safetensors', 'metadata': {'format': 'SafeTensor'}}]}
        self.assertEqual(self.download(hashes={'BLAKE3': 'AB'}), 'verify_fail')
        self.assertEqual(self.snapshot(), {})

    def test_anonymous_dual_hash_cannot_bridge_hosts(self):
        del self.model['creator']
        data = self.install('old', 2, AuthorUsername=None, Source=0, SourceUrl='https://other.test/models/7')
        hashes = {**data['Hashes'], 'SHA256': hashlib.sha256(b'payload 2').hexdigest()}
        self.assertEqual(self.download(hashes=hashes), 'ok')
        self.assertEqual(len(list(self.root.glob('*.safetensors'))), 2)

    def test_annotation_and_warning_conflicts_veto_entire_clone_group(self):
        conflicts = [{'User': {'Categories': ['Keep'], 'Future': False}}, {'UserTitle': 'Mine'},
                     {'InferenceDefaults': {'Steps': 8}}, {'VersionDescription': 'not a replacement'},
                     {'ModelDescription': 'not a replacement'}, {'SourceUrl': 'https://other.test/models/7'},
                     {'CivitMatrix': {'hashMismatchKept': True}}]
        for conflict in conflicts:
            for path in ('startup', 'skip'):
                with self.subTest(conflict=conflict, path=path), tempfile.TemporaryDirectory() as tmp:
                    self.root = Path(tmp)
                    self.install('old', 1, SourceUrl='https://fixture.test/models/7')
                    self.install('a', 2, SourceUrl='https://fixture.test/models/7')
                    self.install('longer-copy', 2, **conflict)
                    before = self.snapshot()
                    if path == 'startup':
                        cleanup_working_library(self.root)
                    else:
                        self.assertEqual(self.download(), 'skip_hash')
                    self.assertEqual(self.snapshot(), before)

    def test_supersession_cannot_discard_user_settings(self):
        for field in ('User', 'UserTitle', 'InferenceDefaults'):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmp:
                self.root = Path(tmp)
                self.install('old', 1, **{field: 'personal' if field == 'UserTitle' else {'future': 0}})
                before = self.snapshot()
                self.assertEqual(self.download(), 'ok')
                cleanup_working_library(self.root)
                self.assertTrue(before.items() <= self.snapshot().items())

    def test_new_publisher_warning_vetoes_cleanup_on_cached_hit(self):
        self.install('old', 1)
        self.install('new', 2)
        self.model['description'] = 'v2 is not a replacement for v1'
        before = self.snapshot()
        self.assertEqual(self.download(), 'skip_hash')
        self.assertEqual(before, self.snapshot())

    def test_missing_credit_does_not_hide_a_conflicting_publisher_warning(self):
        self.install('old', 1)
        self.install('new', 2)
        self.install('copy', 2, AuthorUsername=None, VersionDescription='not a replacement')
        before = self.snapshot()
        cleanup_working_library(self.root)
        self.assertEqual(before, self.snapshot())

    def test_ambiguous_cached_copy_never_discards_fresh_payload(self):
        self.install('old', 2)
        (self.root / 'old.GGUF').write_bytes(b'parallel variant')
        before = self.snapshot()
        self.assertEqual(self.download(), 'ok')
        self.assertTrue(before.items() <= self.snapshot().items())
        self.assertEqual((self.root / 'forest.safetensors').read_bytes(), b'payload 2')

    def test_flagged_payload_cannot_replace_verified_retry(self):
        self.install('old', 2, CivitMatrix={'hashMismatchKept': True})
        before = self.snapshot()
        self.client.get_version_by_hash.return_value = {
            'id': 2, 'modelId': 7, 'baseModel': 'Anima',
            'files': [{'id': 102, 'name': 'forest.safetensors', 'metadata': {'format': 'SafeTensor'}}]}
        self.assertEqual(self.download(hashes={'BLAKE3': blake3(b'advertised').hexdigest()}), 'ok')
        self.assertTrue(before.items() <= self.snapshot().items())
        self.assertEqual((self.root / 'forest.safetensors').read_bytes(), b'payload 2')

    def test_edited_variant_cannot_turn_a_stale_receipt_into_cleanup_proof(self):
        meta = {'format': 'SafeTensor', 'quantization': 'Q4'}
        self.client.get_version_by_hash.return_value = {
            'id': 2, 'modelId': 7, 'baseModel': 'Anima',
            'files': [{'id': 102, 'name': 'forest.safetensors', 'metadata': meta}]}
        self.assertEqual(self.download(hashes={'BLAKE3': blake3(b'advertised').hexdigest()}, metadata=meta), 'ok')
        info = self.root / 'forest.cm-info.json'
        saved = json.loads(info.read_bytes())
        del saved['FileMetadata']['quantization']
        info.write_text(json.dumps(saved))
        self.install('old', 1)
        before = self.snapshot()
        cleanup_working_library(self.root)
        self.assertEqual(self.snapshot(), before)

    def test_filename_numbers_and_token_boundaries_are_not_lineage(self):
        for a, b, labels in [('FluxDev1', 'FluxDev2', False), ('FluxDev1', 'FluxDev2', True),
                             ('forest_1_2', 'forest_12', True), ('forest_1.2', 'forest_12', True),
                             ('forest_1_2_v1', 'forest_12_v2', True), ('red_fox', 'redfox', True)]:
            with self.subTest(a=a, b=b, labels=labels):
                self.install('old', 1, RemoteFileName=a + '.safetensors', VersionName='v1' if labels else None)
                self.install('new', 2, RemoteFileName=b + '.safetensors', VersionName='v2' if labels else None)
                before = self.snapshot()
                self.assertEqual(cleanup_working_library(self.root), [])
                self.assertEqual(before, self.snapshot())

    def test_labeled_and_explicit_filename_revisions_still_work(self):
        for a, b, subject, labels in [
                ('forest_v1', 'forest_v2', 'Forest', False),
                ('aerilune_epoch_15', 'aerilunev2-epoch-20', 'Aerilune Style', True),
                ('monstyle', 'monstyleV2', 'Monstyle', True),
                ('chun-li', 'chunli', 'Anima Chun Li', True),
                ('Hsin Wuthering Waves', 'Hsin (Wuthering Waves)', 'Hsin', True)]:
            with self.subTest(a=a, b=b):
                old = self.install('old', 1, RemoteFileName=a + '.safetensors', ModelName=subject,
                                   VersionName='v1' if labels else None)
                new = self.install('new', 2, RemoteFileName=b + '.safetensors', ModelName=subject,
                                   VersionName='v2' if labels else None)
                self.assertTrue(classify_supersession(old, new).supersedes)
                self.assertEqual([r['kind'] for r in cleanup_working_library(self.root)], ['superseded'])

    def test_mismatch_cannot_inherit_orphan_authority_on_publication_failure(self):
        from civitmatrix.sm_sidecars import write_cm_info

        for step in ('marker', 'unlink', 'binding', 'preview', 'changed', 'final', 'ok'):
            with self.subTest(step=step), tempfile.TemporaryDirectory() as tmp:
                self.root = Path(tmp)
                self.install('old', 1)
                orphan = self.install('new', 2, User={'Categories': ['mine']})
                weight = self.root / 'new.safetensors'
                info = self.root / 'new.cm-info.json'
                weight.unlink()
                self.client.get_model.return_value = self.model
                meta = dict(orphan['FileMetadata'], quantization='Q8') if step == 'marker' else orphan['FileMetadata']
                file = dict(name='forest.safetensors', id=102, metadata=meta,
                            hashes={'BLAKE3': blake3(b'different').hexdigest()}, downloadUrl='https://fixture.test/file')
                self.client.get_json.return_value = dict(id=2, modelId=7, baseModel='Anima', name='v2', files=[file])
                self.client.download.side_effect = lambda url, dest, **kw: dest.write_bytes(b'payload 2')
                unlink = Path.unlink
                failures = []

                def remove(path, *args, **kwargs):
                    if step == 'unlink' and path.name == 'weight.heal-new' and not failures:
                        failures.append(step)
                        raise OSError('staging unlink')
                    return unlink(path, *args, **kwargs)

                def preview(*args, **kwargs):
                    if step in ('preview', 'changed'):
                        if step == 'changed':
                            weight.write_bytes(b'foreign')
                        failures.append(step)
                        raise OSError('preview')

                def bind(path):
                    if step == 'binding' and path == weight and weight.exists() and not failures:
                        failures.append(step)
                        raise OSError('cannot bind publication')
                    return file_binding(path)

                def save(*args, **kwargs):
                    if step == 'marker' or (step == 'final' and weight.exists()):
                        failures.append(step)
                        raise OSError('full')
                    return write_cm_info(*args, **kwargs)

                with (patch.object(Path, 'unlink', remove), patch('civitmatrix.heal_library._ensure_preview', preview),
                      patch('civitmatrix.heal_library.file_binding', bind),
                      patch('civitmatrix.sm_sidecars.write_cm_info', save)):
                    result = _redownload_version(self.client, self.root, 'new', 2, build_cm_info=build_cm_info,
                                                 log=lambda _: None, dry_run=False, existing_cm=orphan)
                self.assertEqual(failures, [] if step == 'ok' else [step])
                self.assertEqual(result, 'hash_mismatch_kept' if step == 'ok' else 'failed')
                self.assertEqual(cleanup_working_library(self.root), [])
                self.assertTrue((self.root / 'old.safetensors').exists())
                self.assertEqual(json.loads(info.read_bytes())['User'], orphan['User'])
                if step == 'marker':
                    self.assertFalse(weight.exists())
                if step == 'changed':
                    self.assertEqual(weight.read_bytes(), b'foreign')
                if step == 'ok':
                    self.assertTrue(json.loads(info.read_bytes())['CivitMatrix']['hashMismatchKept'])

    def test_repaired_orphan_mismatch_cannot_supersede_verified_release(self):
        self.install('old', 1)
        orphan = self.install('new', 2)
        (self.root / 'new.safetensors').unlink()
        self.client.get_model.return_value = self.model
        self.client.get_json.return_value = {
            'id': 2, 'modelId': 7, 'baseModel': 'Anima', 'name': 'v2',
            'files': [{'name': 'forest.safetensors', 'id': 102, 'metadata': orphan['FileMetadata'],
                       'hashes': orphan['Hashes'], 'downloadUrl': 'https://fixture.test/file'}]}
        self.client.download.side_effect = lambda url, dest, **kw: dest.write_bytes(b'wrong payload')
        result = _redownload_version(self.client, self.root, 'new', 2, build_cm_info=build_cm_info,
                                     log=lambda _: None, dry_run=False, existing_cm=orphan)
        self.assertEqual(result, 'hash_mismatch_kept')
        current = json.loads((self.root / 'new.cm-info.json').read_bytes())
        self.assertTrue(current['CivitMatrix']['hashMismatchKept'])
        self.assertEqual(current['Hashes']['BLAKE3'], file_blake3_hex(self.root / 'new.safetensors'))
        before = self.snapshot()
        cleanup_working_library(self.root)
        self.assertEqual(before, self.snapshot())

    def test_heal_flags_disqualify_either_partner(self):
        for flag in ('hashMismatchKept', 'hashUnresolved', 'staleRemoteMeta', 'remoteUnavailable'):
            with self.subTest(flag=flag):
                data = self.install('old', 1, CivitMatrix={flag: True})
                self.assertIsNone(_verified_identity(self.root, 'old', data))

    def test_cleanup_requires_compatible_sources(self):
        for version in (1, 2):
            for conflict in ({'Source': 1}, {'Source': False}, {'SourceUrl': 'https://other.test/models/7'},
                             {'SourceUrl': 'https://fixture.test/models/9'}, {'SourceUrl': 'broken'}):
                with self.subTest(version=version, conflict=conflict):
                    self.install('a', 1, Source=0, SourceUrl='https://fixture.test/models/7')
                    self.install('longer', version, **conflict)
                    before = self.snapshot()
                    cleanup_working_library(self.root)
                    self.assertEqual(before, self.snapshot())
        self.install('a', 1)
        self.install('longer', 2, Source=0, SourceUrl='https://fixture.test/models/7?modelVersionId=2')
        self.assertEqual([r['kind'] for r in cleanup_working_library(self.root)], ['superseded'])

    def test_hostless_clone_cannot_hide_an_explicit_origin(self):
        for mode in ('startup', 'skip', 'dry'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                self.root = Path(tmp)
                self.install('old', 1, SourceUrl='https://a.test/models/7')
                self.install('a', 2)
                self.install('longer', 2, SourceUrl='https://fixture.test/models/7')
                if mode == 'skip':
                    self.assertEqual(self.download(), 'skip_hash')
                else:
                    plan = cleanup_working_library(self.root, dry_run=mode == 'dry')
                    self.assertFalse(any(r['kind'] == 'superseded' for r in plan))
                self.assertTrue((self.root / 'old.safetensors').exists())
                self.assertTrue((self.root / 'longer.cm-info.json').exists())
        with tempfile.TemporaryDirectory() as tmp:
            self.root = Path(tmp)
            self.install('old', 1)
            self.install('a', 2)
            self.install('longer', 2, SourceUrl='https://fixture.test/models/7')
            cleanup_working_library(self.root)
            self.assertEqual(list(self.root.glob('*.safetensors')), [self.root / 'longer.safetensors'])

    def test_cleanup_binds_entire_acceptance_receipt(self):
        for change in ('fp', 'size', 'bytes', 'schema', 'bool', 'advertised', 'malformed', 'legacy'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                self.root = Path(tmp)
                meta = dict(format='SafeTensor', fp='fp16', size='full')
                self.client.get_version_by_hash.return_value = {
                    'id': 2, 'modelId': 7, 'baseModel': 'Anima',
                    'files': [{'id': 102, 'name': 'forest.safetensors', 'metadata': meta}]}
                hashes = {'BLAKE3': blake3(b'advertised').hexdigest()}
                self.assertEqual(self.download(hashes=hashes, metadata=meta), 'ok')
                info = self.root / 'forest.cm-info.json'
                saved = json.loads(info.read_bytes())
                receipt = saved['CivitMatrixAcceptance']
                if change in ('fp', 'size'):
                    saved['FileMetadata'][change] = 'pruned' if change == 'size' else 'fp32'
                elif change == 'bytes':
                    weight = self.root / 'forest.safetensors'
                    weight.write_bytes(b'other')
                    saved['Hashes']['BLAKE3'] = file_blake3_hex(weight)
                elif change == 'schema':
                    receipt['schema'] = True
                elif change == 'bool':
                    receipt['identity'][0] = 7.0
                elif change == 'advertised':
                    receipt['advertisedBlake3'] = 'aa'
                elif change == 'malformed':
                    saved['CivitMatrixAcceptance'] = {}
                else:
                    receipt['verifiedAt'] = 1  # Expired for skipping, still a bound installation.
                info.write_text(json.dumps(saved))
                self.install('old', 1, FileMetadata=saved['FileMetadata'])
                before = self.snapshot()
                cleanup_working_library(self.root)
                if change == 'legacy':
                    self.assertFalse((self.root / 'old.safetensors').exists())
                else:
                    self.assertEqual(self.snapshot(), before)

    def test_cached_hit_respects_live_origin_and_collection(self):
        for change in ('origin', 'collection', 'matching'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                self.root = Path(tmp)
                host = 'other.test' if change == 'origin' else 'fixture.test'
                self.install('old', 1, SourceUrl=f'https://{host}/models/7')
                self.install('cached', 2)
                self.model['name'] = 'Forest Collection' if change == 'collection' else 'Forest'
                before = self.snapshot()
                self.assertEqual(self.download(), 'skip_hash')
                self.client.download.assert_not_called()
                if change == 'matching':
                    self.assertFalse((self.root / 'old.safetensors').exists())
                else:
                    self.assertEqual(before, self.snapshot())

    def test_categorize_recovers_every_failed_destination_rebind(self):
        for suffix in ('.safetensors', '.cm-info.json', '.swarm.json', '.preview.png'):
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as tmp:
                self.root = Path(tmp)
                self.install('forest', 1)
                (self.root / 'forest.preview.png').write_bytes(b'image')
                (self.root / 'forest.swarm.json').write_bytes(b'{}')
                plan = plan_categorize(self.root)
                before = self.snapshot()
                source = self.root / f'forest{suffix}'
                failed = False

                def fail_once(path):
                    nonlocal failed
                    if path == self.root / 'uncategorized' / source.name and not source.exists() and not failed:
                        failed = True
                        raise OSError('transient destination stat')
                    return file_binding(path)

                with patch('civitmatrix.categorize.file_binding', fail_once):
                    counts = apply_categorize(self.root, plan, dry_run=False)
                self.assertTrue(failed)
                self.assertEqual((counts['moved'], counts['files'], counts['errors']), (0, 0, 1))
                self.assertEqual(before, self.snapshot())
                self.assertTrue(all(p.stat().st_nlink == 1 for p in before))

    def test_categorize_rollback_requires_uncontested_source_and_owned_destination(self):
        for case in ('.safetensors', '.cm-info.json', '.GgUf', 'stat', 'foreign'):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                self.root = Path(tmp)
                self.install('forest', 1)
                (self.root / 'forest.preview.png').write_bytes(b'image')
                plan = plan_categorize(self.root)
                before = self.snapshot()
                bucket = self.root / 'uncategorized'
                moved = {bucket / p.name: b for p, b in before.items()}
                injected = []
                target = self.root / f'forest{case}'
                weight = bucket / 'forest.safetensors'

                def interrupt(path):
                    if path in moved and not injected and not any(p.exists() for p in before):
                        injected.append('forward')
                        if case == 'foreign':
                            weight.unlink()
                            weight.write_bytes(b'unrelated')
                        elif case != 'stat':
                            target.write_bytes(b'unrelated')
                        raise OSError('last rebind failed')
                    if case == 'stat' and injected == ['forward'] and path == weight:
                        injected.append('inverse')
                        raise OSError('transient inverse stat failure')
                    return file_binding(path)

                with patch('civitmatrix.categorize.file_binding', interrupt):
                    counts = apply_categorize(self.root, plan, dry_run=False)
                self.assertTrue(injected)
                self.assertEqual((counts['moved'], counts['files'], counts['errors']), (0, 0, 1))
                if case == 'stat':
                    self.assertEqual(injected, ['forward', 'inverse'])
                    self.assertEqual(self.snapshot(), before)
                else:
                    expected = {**moved, weight if case == 'foreign' else target: b'unrelated'}
                    self.assertEqual(self.snapshot(), expected)
                    self.assertEqual(counts.get('recovery_incomplete'), 1)

    def test_heal_acceptance_is_bound_to_selected_host_and_variant(self):
        meta = {'format': 'SafeTensor', 'quantization': 'Q4'}
        hashes = {'BLAKE3': blake3(b'advertised').hexdigest()}
        file = {'id': 102, 'name': 'forest.safetensors', 'metadata': meta, 'hashes': hashes,
                'downloadUrl': 'https://fixture.test/file'}
        version = dict(id=2, modelId=7, baseModel='Anima', files=[file])
        self.client.get_version_by_hash.return_value = version
        self.client.get_json.return_value = version
        self.client.get_model.return_value = self.model
        self.assertEqual(self.download(hashes=hashes, metadata=meta), 'ok')
        info = self.root / 'forest.cm-info.json'
        original = json.loads(info.read_bytes())
        for change in ('host', 'variant', 'exact'):
            with self.subTest(change=change):
                payload = dict(original, Hashes=hashes)
                del payload['CivitMatrixAcceptance']
                if change == 'host':
                    payload['SourceUrl'] = 'https://other.test/models/7'
                if change == 'variant':
                    payload['FileMetadata'] = dict(meta, quantization='Q8')
                result = _preserve_accepted_payload(self.root, 'forest', payload, file)
                self.assertEqual('CivitMatrixAcceptance' in result, change == 'exact')
        (self.root / 'forest.safetensors').unlink()
        self.client.base_url = 'https://other.test'
        result = _redownload_version(self.client, self.root, 'forest', 2, build_cm_info=build_cm_info,
                                     log=lambda _: None, dry_run=False, existing_cm=original)
        if result == 'failed':
            self.assertEqual(json.loads(info.read_bytes()), original)
            self.assertFalse((self.root / 'forest.safetensors').exists())
        else:
            self.assertEqual(result, 'hash_mismatch_kept')
            self.assertNotIn('CivitMatrixAcceptance', json.loads(info.read_bytes()))
        self.client.download.reset_mock()
        self.assertEqual(self.download(hashes=hashes, metadata=meta), 'ok')
        self.client.download.assert_called_once()

    def test_flagged_cache_cannot_supply_credit_or_skip_stale_retry(self):
        for flag in ('hashMismatchKept', 'hashUnresolved', 'remoteUnavailable', 'staleRemoteMeta'):
            with self.subTest(flag=flag), tempfile.TemporaryDirectory() as tmp:
                self.root = Path(tmp)
                original = self.install('old', 2, CivitMatrix={flag: True})
                del self.model['creator']
                try:
                    self.assertEqual(self.download(body=b'fresh'), 'ok')
                finally:
                    self.model['creator'] = {'username': 'artist'}
                saved = json.loads((self.root / 'forest.cm-info.json').read_bytes())
                self.assertIsNone(saved['AuthorUsername'])
                self.assertEqual(json.loads((self.root / 'old.cm-info.json').read_bytes()), original)
        hashes = {'BLAKE3': blake3(b'advertised').hexdigest()}
        with tempfile.TemporaryDirectory() as tmp:
            self.root = Path(tmp)
            self.client.get_version_by_hash.return_value = {
                'id': 2, 'modelId': 7, 'baseModel': 'Anima',
                'files': [{'id': 102, 'name': 'forest.safetensors', 'metadata': {'format': 'SafeTensor'}}]}
            self.assertEqual(self.download(hashes=hashes), 'ok')
            info = self.root / 'forest.cm-info.json'
            data = json.loads(info.read_bytes())
            data['CivitMatrix'] = {'hashMismatchKept': True}
            info.write_text(json.dumps(data))
            self.client.download.reset_mock()
            self.assertEqual(self.download(hashes=hashes), 'ok')
            self.client.download.assert_called_once()
            self.assertEqual(json.loads(info.read_bytes()), data)

    def test_revalidated_same_host_orphan_keeps_usable_acceptance(self):
        meta = {'format': 'SafeTensor', 'quantization': 'Q4'}
        hashes = {'BLAKE3': blake3(b'advertised').hexdigest()}
        file = {'id': 102, 'name': 'forest.safetensors', 'metadata': meta, 'hashes': hashes,
                'downloadUrl': 'https://fixture.test/file'}
        version = dict(id=2, modelId=7, baseModel='Anima', files=[file])
        self.client.get_version_by_hash.return_value = version
        self.client.get_json.return_value = version
        self.client.get_model.return_value = self.model
        self.assertEqual(self.download(hashes=hashes, metadata=meta), 'ok')
        info = self.root / 'forest.cm-info.json'
        original = json.loads(info.read_bytes())
        (self.root / 'forest.safetensors').unlink()
        result = _redownload_version(self.client, self.root, 'forest', 2, build_cm_info=build_cm_info,
                                     log=lambda _: None, dry_run=False, existing_cm=original)
        self.assertEqual(result, 'hash_mismatch_kept')
        saved = json.loads(info.read_bytes())
        self.assertEqual(saved['CivitMatrixAcceptance'], original['CivitMatrixAcceptance'])
        self.client.download.reset_mock()
        self.assertEqual(self.download(hashes=hashes, metadata=meta), 'skip_hash')
        self.client.download.assert_not_called()

        # Linking changes ctime itself. A same-size edit with restored mtime
        # mustn't inherit the receipt from the private stage.
        weight = self.root / 'forest.safetensors'
        weight.unlink()
        link = Path.hardlink_to

        def change(path, target):
            link(path, target)
            stat = path.stat()
            path.write_bytes(b'foreign!!')
            os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))

        with patch.object(Path, 'hardlink_to', change):
            result = _redownload_version(self.client, self.root, 'forest', 2, build_cm_info=build_cm_info,
                                         log=lambda _: None, dry_run=False, existing_cm=saved)
        self.assertEqual(result, 'failed')
        self.assertEqual(weight.read_bytes(), b'foreign!!')
        self.assertNotIn('CivitMatrixAcceptance', json.loads(info.read_bytes()))

    def test_filename_revision_cannot_backtrack_inside_decimal(self):
        for suffix in ('.2B', '.0beta', '.2.3alpha', '', '.2'):
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as tmp:
                self.root = Path(tmp)
                for version in (1, 2):
                    self.install(str(version), version, VersionName=None,
                                 RemoteFileName=f'forest_V{version}{suffix}.safetensors')
                before = self.snapshot()
                changes = cleanup_working_library(self.root)
                if suffix in ('', '.2'):
                    self.assertEqual([c['kind'] for c in changes], ['superseded'])
                    self.assertFalse((self.root / '1.safetensors').exists())
                else:
                    self.assertEqual(changes, [])
                    self.assertEqual(before, self.snapshot())

    def test_conflicting_clone_receipt_blocks_sibling_authority(self):
        self.install('old', 1)
        self.install('a', 2)
        self.install('longer', 2, CivitMatrixAcceptance={'schema': True})
        before = self.snapshot()
        cleanup_working_library(self.root)
        self.assertEqual(before, self.snapshot())
        self.assertEqual(self.download(), 'skip_hash')
        self.assertEqual(before, self.snapshot())

    def test_categorize_late_claim_during_inverse_keeps_owned_destination(self):
        self.install('forest', 1)
        (self.root / 'forest.preview.png').write_bytes(b'image')
        plan = plan_categorize(self.root)
        before = self.snapshot()
        bucket = self.root / 'uncategorized'
        late = self.root / 'forest.GgUf'
        link = os.link
        interrupted = []

        def fail_forward(path):
            if not interrupted and path.parent == bucket and not any(p.exists() for p in before):
                interrupted.append(True)
                raise OSError('last rebind failed')
            return file_binding(path)

        def arrive(src, dst, *args, **kwargs):
            result = link(src, dst, *args, **kwargs)
            if Path(dst).parent == self.root and not late.exists():
                late.write_bytes(b'unrelated')
            return result

        with patch('os.link', arrive), patch('civitmatrix.categorize.file_binding', fail_forward):
            counts = apply_categorize(self.root, plan, dry_run=False)
        self.assertTrue(interrupted)
        expected = {bucket / p.name: b for p, b in before.items()}
        self.assertEqual(self.snapshot(), {**expected, late: b'unrelated'})
        self.assertEqual(counts.get('recovery_incomplete'), 1)

    def test_mixed_case_sibling_disqualifies_either_partner(self):
        for stem in ('old', 'new'):
            with self.subTest(stem=stem):
                old = self.install('old', 1)
                new = self.install('new', 2)
                data = old if stem == 'old' else new
                self.assertIsNotNone(_verified_identity(self.root, stem, data))
                sibling = self.root / f'{stem}.GGUF'
                sibling.write_bytes(b'other')
                before = self.snapshot()
                self.assertIsNone(_verified_identity(self.root, stem, data))
                cleanup_working_library(self.root)
                self.assertEqual(before, self.snapshot())
                sibling.unlink()

    def test_partner_receiving_new_sibling_or_companion_during_hash_is_protected(self):
        for suffix in ('.GgUf', '.preview.png', '.swarm.json'):
            with self.subTest(suffix=suffix):
                self.install('old', 1)
                self.install('new', 2)
                calls = 0

                def read_and_change_partner(path):
                    nonlocal calls
                    result = file_blake3_hex(path)
                    if path.stem == 'new':
                        calls += 1
                        if calls == 2:
                            (self.root / f'old{suffix}').write_bytes(b'late arrival')
                    return result

                late = self.root / f'old{suffix}'
                before = self.snapshot()
                with patch('civitmatrix.version_prune.file_blake3_hex', read_and_change_partner):
                    cleanup_working_library(self.root)
                self.assertEqual(calls, 2)
                self.assertEqual(self.snapshot(), {**before, late: b'late arrival'})
                late.unlink()

    def test_identifiable_malformed_sidecar_vetoes_only_its_publication(self):
        for mode in ('clone', 'revision', 'download'):
            for mid in (7, 70):
                with self.subTest(mode=mode, mid=mid), tempfile.TemporaryDirectory() as tmp:
                    self.root = Path(tmp)
                    self.install('longer', 2 if mode == 'clone' else 1)
                    if mode != 'download':
                        self.install('a', 2)
                    self.install('warning', 2, ModelId=str(mid), VersionDescription='not a replacement',
                                 Hashes={'BLAKE3': 'DEAD'})
                    with patch('civitmatrix.version_prune.file_blake3_hex', wraps=file_blake3_hex) as hashed:
                        if mode == 'download':
                            self.assertEqual(self.download(), 'ok')
                        else:
                            cleanup_working_library(self.root)
                    self.assertNotIn('warning', [call.args[0].stem for call in hashed.call_args_list])
                    self.assertTrue((self.root / 'warning.safetensors').exists())
                    for suffix in ('.safetensors', '.cm-info.json'):
                        self.assertEqual((self.root / f'longer{suffix}').exists(), mid == 7)

    def test_late_publication_warning_vetoes_clone_and_revision_cleanup(self):
        for mode in ('startup', 'skip'):
            for kind in ('duplicate', 'revision'):
                for change in ('added', 'changed'):
                    with self.subTest(mode=mode, kind=kind, change=change), tempfile.TemporaryDirectory() as tmp:
                        self.root = Path(tmp)
                        self.install('a', 2)
                        self.install('longer', 2 if kind == 'duplicate' else 1)
                        if change == 'changed':
                            self.install('nested/late', 2, ModelId=70)
                        reads = []

                        def inject(path):
                            reads.append(path.stem)
                            digest = file_blake3_hex(path)
                            if len(reads) == 1:
                                self.install('nested/late', 2, VersionDescription='not a replacement')
                            return digest

                        with patch('civitmatrix.version_prune.file_blake3_hex', inject):
                            if mode == 'startup':
                                cleanup_working_library(self.root)
                            else:
                                self.assertEqual(self.download(), 'skip_hash')
                        self.assertTrue(reads)
                        self.assertNotIn('late', reads)
                        self.assertEqual(len(list(self.root.rglob('*.safetensors'))), 3)
                        self.assertEqual(len(list(self.root.rglob('*.cm-info.json'))), 3)

    def assert_no_move(self, plan):
        before = self.snapshot()
        preview = apply_categorize(self.root, plan)
        self.assertEqual(before, self.snapshot())
        applied = apply_categorize(self.root, plan, dry_run=False)
        for counts in (applied, preview):
            self.assertEqual((counts['moved'], counts['files']), (0, 0))
            self.assertEqual(before, self.snapshot())

    def test_categorize_rejects_cross_format_and_orphan_destinations(self):
        for suffix in ('.GGUF', '.gguf', '.cm-info.json', '.swarm.json', '.preview.png'):
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as tmp:
                self.root = Path(tmp)
                dest = self.root / 'uncategorized'
                dest.mkdir()
                (self.root / 'forest.safetensors').write_bytes(b'bare')
                (dest / f'forest{suffix}').write_bytes(b'occupied')
                if suffix == '.gguf':
                    (dest / 'forest.cm-info.json').write_text(json.dumps({'Hashes': {
                        'BLAKE3': file_blake3_hex(dest / 'forest.gguf')}}))
                self.assert_no_move(plan_categorize(self.root))

    def test_categorize_rejects_ambiguous_source_and_conflicting_plans(self):
        for folder in ('.', 'other'):
            with self.subTest(folder=folder), tempfile.TemporaryDirectory() as tmp:
                self.root = Path(tmp)
                self.install('forest', 1)
                (self.root / folder).mkdir(exist_ok=True)
                (self.root / folder / 'forest.GgUf').write_bytes(b'different')
                self.assert_no_move(plan_categorize(self.root))

    def test_categorize_moves_one_complete_bundle(self):
        self.install('nested/forest', 1, Tags=['style'], User={'Categories': ['custom']})
        (self.root / 'nested/forest.swarm.json').write_bytes(b'{}')
        (self.root / 'nested/forest.preview.png').write_bytes(b'preview')
        before = self.snapshot()
        plan = plan_categorize(self.root)
        self.assertEqual(apply_categorize(self.root, plan)['moved'], 1)
        self.assertEqual(self.snapshot(), before)
        result = apply_categorize(self.root, plan, dry_run=False)
        self.assertEqual((result['moved'], result['files'], result['errors']), (1, 4, 0))
        self.assertEqual(self.snapshot(), {self.root / 'styles' / p.name: b for p, b in before.items()})

    def test_categorize_requires_the_entire_original_bundle(self):
        for suffix, change in (('.safetensors', 'remove'), ('.cm-info.json', 'remove'),
                               ('.safetensors', 'replace'), ('.cm-info.json', 'replace'),
                               ('.preview.png', 'add'), ('.swarm.json', 'add'), ('.GGUF', 'add')):
            with self.subTest(suffix=suffix, change=change), tempfile.TemporaryDirectory() as tmp:
                self.root = Path(tmp)
                self.install('forest', 1)
                plan = plan_categorize(self.root)
                target = self.root / f'forest{suffix}'
                if change != 'add':
                    target.unlink()
                if change != 'remove':
                    target.write_bytes(b'changed')
                self.assert_no_move(plan)

    def test_categorize_rolls_back_if_other_format_arrives_mid_move(self):
        self.install('forest', 1)
        plan = plan_categorize(self.root)
        before = self.snapshot()
        late = self.root / 'uncategorized/forest.GGUF'

        def inject(operation):
            def transfer(src, dst, *args, **kwargs):
                result = operation(src, dst, *args, **kwargs)
                if Path(dst) == late.with_suffix('.safetensors'):
                    late.write_bytes(b'concurrent variant')
                return result
            return transfer

        with patch('os.rename', inject(os.rename)), patch('os.link', inject(os.link)):
            result = apply_categorize(self.root, plan, dry_run=False)
        self.assertEqual(late.read_bytes(), b'concurrent variant')
        self.assertEqual(self.snapshot(), {**before, late: b'concurrent variant'})
        self.assertEqual((result['moved'], result['files'], result['errors']), (0, 0, 1))
