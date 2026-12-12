"""Offline selection tests, from manifest admission to the transfer boundary."""

import json
import os
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, patch

from blake3 import blake3

from civitmatrix import cli, downloader
from civitmatrix.logging_io import RunLogger
from civitmatrix.ui import server


class SelectionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / 'out'
        self.start(patch.dict(os.environ, HOME=temp.name, TMPDIR=temp.name,
                              CIVITMATRIX_LOCK_REGISTRY=str(self.root / 'locks'),
                              CIVITAI_API_KEY='fixture', clear=True))
        self.start(patch.object(Path, 'cwd', return_value=self.root))
        self.start(patch.object(cli, 'load_dotenv'))
        self.start(patch.object(server, '_run_proc', None))
        self.start(patch.object(server, 'load_directories', return_value={}))
        self.start(patch.object(server, 'path_for_type', return_value=self.out))
        self.spawn = self.start(patch.object(server, '_spawn_run', return_value={'ok': True}))
        self.client = Mock(base_url='https://fixture.invalid')
        self.start(patch.object(cli, 'CivitClient', return_value=self.client))
        self.start(patch.object(server, 'CivitClient', return_value=self.client))
        self.start(patch('time.sleep'))
        self.paths = server._paths()
        self.handler = object.__new__(server.Handler)
        self.start(patch.object(RunLogger, 'log'))
        self.logger = RunLogger(self.paths['logs'])
        self.gguf = {'id': 21, 'name': 'a.gguf', 'metadata': {'format': 'GGUF'}, 'sizeKB': 42,
                     'primary': True, 'downloadUrl': 'https://fixture.invalid/gguf',
                     'hashes': {'BLAKE3': blake3(b'payload').hexdigest()}}
        self.safe = {**self.gguf, 'id': 22, 'name': 'b.safetensors', 'sizeKB': 10, 'primary': False,
                     'metadata': {'format': 'SafeTensor'}, 'downloadUrl': 'https://fixture.invalid/safe'}
        self.version = {'id': 2, 'baseModel': 'Anima', 'files': [self.gguf, self.safe]}
        self.model = {'id': 1, 'name': 'sample', 'type': 'LORA', 'creator': {'username': 'test'},
                      'modelVersions': [self.version]}
        self.client.get_model.return_value = self.model
        self.client.download.side_effect = lambda url, path, **kw: path.write_bytes(b'payload')

    def job(self):
        return json.loads(self.logger.job_path.read_text())

    def test_first_failure_survives_success_and_nonzero_is_only_for_explicit_work(self):
        self.model['modelVersions'].append(dict(self.version, id=3))
        with patch.object(downloader, 'process_one', side_effect=['verify_fail', 'ok', 'verify_fail']) as work:
            code = self.batch(selection_map={1: [2, 3]})
            self.assertEqual(work.call_count, 2)
            self.assertEqual((code, self.job()['phase']), (1, 'error'))
            self.assertEqual(self.job()['counts'], {'listed': 1, 'processed': 1, 'verify_fail': 1})
            self.assertNotIn('run_done', [e['event'] for e in self.rows(self.logger.events_path)])
            self.client.iter_models.return_value = [self.model]
            self.assertEqual(self.batch(), 0)
            self.assertEqual(self.job()['phase'], 'done')
            self.assertEqual(self.job()['counts']['verify_fail'], 1)

    def test_explicit_failure_statuses_and_stop_precedence(self):
        for status in ('no_files', 'not_found', 'forbidden', 'error', 'no_match', 'disk_full', 'cancelled'):
            with self.subTest(status=status), patch.object(downloader, 'process_one', return_value=status):
                code = self.batch(selection_map={1: ['latest']})
                self.assertEqual(code, {'disk_full': 5, 'cancelled': 4}.get(status, 1))
                self.assertEqual(self.job()['counts'][status], 1)
                self.assertEqual(self.job()['phase'], 'cancelled' if status == 'cancelled' else 'error')

    def test_journal_ui_and_cli_agree_on_retryable_pairs_and_legacy_fallback(self):
        self.model['modelVersions'] += [dict(self.version, id=n) for n in (4, 6, 9)]
        for vid, reason in [(2, 'timeout'), (4, 'timeout'), (6, 'timeout'), (6, 'no_files'), (9, 'not_found')]:
            self.logger.record_failure(self.model, reason, version={'id': vid})
        for row in ({'modelId': '1', 'versionId': '2', 'reason': 'timeout'}, {'modelId': 3},
                    {'modelId': 7, 'versionId': None, 'retryable': True}):
            self.logger.append_jsonl(self.logger.failed_path, row)
        self.client.get_model.side_effect = lambda mid: dict(self.model, id=mid)
        body = {'format': 'GGUF', 'selection': [{'modelId': 1, 'versionIds': [9]}]}
        with patch.object(downloader, 'process_one', return_value='ok') as work:
            self.assertEqual(self.manifest(body, '--retry-failed', '--disk-floor-gib', '0', '--concurrency', '1'), 0)
            self.assertEqual([(c.args[1]['id'], c.kwargs['force_version']['id'], c.kwargs['file_format'])
                              for c in work.call_args_list],
                             [(1, 2, 'GGUF'), (1, 4, 'GGUF'), (3, 9, 'GGUF'), (7, 9, 'GGUF')])
            self.assertTrue(work.call_args_list[0].kwargs['keep_old_versions'])
        self.assertEqual(self.client.get_model.call_count, 3)
        self.client.iter_models.assert_not_called()
        rows = server._stream_latest_failures(self.logger.failed_path)
        self.assertEqual(len(rows), 6)
        self.assertEqual(len(server._retryable_from_rows(rows)), 4)
        self.assertEqual(server._retryable_failure_count(self.logger.failed_path), 4)
        self.handler.path = '/api/retry-failed'
        self.handler.headers = Mock()
        self.handler.headers.get.side_effect = {server.SESSION_HEADER: 'fixture'}.get
        with patch.object(server, '_session_token', 'fixture'), patch.object(server, '_json_response') as response:
            server.Handler.do_POST(self.handler)
            self.assertIn('4', response.call_args.args[2]['message'])

    def test_malformed_journal_rows_cannot_erase_redirect_or_broaden_work(self):
        valid = {'modelId': 1, 'versionId': 2, 'reason': 'timeout'}
        malformed = [None, [], 'bad', {}, dict(valid, retryable='false'), dict(valid, reason=[])]
        for bad in (True, 2.5, 'bad', 0, -1, {}, []):
            malformed.extend([dict(valid, modelId=bad), dict(valid, versionId=bad)])
        self.logger.failed_path.write_text('bad json\n' + '\n'.join(map(json.dumps, [valid, *malformed])))
        self.assertEqual(server._stream_latest_failures(self.logger.failed_path), [valid])
        self.assertEqual(self.logger.load_failed_model_ids(), [1])
        self.model['modelVersions'].append(dict(self.version, id=4))
        with patch.object(downloader, 'process_one', return_value='ok') as work:
            self.assertEqual(self.batch(retry_failed=True), 0)
            work.assert_called_once()
            self.assertEqual(work.call_args.kwargs['force_version']['id'], 2)

    def rows(self, path):
        return [json.loads(line) for line in path.read_text().splitlines()]

    def assert_failures(self, pairs):
        rows = self.rows(self.logger.failed_path)
        events = [e for e in self.rows(self.logger.events_path) if e['event'] == 'fail']
        self.assertEqual([(r['modelId'], r['versionId']) for r in rows], pairs)
        self.assertEqual([(r['modelId'], r.get('versionId')) for r in events], pairs)
        self.assertEqual([r['eventId'] for r in rows], [e['eventId'] for e in events])

    def test_selection_and_retry_fetch_errors_keep_each_version_and_join_events(self):
        self.client.get_model.side_effect = TimeoutError('lookup')
        for retry in (False, True):
            with self.subTest(retry=retry):
                code = self.batch(retry_failed=retry, selection_map=None if retry else {1: [2, 9, 2]})
                self.assertEqual((code, self.job()['phase']), (1, 'error'))
                reason = 'retry_fetch_failed' if retry else 'selection_fetch_failed'
                self.assertEqual(self.job()['counts'][reason], 1)
                terminal = [e for e in self.rows(self.logger.events_path) if e['event'] == 'run_error']
                self.assertEqual(terminal[-1]['counts'][reason], 1)
                self.assertEqual(self.logger.load_failed_selection(), {1: [2, 9]})
                self.assert_failures([(1, 2), (1, 9)] * (2 if retry else 1))
        self.client.iter_models.assert_not_called()
        self.client.download.assert_not_called()

    def test_mismatched_reply_never_downloads_or_redirects_retry(self):
        for n, mid in enumerate((3, True, 1.5, None), 1):
            with self.subTest(returned=mid):
                self.client.get_model.return_value = dict(self.model, id=mid)
                code = self.batch(retry_failed=n > 1, selection_map={1: [2]} if n == 1 else None)
                self.client.download.assert_not_called()
                self.assertEqual((code, self.job()['phase']), (1, 'error'))
                self.assert_failures([(1, 2)] * n)
                self.assertEqual(self.logger.load_failed_selection(), {1: [2]})

    def test_empty_retry_is_not_a_catalog(self):
        self.assertEqual(self.batch(retry_failed=True), 0)
        self.client.iter_models.assert_not_called()
        self.client.get_model.assert_not_called()

    def test_malformed_version_inventory_cannot_turn_a_retry_into_latest(self):
        self.logger.record_failure(self.model, 'timeout', version={'id': 2})
        for inventory in ({'bad': 1}, [None], 42):
            with self.subTest(inventory=inventory):
                self.model['modelVersions'] = inventory
                self.assertEqual(self.batch(retry_failed=True), 1)
                self.assertEqual(self.logger.load_failed_selection(), {1: [2]})
                self.assertEqual(self.job()['counts'].get('retry_fetch_failed'), 1)
        self.client.download.assert_not_called()

    def test_bad_replies_keep_original_picks_retryable_and_do_not_abort_other_models(self):
        bad = [dict(self.model, stats={'downloadCount': 'oops'}),
               dict(self.model, modelVersions=[None]), dict(self.model, modelVersions={'bad': 1}),
               dict(self.model, modelVersions=[dict(self.version, files={'bad': 1})]),
               dict(self.model, modelVersions=[{'id': 2.5}]), {'id': 1}]
        self.client.get_model.side_effect = [bad[0], dict(self.model, id=3), *bad[1:]]
        for i in range(len(bad)):
            with self.subTest(reply=i):
                code = self.batch(retry_failed=i > 0, base_only=True,
                                  selection_map=None if i else {1: [2, 9], 3: [2]})
                self.assertEqual((code, self.job()['phase']), (1, 'error'))
                reason = 'retry_fetch_failed' if i else 'selection_fetch_failed'
                self.assertEqual(self.job()['counts'].get(reason), 1)
                self.assertEqual(self.logger.load_failed_selection(), {1: [2, 9]})
                self.assert_failures([(1, 2), (1, 9)] * (i + 1))
        self.client.download.assert_called_once()
        self.assertEqual(self.rows(self.logger.manifest_path)[0]['modelId'], 3)

    def test_direct_model_restrictions_apply_to_selection_and_retry_without_retiring_picks(self):
        checkpoint = {'model_type': 'Checkpoint', 'checkpoint_type': 'Trained'}
        self.logger.record_failure(self.model, 'timeout', version=self.version)
        for retry in (False, True):
            for fields, options in (({'type': 'Checkpoint'}, {}), ({'type': None}, {}),
                                    ({'nsfw': True}, {'nsfw': False}), ({}, {'nsfw': False}),
                                    ({'type': 'Checkpoint', 'checkpointType': 'Merge'}, checkpoint),
                                    ({'type': 'Checkpoint'}, checkpoint)):
                with self.subTest(retry=retry, fields=fields, options=options):
                    self.client.get_model.return_value = dict(self.model, **fields)
                    self.assertEqual(self.batch(retry_failed=retry, selection_map=None if retry else {1: [2]},
                                                **options), 0)
                    self.assertEqual(self.job()['counts'].get('listed', 0), 0)
                    self.client.download.assert_not_called()
                    self.assertEqual(self.logger.load_failed_selection(), {1: [2]})
        self.client.get_model.return_value = dict(self.model, type='Checkpoint', checkpointType='Trained', nsfw=False)
        self.assertEqual(self.batch(retry_failed=True, nsfw=False, **checkpoint), 0)
        self.client.download.assert_called_once()
        self.client.get_model.return_value = dict(self.model, type='Checkpoint', nsfw=True)
        self.assertEqual(self.batch(out_dir=self.root / 'all', selection_map={1: [2]}, model_type='All'), 0)
        self.assertEqual(self.client.download.call_count, 2)

    def test_retry_obeys_same_model_filters_as_selected_work(self):
        self.mixed_bases()
        self.logger.record_failure(self.model, 'timeout', version={'id': 2})
        for options in ({'users_deny': ['test']}, {'base_only': True}):
            with self.subTest(options=options):
                self.assertEqual(self.batch(retry_failed=True, file_format='GGUF', **options), 0)
                self.client.download.assert_not_called()
        self.assertEqual(self.batch(retry_failed=True, file_format='GGUF'), 0)
        self.assertEqual(self.client.download.call_args.args[0], self.gguf['downloadUrl'])
        self.assertEqual(self.rows(self.logger.manifest_path)[0]['versionId'], 2)

    def test_missing_picks_do_not_disappear_behind_a_success_or_authorize_pruning(self):
        with patch.object(downloader, 'process_one', wraps=downloader.process_one) as work:
            code = self.batch(selection_map={1: [2, 9, 9]}, file_format='GGUF')
        self.assertEqual((code, self.job()['phase']), (1, 'error'))
        self.assertEqual(self.job()['counts']['no_match'], 1)
        self.assert_failures([(1, 9)])
        self.assertEqual(self.rows(self.logger.manifest_path)[0]['versionId'], 2)
        work.assert_called_once()
        self.assertTrue(work.call_args.kwargs['keep_old_versions'])

    def test_missing_and_ineligible_versions_never_become_latest(self):
        self.mixed_bases()
        self.model['modelVersions'].extend([dict(self.version, id=7, modelId=8),
                                            dict(self.version, id=9.5)])
        code = self.batch(selection_map={1: [5, 7, 8, 9]}, file_format='GGUF')
        self.client.download.assert_not_called()
        self.assertEqual((code, self.job()['phase']), (1, 'error'))
        self.assert_failures([(1, n) for n in (5, 7, 8, 9)])

    def test_format_absent_for_whole_model_is_not_a_successful_explicit_skip(self):
        self.version['files'] = [self.safe]
        self.assertEqual(self.batch(selection_map={1: [2]}, file_format='GGUF'), 1)
        self.assert_failures([(1, 2)])
        self.client.download.assert_not_called()

    def test_recoverable_explicit_failures_keep_the_same_upload_for_corrected_retry(self):
        cases = [({'base_model': 'SDXL'}, self.safe), ({'file_format': 'GGUF'}, self.safe),
                 ({}, dict(self.safe, modelId=999)), ({}, dict(self.safe, id=0)),
                 ({}, dict(self.safe, downloadUrl=None)), ({}, None)]
        for i, (options, file) in enumerate(cases):
            with self.subTest(case=i):
                self.out = self.root / f'out-{i}'
                self.client.download.reset_mock()
                self.logger.record_failure(self.model, 'timeout', version=self.version)
                self.version['files'] = [file] if file else []
                self.assertEqual(self.batch(retry_failed=True, **options), 1)
                self.assertEqual(self.job()['phase'], 'error')
                self.client.download.assert_not_called()
                self.assertEqual(self.logger.load_failed_selection(), {1: [2]})
                self.version['files'] = [self.safe]
                self.assertEqual(self.batch(retry_failed=True), 0)
                self.client.download.assert_called_once()
                self.assertEqual(self.rows(self.logger.manifest_path)[-1]['versionId'], 2)

    def test_contradictory_inventory_cannot_retire_an_explicit_retry(self):
        other = dict(self.version, id=3, modelId=1)
        cases: list[dict] = [dict(other, files=[dict(self.safe, **fields)]) for fields in (
            {'modelVersionId': 2}, {'modelId': 7}, {'modelId': True}, {'modelVersionId': 3.0},
            {'modelVersionId': None}, {'id': 0}, {'name': 'notes.txt', 'modelVersionId': 2})]
        cases.extend([dict(other, modelId=7, files=[dict(self.safe, modelId=7)]),
                      dict(other, modelId=7, files=[]), {'id': 3, 'modelId': False},
                      dict(other, model={'id': 7}), dict(other, model={'id': '01'}, files=[])])
        for i, bad in enumerate(cases):
            with self.subTest(version=bad):
                self.out = self.root / f'owner-{i}'
                self.client.download.reset_mock()
                self.logger.record_failure(self.model, 'timeout', version=self.version)
                self.model['modelVersions'] = [bad]
                self.assertEqual(self.batch(retry_failed=True), 1)
                self.client.download.assert_not_called()
                self.assertEqual(self.logger.load_failed_selection(), {1: [2]})
                self.model['modelVersions'] = [self.version]
                self.assertEqual(self.batch(retry_failed=True), 0)
                self.client.download.assert_called_once()
                self.assertEqual(self.rows(self.logger.manifest_path)[-1]['versionId'], 2)

    def test_contradictory_inventory_preserves_valid_sibling_and_unresolved_pick(self):
        self.model['modelVersions'] = [dict(self.version, id=3, files=[dict(self.safe, modelVersionId=2)]),
                                       dict(self.version, id=4, files=[dict(self.gguf, modelVersionId=4)])]
        self.assertEqual(self.batch(selection_map={1: [2, 4]}), 1)
        self.assertEqual(self.logger.load_failed_selection(), {1: [2]})
        self.assertEqual([row['versionId'] for row in self.rows(self.logger.manifest_path)], [4])
        self.model['modelVersions'][0] = self.version
        self.assertEqual(self.batch(retry_failed=True), 0)
        self.assertEqual([call.args[0] for call in self.client.download.call_args_list],
                         [self.gguf['downloadUrl'], self.safe['downloadUrl']])

    def test_consistent_inventory_can_confirm_absence_without_a_usable_file(self):
        for inventory in ([], [{'id': 3}], [{'id': 3, 'files': []}], [dict(self.version, id=3)],
                          [{'id': '3', 'modelId': '1', 'model': {'id': 1},
                            'files': [{'name': 'notes.txt', 'modelId': 1, 'modelVersionId': '3'}]}]):
            with self.subTest(inventory=inventory):
                self.logger.record_failure(self.model, 'timeout', version=self.version)
                self.model['modelVersions'] = inventory
                self.assertEqual(self.batch(retry_failed=True), 1)
                self.assertEqual(self.logger.load_failed_selection(), {})
                self.assertEqual(self.rows(self.logger.failed_path)[-1]['reason'], 'requested_version_unavailable')
                self.model['modelVersions'] = [self.version]
                self.assertEqual(self.batch(retry_failed=True), 0)
                self.client.download.assert_not_called()

    def test_missing_retry_is_not_replaced_by_latest(self):
        self.logger.record_failure(self.model, 'timeout', version={'id': 99})
        self.assertEqual(self.batch(retry_failed=True), 1)
        self.assertEqual(self.rows(self.logger.failed_path)[-1]['versionId'], 99)
        self.assertEqual(self.logger.load_failed_selection(), {})
        self.client.download.assert_not_called()

    def test_crash_does_not_drop_a_later_explicit_transfer(self):
        self.model['modelVersions'].append(dict(self.version, id=3))
        self.version['files'] = [dict(self.gguf, hashes='bad')]
        code = self.manifest({'format': 'GGUF', 'selection': [{'modelId': 1, 'versionIds': [2, 3]}]},
                             '--disk-floor-gib', '0')
        self.assertEqual((code, self.job()['phase']), (1, 'error'))
        self.assert_failures([(1, 2)])
        self.assertEqual(self.rows(self.logger.failed_path)[0]['reason'], 'worker_crash')
        self.assertEqual(self.logger.load_failed_selection(), {1: [2]})
        self.client.download.assert_called_once()
        self.assertEqual(self.rows(self.logger.manifest_path)[0]['versionId'], 3)

    def test_crash_still_obeys_stop_before_next_pick(self):
        self.model['modelVersions'].append(dict(self.version, id=3))

        def stop(*args, **kwargs):
            (self.paths['logs'] / 'cancel.request').touch()
            raise ValueError('fixture')

        with patch.object(downloader, 'process_one', side_effect=stop) as work:
            self.assertEqual(self.batch(selection_map={1: [2, 3]}), 4)
            work.assert_called_once()
        self.assert_failures([(1, 2), (1, 3)])

    def test_crash_after_an_earlier_success_retries_only_the_failed_pick(self):
        self.model['modelVersions'].append(dict(self.version, id=3))
        with patch.object(downloader, 'process_one', side_effect=['ok', OSError('fixture')]):
            self.assertEqual(self.batch(selection_map={1: [3, 2]}), 1)
        self.assert_failures([(1, 2)])
        self.assertEqual(self.logger.load_failed_selection(), {1: [2]})

    def test_cancellation_between_versions_does_not_log_a_latest_retry(self):
        self.model['modelVersions'].append(dict(self.version, id=3))

        def cancel(*args, **kwargs):
            (self.paths['logs'] / 'cancel.request').touch()
            return 'ok'

        with patch.object(downloader, 'process_one', cancel):
            self.assertEqual(self.batch(selection_map={1: [3, 2]}), 4)
        self.assert_failures([(1, 2)])

    def mixed_bases(self):
        other = dict(self.version, id=8, baseModel='Pony')
        wrong = dict(self.version, id=5, files=[self.safe])
        self.model['modelVersions'] += [wrong, other, dict(self.version, id=4)]
        return [dict(self.model, id=3, modelVersions=[other, wrong]), self.model]

    def test_populate_previews_only_joint_matches_in_latest_order(self):
        models = self.mixed_bases()
        before = deepcopy(models)
        self.client.iter_models.return_value = models
        for fmt, expected in [('GGUF', [(4, 42), (2, 42)]), ('All', [(5, 10), (4, 10), (2, 10)])]:
            with self.subTest(fmt=fmt):
                preview = server._populate({'baseModel': 'Anima', 'format': fmt}, self.paths['dirs'])
                items = preview['items']
                self.assertEqual([m['id'] for m in items], [1] if fmt == 'GGUF' else [3, 1])
                self.assertEqual([(v['id'], v['sizeKB']) for v in items[-1]['versions']], expected)
        self.assertEqual(models, before)

    def test_ui_latest_keeps_populate_base_despite_ambient_cli_default(self):
        self.mixed_bases()
        self.client.iter_models.return_value = [self.model]
        os.environ.update(MATCH_BASE_VERSION='false', DISK_FLOOR_GIB='0')
        body = {'baseModel': 'Anima', 'format': 'GGUF', 'selection': [{'modelId': 1}]}
        preview = server._populate(body, self.paths['dirs'])
        self.assertEqual([v['id'] for v in preview['items'][0]['versions']], [4, 2])
        self.assertTrue(self.handler._start_run(body, self.paths)['ok'])
        argv = self.spawn.call_args.args[0]
        self.assertEqual(cli.main(argv), 0)
        self.assertEqual(self.rows(self.logger.manifest_path)[0]['versionId'], 4)
        with patch.object(cli, 'run_batch', return_value=0) as batch:
            self.assertEqual(self.manifest(body, '--no-match-base-version'), 0)
            self.assertFalse(batch.call_args.kwargs['match_base_version'])
            os.environ['MATCH_BASE_VERSION'] = 'true'
            self.assertTrue(self.handler._start_run(dict(body, baseModel='All'), self.paths)['ok'])
            self.assertEqual(cli.main(self.spawn.call_args.args[0]), 0)
            self.assertFalse(batch.call_args.kwargs['match_base_version'])

    def test_live_cache_and_selection_apply_format_before_latest(self):
        models = self.mixed_bases()
        before = deepcopy(models)

        def listing(**kwargs):
            kwargs['on_page'](page=1, next_page=None, items=models)
            return models

        self.client.iter_models.side_effect = listing
        for mode in ('live', 'cached', 'latest', 'explicit', 'any-base'):
            with self.subTest(mode=mode):
                picks = {'latest': {1: ['latest']}, 'explicit': {1: [2]}}.get(mode)
                code = self.batch(file_format='GGUF', use_listing_cache=True, selection_map=picks,
                                  match_base_version=mode != 'any-base', dry_run=True)
                state = self.job()
                self.assertEqual(code, 0)
                self.assertEqual(state['listingCacheHit'], mode in ('cached', 'any-base'))
                events = [e for e in self.rows(self.logger.events_path) if e['runId'] == state['runId']]
                actual = [(e['modelId'], e['versionId'], e['remoteFileName']) for e in events
                          if e['event'] == 'dry_run']
                expected = [(1, 2 if mode == 'explicit' else 4, 'a.gguf')]
                if mode == 'any-base':
                    expected = [(3, 8, 'a.gguf'), (1, 8, 'a.gguf')]
                self.assertEqual(actual, expected)
                self.assertEqual(state['counts']['listed'], len(expected))
        self.client.iter_models.assert_called_once()
        self.assertEqual(models, before)
        self.assertEqual(self.batch(file_format='GGUF', use_listing_cache=True), 0)
        self.assertTrue(self.job()['listingCacheHit'])
        self.client.iter_models.assert_called_once()
        self.assertEqual(self.client.download.call_args.args[0], self.gguf['downloadUrl'])
        info = json.loads((self.out / 'a.cm-info.json').read_text())
        self.assertEqual((info['ModelId'], info['VersionId'], info['RemoteFileId']), (1, 4, 21))
        self.assertEqual(info['FileMetadata']['format'], 'GGUF')

    def test_duplicate_version_ids_fail_before_base_or_format_can_hide_a_conflict(self):
        self.client.iter_models.return_value = [self.model]
        other = dict(self.gguf, sizeKB=100, downloadUrl='https://fixture.invalid/other')
        for duplicate in (dict(self.version, id='2', files=[other]),
                          dict(self.version, id='2', baseModel='Pony'),
                          dict(self.version, id='2', files=[self.safe])):
            with self.subTest(duplicate=duplicate):
                self.model['modelVersions'] = [self.version, duplicate]
                preview = server._populate({'baseModel': 'Anima', 'format': 'GGUF'}, self.paths['dirs'])
                code = self.batch(selection_map={1: [2]}, file_format='GGUF')
                self.assertEqual((code, preview['items']), (1, []))
                self.assertEqual(self.logger.load_failed_selection(), {1: [2]})
                self.assertEqual(self.batch(retry_failed=True, file_format='GGUF'), 1)
                self.assertEqual(self.job()['counts']['retry_fetch_failed'], 1)
        status = downloader.process_one(self.client, self.model, self.out, set(), set(), set(),
            self.logger, base_model='Anima', match_base_version=True, dry_run=False,
            force_version=self.version, file_format='GGUF')
        self.assertEqual(status, 'error')
        self.assertEqual(self.logger.load_failed_selection(), {1: [2]})
        self.client.download.assert_not_called()

    def test_forced_base_mismatch_never_transfers(self):
        self.mixed_bases()
        self.out.mkdir()
        status = downloader.process_one(self.client, self.model, self.out, set(), set(), set(),
            self.logger, base_model='Anima', match_base_version=True, dry_run=False,
            force_version=self.model['modelVersions'][2], file_format='GGUF')
        self.assertEqual(status, 'no_match')
        self.client.download.assert_not_called()

    def test_gguf_transfer_binds_selected_file_and_keeps_default_preference(self):
        self.client.iter_models.return_value = [self.model]
        before = deepcopy(self.model)
        self.assertEqual(self.batch(file_format='GGUF'), 0)
        self.assertEqual(self.client.download.call_args.args[0], self.gguf['downloadUrl'])
        self.assertEqual((self.out / 'a.gguf').read_bytes(), b'payload')
        self.assertEqual(self.rows(self.logger.manifest_path)[0]['remoteFileName'], 'a.gguf')
        self.assertEqual(self.batch(file_format='All'), 0)
        self.assertEqual(self.client.download.call_args.args[0], self.safe['downloadUrl'])
        self.assertEqual(self.model, before)

    def test_unsupported_weights_never_preview_or_gain_a_safetensor_suffix(self):
        self.client.iter_models.return_value = [self.model]
        for fmt, name in [('PickleTensor', None), ('PickleTensor', 'a.pkl'), ('All', '')]:
            with self.subTest(fmt=fmt, name=name):
                bad = dict(self.gguf, name=name, metadata={'format': 'PickleTensor'})
                self.version['files'] = [bad] if fmt == 'All' else [bad, self.safe]
                body = {'baseModel': 'Anima', 'format': fmt,
                        'selection': [{'modelId': 1, 'versionIds': [2]}]}
                preview = server._populate(body, self.paths['dirs'])
                code = self.manifest(body)
                self.assertEqual((code, preview['items']), (1, []))
        self.client.download.assert_not_called()
        self.assertFalse(list(self.out.glob('*.safetensors')))

    def assert_rejected_everywhere(self, formats=('All', 'GGUF')):
        def listing(**kwargs):
            if kwargs.get('on_page'):
                kwargs['on_page'](page=1, next_page=None, items=[self.model])
            return [self.model]

        self.client.iter_models.side_effect = listing
        for fmt in formats:
            with self.subTest(fmt=fmt):
                preview = server._populate({'format': fmt}, self.paths['dirs'])
                for refresh in (True, False):
                    self.assertEqual(self.batch(file_format=fmt, use_listing_cache=True,
                                                refresh_listing=refresh), 0)
                    self.assertEqual(self.job()['listingCacheHit'], not refresh)
                code = self.batch(file_format=fmt, selection_map={1: [2]})
                self.assertEqual((preview['items'], code, self.client.download.call_count), ([], 1, 0))
                self.assertFalse(self.logger.manifest_path.exists())

    def test_model_and_file_parents_must_agree_even_without_format_filter(self):
        for mid, file_mid in [('1e2', 1), (1, 99), (1, True), (1, None)]:
            with self.subTest(mid=mid, file_mid=file_mid):
                self.model['id'] = mid
                self.version['files'] = [self.gguf if mid != 1 else dict(self.gguf, modelId=file_mid)]
                self.assert_rejected_everywhere()

    def test_conflicting_formats_are_not_resolved_by_field_order(self):
        self.version['files'] = [dict(self.gguf, format='SafeTensor')]
        self.assert_rejected_everywhere()
        self.version['files'] = [dict(self.safe, format='Safe Tensors')]
        self.assertEqual(self.batch(selection_map={1: [2]}, file_format='SafeTensor'), 0)
        self.assertEqual(self.client.download.call_args.args[0], self.safe['downloadUrl'])

    def test_declarations_must_agree_with_the_suffix_without_a_format_filter(self):
        for name, wrong in [('a.GGuF', 'Safe Tensors'), ('a.sft', 'GGUF'), ('a.safetensors', 'GGUF')]:
            for location in ('top', 'metadata', 'both'):
                with self.subTest(name=name, location=location):
                    metadata = {} if location == 'top' else {'format': wrong}
                    file = dict(self.gguf, name=name, metadata=metadata)
                    if location != 'metadata':
                        file['format'] = wrong
                    self.version['files'] = [file]
                    self.assert_rejected_everywhere((None, 'All', ''))

    def test_all_rejects_unsupported_declarations_even_on_a_named_file(self):
        self.version['files'] = [dict(self.safe, metadata={'format': 'PickleTensor'})]
        self.assert_rejected_everywhere()

    def test_all_uses_same_eligible_file_and_latest_as_preview(self):
        self.version['files'] = [dict(self.gguf, modelId='1', modelVersionId='2'),
                                 dict(self.safe, modelId=5)]
        self.model['modelVersions'].append(dict(self.version, id=3, files=[dict(self.safe, modelId=5)]))
        self.client.iter_models.return_value = [self.model]
        preview = server._populate({'format': 'All'}, self.paths['dirs'])
        self.assertEqual(self.batch(selection_map={1: ['latest']}), 0)
        self.assertEqual([(v['id'], v['sizeKB']) for v in preview['items'][0]['versions']], [(2, 42)])
        self.assertEqual(self.client.download.call_args.args[0], self.gguf['downloadUrl'])
        self.assertEqual(self.rows(self.logger.manifest_path)[0]['versionId'], 2)

    def test_gguf_never_uses_a_foreign_or_mislabeled_file(self):
        for changes in ({'modelVersionId': 8}, {'modelVersionId': 2.1}, {'name': None},
                        {'name': 'a.safetensors'}, {'metadata': {'format': 'NotGGUF'}}):
            with self.subTest(changes=changes):
                self.version['files'] = [{**self.gguf, **changes}, self.safe]
                self.client.iter_models.return_value = [self.model]
                result = server._populate({'format': 'GGUF'}, self.paths['dirs'])
                self.assertEqual(result['items'], [])
                self.assertEqual(self.batch(selection_map={1: [2]}, file_format='GGUF'), 1)
        self.client.download.assert_not_called()

    def test_format_extension_fallback_keeps_sft_and_exact_gguf(self):
        self.version['files'] = [dict(self.safe, name='tiny.sft', metadata=None),
                                 dict(self.gguf, name='new.GGUF', metadata=None)]
        for fmt, name in (('safe tensors', 'tiny.sft'), ('gguf', 'new.GGUF')):
            with self.subTest(fmt=fmt):
                self.assertEqual(self.batch(file_format=fmt, selection_map={1: [2]}, dry_run=True), 0)
                picks = [e['remoteFileName'] for e in self.rows(self.logger.events_path) if e['event'] == 'dry_run']
                self.assertEqual(picks[-1], name)

    def test_forced_version_and_direct_transfer_cannot_fall_back_to_other_format(self):
        self.out.mkdir()
        for forced in (None, self.version):
            with self.subTest(forced=bool(forced)):
                dest = self.out / str(bool(forced))
                dest.mkdir()
                status = downloader.process_one(self.client, self.model, dest, set(), set(), set(),
                    self.logger, base_model='Anima', match_base_version=True, dry_run=False,
                    force_version=forced, file_format='GGUF')
                self.assertEqual(status, 'ok')
                self.assertEqual(self.client.download.call_args.args[0], self.gguf['downloadUrl'])
        self.version['files'] = [self.safe]
        self.client.download.reset_mock()
        status = downloader.process_one(self.client, self.model, self.out, set(), set(), set(),
            self.logger, base_model='Anima', match_base_version=True, dry_run=False,
            force_version=self.version, file_format='GGUF')
        self.assertNotEqual(status, 'ok')
        self.client.download.assert_not_called()

    def start(self, patcher):
        value = patcher.start()
        self.addCleanup(patcher.stop)
        return value

    def manifest(self, body, *flags):
        path = self.root / 'job.json'
        path.write_text(json.dumps(body))
        return cli.main(['--cli', '--job-manifest', str(path), '--out', str(self.out), *flags])

    def batch(self, **kwargs):
        defaults = dict(client=self.client, out_dir=self.out, logger=self.logger, base_model='Anima',
                        model_type='LORA', sort='Newest', nsfw=True, match_base_version=True,
                        concurrency=1, dry_run=False, limit=0, retry_failed=False, disk_floor_gib=0)
        return downloader.run_batch(**{**defaults, **kwargs})

    def test_invalid_direct_map_never_lists_or_starts_job(self):
        self.client.iter_models.return_value = []
        self.client.get_model.return_value = {'id': 1}
        for picks in ({}, {True: [1]}, {1: []}, {1: [None]}, {1: [1.1]}):
            with self.subTest(picks=picks):
                self.assertEqual(self.batch(selection_map=picks), 2)
        self.assertFalse(self.logger.job_path.exists())
        self.client.iter_models.assert_not_called()
        self.client.get_model.assert_not_called()

    def test_invalid_selection_refused_before_admission(self):
        row = {'modelId': 1, 'versionIds': [2]}
        invalid = [{'downloadAll': False}, {'selection': []}, {'selection': None},
                   {'downloadAll': False, 'selection': []}, {'selection': [row, {}]},
                   {'selection': [{'modelId': 1, 'versionId': 2}]},
                   {'selection': [None]}, {'selection': '1'}, {'downloadAll': True, 'selection': None}]
        for bad in (None, 0, True, -1, 1.7, 'oops'):
            invalid.extend([{'selection': [dict(row, modelId=bad)]},
                            {'selection': [dict(row, versionIds=[2, bad])]}])
        for bad in (None, [], '12', {}, 1):
            invalid.append({'selection': [dict(row, versionIds=bad)]})
        for bad in (None, 'false', 1, 0):
            invalid.append({'downloadAll': bad, 'selection': [row]})
        with patch.object(cli, 'run_batch', return_value=0) as batch:
            for body in invalid:
                with self.subTest(body=body, ingress='cli'):
                    self.assertEqual(self.manifest(body), 2)
                with self.subTest(body=body, ingress='ui'):
                    self.assertFalse(self.handler._start_run(body, self.paths)['ok'])
            batch.assert_not_called()
        self.spawn.assert_not_called()
        self.assertFalse(list(self.paths['logs'].glob('ui-job-*')))

    def test_ui_requires_intent_and_cli_accepts_legacy_batch(self):
        self.assertFalse(self.handler._start_run({}, self.paths)['ok'])
        self.assertTrue(self.handler._start_run({'downloadAll': True}, self.paths)['ok'])
        with patch.object(cli, 'run_batch', return_value=0) as batch:
            self.assertEqual(cli.main(self.spawn.call_args.args[0]), 0)
            self.assertIsNone(batch.call_args.kwargs['selection_map'])
            for body in ({'format': 'GGUF'}, {'downloadAll': True, 'selection': []}):
                self.assertEqual(self.manifest(body), 0)
                self.assertIsNone(batch.call_args.kwargs['selection_map'])

    def test_explicit_empty_manifest_path_is_not_a_legacy_catalog(self):
        with patch.object(cli, 'run_batch', return_value=0) as batch:
            self.assertEqual(cli.main(['--cli', '--job-manifest', '', '--out', str(self.out)]), 2)
            batch.assert_not_called()

    def test_valid_ui_selections_round_trip_and_retry_uses_only_manifest_options(self):
        rows = [{'modelId': 1, 'versionIds': [2, 3]}, {'modelId': 4, 'versionIds': ['latest']},
                {'modelId': 5}]
        body = {'downloadAll': False, 'selection': rows, 'format': 'GGUF'}
        self.assertTrue(self.handler._start_run(body, self.paths)['ok'])
        argv = self.spawn.call_args.args[0]
        self.assertEqual(json.loads(Path(argv[argv.index('--job-manifest') + 1]).read_text())['selection'], rows)
        with patch.object(cli, 'run_batch', return_value=0) as batch:
            self.assertEqual(cli.main(argv), 0)
            self.assertEqual(batch.call_args.kwargs['selection_map'], {1: [2, 3], 4: ['latest'], 5: ['latest']})
            self.assertEqual(cli.main([*argv, '--retry-failed']), 0)
            options = batch.call_args.kwargs
            self.assertTrue(options['retry_failed'])
            self.assertIsNone(options['selection_map'])
            self.assertEqual((options['file_format'], options['out_dir']), ('GGUF', self.out))
