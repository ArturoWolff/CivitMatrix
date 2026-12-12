"""Offline checks for the streaming runner and its shared control plane."""

import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import Mock, patch

from civitmatrix import downloader
from civitmatrix.cancel_control import CancelGate
from civitmatrix.client import CivitClient
from civitmatrix.logging_io import RunLogger
from civitmatrix.run_lock import RunLock, RunLockError
from civitmatrix.status_control import build_status_snapshot, format_status_human
from civitmatrix.stream_run import run_streaming_pool


class StreamingTests(unittest.TestCase):
    def test_bounded_stream_accepts_materialized_input(self):
        worker = Mock(return_value='ok')
        result = run_streaming_pool(
            [{'id': 1}, {'id': 2}], worker=worker, concurrency=2, limit=1,
            should_stop=lambda: False, on_listed=Mock(), on_worker_crash=Mock(),
        )
        worker.assert_called_once_with({'id': 1})
        self.assertEqual(result, ({'ok': 1}, False, 1))

    def pool(self, worker, concurrency, **options):
        defaults = dict(limit=0, should_stop=lambda: False, on_listed=Mock(), on_worker_crash=Mock())
        return run_streaming_pool(
            iter({"id": n} for n in range(12)), worker=worker, concurrency=concurrency,
            **{**defaults, **options},
        )

    def test_disk_full_stops_queued_models_and_drains_only_started_work(self):
        for concurrency in (1, 2):
            with self.subTest(concurrency=concurrency):
                started = []
                full_queue = threading.Event()
                observed = threading.Event()

                def worker(model):
                    started.append(model["id"])
                    if concurrency == 2 and model["id"] == 0:
                        self.assertTrue(full_queue.wait(2))
                    if model["id"] == 0:
                        return "disk_full"
                    self.assertTrue(observed.wait(2))
                    return "ok"

                counts, cancelled, listed = self.pool(
                    worker, concurrency,
                    on_listed=lambda n, m: full_queue.set() if n == 4 else None,
                    on_result=lambda status, _: observed.set() if status == "disk_full" else None,
                )
                self.assertFalse(cancelled)
                self.assertLessEqual(listed, 2 * concurrency)
                self.assertTrue(set(started) <= {0, 1}, started)
                self.assertEqual(counts, {"disk_full": 1, **({"ok": 1} if 1 in started else {})})

    def test_serial_crash_records_once_then_continues(self):
        crash = Mock()
        err = RuntimeError('worker')
        worker = Mock(side_effect=[err] + ['ok'] * 11)
        try:
            result = self.pool(worker, 1, on_worker_crash=crash)
        except RuntimeError as exc:
            self.fail(f'worker error escaped: {exc}')
        crash.assert_called_once_with({'id': 0}, err)
        self.assertEqual(result, ({'error': 1, 'ok': 11}, False, 12))

    def test_external_cancel_stops_queue_even_while_draining_at_limit(self):
        cancel = threading.Event()
        started = []

        def listed(n, model):
            if n == 4:
                cancel.set()

        def worker(model):
            started.append(model['id'])
            self.assertTrue(cancel.wait(2))
            return 'ok'

        counts, cancelled, _ = self.pool(worker, 2, limit=4, on_listed=listed, should_stop=cancel.is_set)
        self.assertTrue(cancelled)
        self.assertLessEqual(len(started), 2)
        self.assertEqual(counts.get('ok', 0), len(started))


class JobTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.logs = root / 'logs'
        self.out = root / 'out'
        env = patch.dict(os.environ, HOME=str(root), CIVITMATRIX_LOCK_REGISTRY=str(root / 'locks'))
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(signal.signal, signal.SIGINT, signal.getsignal(signal.SIGINT))
        self.logger = RunLogger(self.logs)
        self.log = Mock()
        self.logger.log = self.log
        self.client = CivitClient('https://fixture.invalid', '')
        self.client.session = Mock()
        self.client.download_session = Mock()
        self.model = {'id': 1, 'modelVersions': [{'id': 10}, {'id': 11}]}
        self.fetch = Mock(return_value={'items': [self.model]})
        self.client.get_json = self.fetch

    def batch(self, **options):
        defaults = dict(client=self.client, logger=self.logger, out_dir=self.out,
                        base_model='All', model_type='All', nsfw=True, sort='Newest',
                        match_base_version=False, concurrency=1, limit=0, dry_run=True,
                        retry_failed=False, disk_floor_gib=0, use_listing_cache=True)
        return downloader.run_batch(**{**defaults, **options})

    def job(self):
        return json.loads(self.logger.job_path.read_text())

    def meta(self):
        path, = (self.logs / 'listing-cache').glob('*.meta.json')
        return json.loads(path.read_text())

    def test_disk_beats_cancel_after_listing_exhausted(self):
        self.fetch.return_value = {'items': [self.model, {**self.model, 'id': 2}]}
        exhausted = threading.Event()
        listing = downloader.iter_filtered_models
        both = threading.Barrier(2, timeout=2)

        def models(*args, **kwargs):
            yield from listing(*args, **kwargs)
            exhausted.set()

        def work(client, model, *args, **kwargs):
            both.wait()
            self.assertTrue(exhausted.wait(2))
            return 'disk_full' if model['id'] == 1 else 'cancelled'

        with patch.object(downloader, 'iter_filtered_models', models), patch.object(
            downloader, 'process_one', work
        ):
            self.assertEqual(self.batch(concurrency=2), 5)
        self.assertEqual(self.job()['phase'], 'error')
        self.assertEqual(self.job()['counts']['processed'], 2)
        self.assertFalse(self.meta()['complete'])

    def cancel(self):
        CancelGate(self.logs).request(run_id=self.job()['runId'], source='test')

    def test_pause_or_cancel_between_picks(self):
        for pause in (False, True):
            with self.subTest(pause=pause):
                picks = []
                paused = []

                def work(*args, force_version, **kwargs):
                    picks.append(force_version['id'])
                    if pause:
                        (self.logs / 'pause.request').touch()
                    else:
                        self.cancel()
                    return 'ok'

                def resume(seconds):
                    if seconds == 0.5:
                        paused.append((self.job()['phase'], list(picks)))
                        (self.logs / 'pause.request').unlink()

                self.fetch.return_value = self.model
                with patch.object(downloader, 'process_one', work), patch('time.sleep', resume):
                    code = self.batch(selection_map={1: [10, 11]})
                self.assertEqual(picks, [10, 11] if pause else [10])
                self.assertEqual(code, 0 if pause else 4)
                self.assertEqual(self.job()['phase'], 'done' if pause else 'cancelled')
                if pause:
                    self.assertEqual(paused[0], ('paused', [10]))

    def test_peer_stop_prevents_next_pick(self):
        for reason in ('disk_full', 'cancelled'):
            with self.subTest(reason=reason):
                started = threading.Event()
                observed = threading.Event()
                picks = []
                original = downloader.JobState.set_count

                def count(job, key, value):
                    original(job, key, value)
                    if key == reason:
                        observed.set()

                def work(client, model, *args, force_version, **kwargs):
                    if model['id'] == 1:
                        started.set()
                        picks.append(force_version['id'])
                        self.assertTrue(observed.wait(2))
                        return 'ok'
                    self.assertTrue(started.wait(2))
                    return reason

                self.fetch.side_effect = [self.model, {**self.model, 'id': 2}]
                with patch.object(downloader.JobState, 'set_count', count), patch.object(
                    downloader, 'process_one', work
                ), patch('time.sleep'):
                    code = self.batch(selection_map={1: [10, 11], 2: [10]}, concurrency=2)
                self.assertEqual(code, 5 if reason == 'disk_full' else 4)
                self.assertEqual(picks, [10])
                self.assertNotIn('error', self.job()['counts'])
                if reason == 'disk_full':
                    self.assertNotIn('cancelled', self.job()['counts'])
                    self.assertNotIn('cancel_requested', self.logger.events_path.read_text())

    def test_cancel_inside_filtered_or_empty_page_stops_pagination(self):
        for items in ([self.model], []):
            with self.subTest(items=items):
                def page(*args, **kwargs):
                    if self.fetch.call_count == 1:
                        self.cancel()
                        return {'items': items, 'metadata': {'nextCursor': 'more'}}
                    return {'items': []}

                self.fetch.reset_mock()
                self.fetch.side_effect = page
                with patch('time.sleep'):
                    code = self.batch(tag_include=['missing'])
                self.assertEqual(self.fetch.call_count, 1)
                self.assertEqual((code, self.job()['phase']), (4, 'cancelled'))
                self.assertFalse(self.meta()['complete'])
                self.assertNotIn('run_done', self.logger.events_path.read_text())

    def test_filtered_cached_rows_stop_without_fetching_again(self):
        self.fetch.return_value = {'items': [self.model] * 3}
        self.assertEqual(self.batch(tag_include=['missing']), 0)
        self.assertTrue(self.meta()['complete'])

        def reject(*args, **kwargs):
            self.cancel()
            return False

        with patch.object(downloader, 'model_passes_filters', side_effect=reject) as matches:
            self.assertEqual(self.batch(tag_include=['missing']), 4)
        self.assertEqual(matches.call_count, 1)
        self.assertTrue(self.job()['listingCacheHit'])
        self.fetch.assert_called_once()
        self.assertTrue(self.meta()['complete'])

    def test_cancel_during_failed_fetch_stops_next_retry_or_selection(self):
        def fail(*args, **kwargs):
            self.cancel()
            raise ValueError('fixture')

        self.fetch.side_effect = fail
        for retry in (False, True):
            with self.subTest(retry=retry), patch('time.sleep'), patch.object(
                self.logger, 'load_failed_selection', return_value={1: [10], 2: [10]}
            ):
                self.fetch.reset_mock()
                code = self.batch(retry_failed=retry, selection_map=None if retry else {1: [10], 2: [10]})
                self.assertEqual((code, self.fetch.call_count), (4, 1))

    def heal(self):
        return downloader.run_heal(client=self.client, out_dir=self.out, logger=self.logger,
                                   dry_run=True, purge_orphans=False)

    def test_final_control_check_without_matching_work(self):
        def empty_heal(**kwargs):
            self.cancel()
            self.assertTrue(kwargs['cancel_check']())
            return {}

        original = downloader.JobState.set_count

        def count(job, key, value):
            original(job, key, value)
            if key == 'listed' and not value:
                self.cancel()

        with self.subTest(mode='heal'), patch.object(downloader, 'heal_library', empty_heal):
            self.assertEqual((self.heal(), self.job()['phase']), (4, 'cancelled'))
        with self.subTest(mode='batch'), patch.object(downloader.JobState, 'set_count', count):
            self.assertEqual((self.batch(tag_include=['missing']), self.job()['phase']), (4, 'cancelled'))
            self.assertFalse(self.meta()['complete'])

    def test_sigint_during_initial_write_locked_write_wait_and_shutdown(self):
        # The parent owns every child fixture, including on immediate exit.
        # Never aim a signal at the test runner or a real writer.
        child = 'from tests.test_job_integrity import signal_fixture; signal_fixture()'
        for mode in ('batch', 'heal'):
            cases = [('initial', 4), ('locked', 4), ('force', 130)]
            if mode == 'batch':
                cases.extend([('wait', 130), ('shutdown', 130)])
            for boundary, expected in cases:
                with self.subTest(mode=mode, boundary=boundary), tempfile.TemporaryDirectory() as root:
                    result = subprocess.run(
                        [sys.executable, '-B', '-c', child, mode, boundary],
                        env={**os.environ, 'TMPDIR': root, 'HOME': root},
                        capture_output=True, text=True, timeout=5,
                    )
                    self.assertEqual(result.returncode, expected, result.stderr)
                    self.assertTrue((Path(root) / 'signalled').exists())
                    self.assertFalse((Path(root) / 'unwound').exists())
                    self.assertFalse((Path(root) / 'worker-finished').exists())
                    if expected == 130:
                        for path in ('logs', 'out'):
                            with RunLock.acquire(Path(root) / path, 'after-exit'):
                                pass

    def test_startup_errors_end_status_clear_controls_and_release_both_leases(self):
        previous = signal.getsignal(signal.SIGINT)

        def fail(*args, **kwargs):
            self.cancel()
            (self.logs / 'pause.request').touch()
            raise RuntimeError('startup failed')

        for mode in ('batch', 'heal'):
            with self.subTest(mode=mode):
                where = (downloader, 'load_local_index') if mode == 'batch' else (downloader.JobState, 'set_meta')
                with patch.object(*where, fail), self.assertRaisesRegex(RuntimeError, 'startup failed'):
                    getattr(self, mode)()
                self.assertEqual(self.job()['phase'], 'error')
                self.assertTrue(self.job()['finishedAt'])
                self.assertFalse((self.logs / 'pause.request').exists())
                self.assertFalse((self.logs / 'cancel.request').exists())
                self.assertIs(signal.getsignal(signal.SIGINT), previous)
                with RunLock.acquire(self.out, 'next'), RunLock.acquire(self.logs, 'next'):
                    pass
                events = [json.loads(row) for row in self.logger.events_path.read_text().splitlines()]
                self.assertEqual([e['event'] for e in events if e['runId'] == self.job()['runId']
                                  and e['event'] in ('run_error', 'lock_released')],
                                 ['run_error', 'lock_released'])

    def test_released_protocol_two_lock_is_present_not_held(self):
        previous = signal.getsignal(signal.SIGINT)
        with patch.object(downloader, 'process_one', return_value='ok'):
            self.assertEqual(self.batch(), 0)
        self.assertIs(signal.getsignal(signal.SIGINT), previous)
        with RunLock.acquire(self.out, 'active'):
            active = build_status_snapshot(self.logs, self.logger.job_path)
            assert active is not None
            self.assertIn(f'held pid={os.getpid()}', format_status_human(active))
        released = build_status_snapshot(self.logs, self.logger.job_path)
        assert released is not None
        self.assertIn('lock: released', format_status_human(released))
        self.assertIs(released['lock']['held'], False)
        self.assertIs(released['lock']['present'], True)
        self.assertIs(released['lock']['alive'], False)

    def test_single_username_requires_same_creator_on_live_cache_and_selection(self):
        items = [self.model, {**self.model, 'id': 2, 'creator': {'username': 'Bob'}},
                 {**self.model, 'id': 3, 'creator': {'username': 'ALICE'}}]
        self.fetch.return_value = {'items': items}
        picks = []

        def work(client, model, *args, **kwargs):
            picks.append(model['id'])
            return 'ok'

        with patch.object(downloader, 'process_one', work):
            for cached in (False, True):
                with self.subTest(cached=cached):
                    picks.clear()
                    self.assertEqual(self.batch(users=['@Alice']), 0)
                    self.assertIs(self.job()['listingCacheHit'], cached)
                    self.assertEqual(picks, [3])
            self.fetch.assert_called_once()
            self.assertEqual(self.fetch.call_args.kwargs['params']['username'], 'alice')
            picks.clear()
            self.fetch.side_effect = items
            with patch('time.sleep'):
                self.assertEqual(self.batch(users=['@Alice'], selection_map={i: [10] for i in (1, 2, 3)}), 0)
            self.assertEqual(picks, [3])

    def test_start_event_failure_does_not_leave_a_published_starting_job(self):
        original = downloader.JobState.emit

        def emit(job, event, **fields):
            if event == 'run_start':
                raise OSError('events unavailable')
            original(job, event, **fields)

        with patch.object(downloader.JobState, 'emit', emit), self.assertRaisesRegex(OSError, 'events unavailable'):
            self.batch()
        self.assertEqual(self.job()['phase'], 'error')
        self.assertTrue(self.job()['finishedAt'])
        self.fetch.assert_not_called()
        with RunLock.acquire(self.out, 'next'), RunLock.acquire(self.logs, 'next'):
            pass

    def test_output_release_failure_is_not_success(self):
        release = RunLock.release

        def fail(lock):
            owned = lock.held and lock.out_dir == self.out
            release(lock)
            if owned:
                raise error('lease metadata failed')

        previous = signal.getsignal(signal.SIGINT)
        for error in (OSError, RunLockError):
            with self.subTest(error=error):
                with patch.object(RunLock, 'release', fail), self.assertRaisesRegex(error, 'lease metadata failed'):
                    self.heal()
                self.assertEqual(self.job()['phase'], 'error')
                self.assertIs(signal.getsignal(signal.SIGINT), previous)
                with RunLock.acquire(self.out, 'next'), RunLock.acquire(self.logs, 'next'):
                    pass

    def test_rejected_admission_preserves_owner_and_controls(self):
        for path in (self.logger.job_path, self.logs / 'pause.request', self.logs / 'cancel.request'):
            path.write_text('owner')
        previous = signal.getsignal(signal.SIGINT)
        for root in (self.out, self.logs):
            with self.subTest(root=root), RunLock.acquire(root, 'owner'):
                self.assertEqual(self.batch(), 3)
                self.assertEqual(self.heal(), 3)
                self.assertIs(signal.getsignal(signal.SIGINT), previous)
                for path in (self.logger.job_path, self.logs / 'pause.request', self.logs / 'cancel.request'):
                    self.assertEqual(path.read_text(), 'owner')
                self.fetch.assert_not_called()

    def test_streams_before_next_page_and_pauses_between_pages(self):
        started = threading.Event()
        observed = []

        def work(*args, **kwargs):
            started.set()
            return 'ok'

        def sleep(seconds):
            if seconds == 0.35:
                self.assertTrue(started.wait(2))
                (self.logs / 'pause.request').touch()
            elif seconds == 0.5:
                observed.append((self.job()['phase'], self.fetch.call_count))
                (self.logs / 'pause.request').unlink()

        self.fetch.side_effect = [{'items': [self.model], 'metadata': {'nextCursor': 'two'}},
                                  {'items': [self.model]}]
        with patch('time.sleep', sleep), patch.object(downloader, 'process_one', work):
            self.assertEqual(self.batch(concurrency=2), 0)
        self.assertEqual(observed, [('paused', 1)])
        self.assertEqual(self.job()['counts']['ok'], 2)
        self.assertEqual(self.meta()['pages'], 2)
        self.assertTrue(self.meta()['complete'])

    def test_unremovable_stale_control_fails_only_the_admitted_job(self):
        previous = signal.getsignal(signal.SIGINT)
        install = CancelGate.install_sigint
        write = downloader.JobState._write

        def register(gate):
            install(gate)
            installed.append(signal.getsignal(signal.SIGINT))

        def observe(job):
            published.append(signal.getsignal(signal.SIGINT))
            write(job)

        for flag in ('pause.request', 'cancel.request'):
            path = self.logs / flag
            path.mkdir()
            for run in (self.batch, self.heal):
                with self.subTest(flag=flag, run=run.__name__):
                    installed, published = [], []
                    with (patch.object(CancelGate, 'install_sigint', register),
                          patch.object(downloader.JobState, '_write', observe),
                          self.assertRaises(OSError) as failure):
                        run()
                    self.assertEqual(failure.exception.filename, str(path))
                    self.assertIsNot(published[0], previous)
                    self.assertIs(published[0], installed[0])
                    self.assertIs(signal.getsignal(signal.SIGINT), previous)
                    self.assertTrue(self.logger.job_path.exists())
                    self.assertEqual(self.job()['phase'], 'error')
                    self.assertTrue(self.job()['finishedAt'])
                    self.fetch.assert_not_called()
            path.rmdir()

    def test_explicit_catalog_username_also_requires_local_credit(self):
        models = downloader.iter_filtered_models(self.client, username='alice')
        self.assertEqual(list(models), [])
        self.assertEqual(self.fetch.call_args.kwargs['params']['username'], 'alice')

    def test_cancel_during_cache_finalize_revokes_the_completion_marker(self):
        finalize = downloader.ListingCacheWriter.finalize

        def interrupt(writer, *, complete):
            meta = finalize(writer, complete=complete)
            if complete:
                self.cancel()
            return meta

        with patch.object(downloader.ListingCacheWriter, 'finalize', interrupt):
            self.assertEqual(self.batch(tag_include=['missing']), 4)
        self.assertFalse(self.meta()['complete'])
        events = [json.loads(line) for line in self.logger.events_path.read_text().splitlines()]
        writes = [e['complete'] for e in events if e['event'] == 'listing_cache_write']
        self.assertEqual(writes, [False])

    def test_failed_page_preserves_started_results_and_terminal_stop(self):
        import requests

        stop = CancelGate.stop_workers
        for outcome, expected in [('disk_full', 5), ('cancelled', 4), ('ok', None)]:
            with self.subTest(outcome=outcome):
                fetching = threading.Event()
                ready = threading.Event()
                timeout = requests.Timeout('https://fixture.invalid/?private=DO_NOT_LOG')

                def latched(gate, reason):
                    stop(gate, reason)
                    ready.set()

                def page(*args, **kwargs):
                    if not kwargs['params'].get('cursor'):
                        return {'items': [self.model], 'metadata': {'nextCursor': 'more'}}
                    fetching.set()
                    self.assertTrue(ready.wait(2))
                    raise timeout

                def work(*args, **kwargs):
                    self.assertTrue(fetching.wait(2))
                    if outcome == 'ok':
                        ready.set()
                    return outcome

                self.fetch.side_effect = page
                with patch.object(CancelGate, 'stop_workers', latched), patch.object(
                    downloader, 'process_one', work
                ), patch('time.sleep'):
                    try:
                        code = self.batch(concurrency=2)
                    except requests.Timeout as exc:
                        self.assertIs(exc, timeout)
                        code = None
                self.assertEqual(code, expected)
                self.assertEqual(self.job()['counts'], {'listed': 1, outcome: 1, 'processed': 1})
                self.assertEqual(self.job()['phase'], 'cancelled' if expected == 4 else 'error')
                self.assertFalse(self.meta()['complete'])
                events = self.logger.events_path.read_text()
                self.assertNotIn('DO_NOT_LOG', events + str(self.log.call_args_list))
                self.assertIn('listing_fetch_failed', events)
                self.assertIn('Timeout', events)
                if expected == 5:
                    self.assertIn('run_disk_full', events)

    def test_cancelled_first_page_timeout_is_not_a_generic_job_error(self):
        def fail(*args, **kwargs):
            self.cancel()
            raise TimeoutError('offline')

        self.fetch.side_effect = fail
        try:
            code = self.batch()
        except TimeoutError:
            self.fail('pending cancel lost')
        self.assertEqual((code, self.job()['phase']), (4, 'cancelled'))
        self.assertFalse(self.meta()['complete'])
        self.fetch.assert_called_once()
        self.assertIn('run_cancelled', self.logger.events_path.read_text())

    def test_producer_failure_stops_paused_picks_and_queued_work(self):
        from civitmatrix import stream_run

        pause = self.logs / 'pause.request'
        paused = threading.Event()
        draining = threading.Event()
        workers = threading.Barrier(3, timeout=2, action=pause.touch)
        picks = []
        forced_resume = []
        wait = stream_run.wait

        def models(*args, **kwargs):
            for mid in (1, 2, 3):
                yield {**self.model, 'id': mid}
            workers.wait()
            self.assertTrue(paused.wait(2))
            raise ValueError('bad page')

        def work(client, model, *args, force_version, **kwargs):
            picks.append((model['id'], force_version['id']))
            if force_version['id'] == 10 and model['id'] != 3:
                workers.wait()
            return 'ok'

        def poll(seconds):
            if paused.is_set():
                forced_resume.append(True)
                pause.unlink(missing_ok=True)
            paused.set()
            self.assertTrue(draining.wait(2))

        def collect(*args, **kwargs):
            draining.set()
            return wait(*args, **kwargs)

        with (patch.object(downloader, '_iter_models_for_run', models),
              patch.object(downloader, 'process_one', work), patch('time.sleep', poll),
              patch.object(stream_run, 'wait', collect), self.assertRaisesRegex(ValueError, 'bad page')):
            self.batch(selection_map={i: [10, 11] for i in (1, 2, 3)}, concurrency=2)
        self.assertFalse(forced_resume)
        self.assertEqual(sorted(picks), [(1, 10), (2, 10)])
        self.assertEqual(self.job()['counts'], {'listed': 3, 'processed': 2, 'ok': 2})
        self.assertEqual(self.job()['phase'], 'error')
        self.assertNotIn('cancel_requested', self.logger.events_path.read_text())

    def test_cancel_never_masks_bad_pages_cache_errors_or_base_exceptions(self):
        def invalid(*args, **kwargs):
            self.cancel()
            return {'items': 42}

        def cache(**kwargs):
            self.cancel()
            raise TimeoutError('local write')

        def fatal(*args, **kwargs):
            self.cancel()
            raise SystemExit(9)

        self.fetch.side_effect = invalid
        with self.assertRaisesRegex(ValueError, 'Invalid models page'):
            self.batch()
        self.fetch.side_effect = None
        with patch.object(downloader.ListingCacheWriter, 'append_page', side_effect=cache), self.assertRaisesRegex(
            TimeoutError, 'local write'
        ):
            self.batch()
        self.fetch.side_effect = fatal
        with self.assertRaises(SystemExit) as cm:
            self.batch()
        self.assertEqual(cm.exception.code, 9)
        self.assertNotIn('listing_fetch_failed', self.logger.events_path.read_text())
        self.assertFalse(self.meta()['complete'])

    def test_backoff_obeys_controls_for_page_selection_and_retry(self):
        self.client = CivitClient('https://fixture.invalid', '')
        pause = self.logs / 'pause.request'
        for mode in ('live', 'selection', 'retry'):
            for action in ('cancel', 'pause'):
                with self.subTest(mode=mode, action=action):
                    slept = []
                    resumed = []
                    busy = Mock(status_code=429, headers={'Retry-After': '3.25'})
                    ok = Mock(status_code=200)
                    ok.json.return_value = {'items': []} if mode == 'live' else self.model

                    def sleep(seconds):
                        if not slept:
                            if action == 'cancel':
                                self.cancel()
                            else:
                                pause.touch()
                        elif pause.exists() and self.job()['phase'] == 'paused':
                            resumed.append(get.call_count)
                            pause.unlink()
                            return
                        if get.call_count == 1:
                            slept.append(seconds)

                    with (patch.object(self.client.session, 'get', side_effect=[busy, ok]) as get,
                          patch('time.sleep', sleep), patch.object(downloader, 'process_one', return_value='ok'),
                          patch.object(self.logger, 'load_failed_selection', return_value={1: [10]})):
                        code = self.batch(retry_failed=mode == 'retry', refresh_listing=True,
                                          selection_map={1: [10]} if mode == 'selection' else None)
                    if action == 'cancel':
                        self.assertEqual((code, get.call_count), (4, 1))
                        self.assertLessEqual(sum(slept), 0.5)
                        self.assertFalse(self.logger.failed_path.exists())
                    else:
                        self.assertEqual(resumed, [1])
                        self.assertEqual((code, get.call_count), (0, 2))
                        self.assertEqual(sum(slept), 3.25)
                    self.assertTrue(all(0 < seconds <= 0.5 for seconds in slept))

    def test_control_io_failure_during_backoff_is_not_a_transport_error(self):
        self.client = CivitClient('https://fixture.invalid', '')
        busy = Mock(status_code=429, headers={'Retry-After': '2'})

        def pause(seconds):
            (self.logs / 'pause.request').touch()

        def log(line):
            if line.startswith('Paused'):
                self.cancel()
                raise TimeoutError('local control log')

        for selection in (None, {1: [10]}):
            with (self.subTest(selection=selection), patch('time.sleep', pause),
                  patch.object(self.logger, 'log', log), patch.object(self.client.session, 'get', return_value=busy),
                  self.assertRaisesRegex(TimeoutError, 'local control log')):
                self.batch(selection_map=selection)
        self.assertFalse(self.logger.failed_path.exists())

    def test_plain_retry_delay_and_explicit_fetch_controls_do_not_leak(self):
        from civitmatrix.client import FetchStopped

        client = CivitClient('https://fixture.invalid', '')
        busy = Mock(status_code=429, headers={'Retry-After': '2.25'})
        ok = Mock(status_code=200)
        ok.json.return_value = self.model
        with patch.object(client.session, 'get', side_effect=[busy, ok]) as get, patch('time.sleep') as sleep:
            with self.assertRaises(FetchStopped):
                client.get_model(1, should_stop=lambda: True)
            with self.assertRaises(FetchStopped):
                client.get_json('https://fixture.invalid', should_stop=lambda: True)
            get.assert_not_called()
            self.assertEqual(client.get_model(1), self.model)
            self.assertEqual(get.call_count, 2)
            sleep.assert_called_once_with(2.25)

    def test_retry_after_bounds_for_plain_and_controlled_requests(self):
        unsupported = ('inf', '-inf', 'NaN', '1e309', '9' * 400, '10000000000000000', '3601',
                       'Sun, 04 Jan 2026 02:00:00 GMT')
        ordinary = {
            '3.25': 3.25, '3.2': 3.2, '0.1': 0.1, '1.01': 1.01,
            'invalid': 1.0, '-1': 0.0, '3600': 3600.0,
            'Sun, 04 Jan 2026 00:00:30 GMT': 30.0,
            'Sunday, 04-Jan-26 00:00:30 GMT': 30.0,
            'Sun Jan  4 00:00:30 2026': 30.0,
            'Sun, 04 Jan 2026 01:00:00 GMT': 3600.0,
            'Sat, 03 Jan 2026 23:59:59 GMT': 0.0,
            'Sun, 04 Jan 2026 00:00:30 bogus': 1.0,
            'Sun, 04 Jan 2026 0:000:30 GMT': 1.0,
            'Sun, 31 Feb 2026 00:00:30 GMT': 1.0,
            'Sun, 04 Jan 999999999999 00:00:30 GMT': 1.0,
        }
        self.check_retry_after(datetime(2026, 1, 4, tzinfo=timezone.utc), unsupported, ordinary)

    def test_retry_after_rfc850_rolling_century(self):
        self.check_retry_after(
            datetime(2026, 1, 4, tzinfo=timezone.utc),
            unsupported=('Friday, 04-Jan-69 00:00:00 GMT', 'Saturday, 04-Jan-76 00:00:00 GMT',
                         'Sat, 04 Jan 2076 00:00:01 GMT', 'Sat Jan  4 00:00:01 2076'),
            ordinary={'Sunday, 04-Jan-76 00:00:01 GMT': 0.0, 'Sat, 04 Jan 1969 00:00:00 GMT': 0.0},
        )
        self.check_retry_after(
            datetime(2069, 1, 4, tzinfo=timezone.utc),
            unsupported=(), ordinary={'Friday, 04-Jan-69 00:00:30 GMT': 30.0},
        )

    def test_retry_after_leap_second(self):
        self.check_retry_after(
            datetime(2016, 12, 31, 23, 59, 30, tzinfo=timezone.utc),
            unsupported=(),
            ordinary={
                'Sat, 31 Dec 2016 23:59:60 GMT': 30.0,
                'Saturday, 31-Dec-16 23:59:60 GMT': 30.0,
                'Sat Dec 31 23:59:60 2016': 30.0,
                'Sat, 31 Dec 2016 23:20:60 GMT': 1.0,
                'Sat, 31 Dec 2016 23:59:61 GMT': 1.0,
                'Fri, 30 Dec 2016 23:59:60 GMT': 1.0,
            },
        )

    def check_retry_after(self, now, unsupported, ordinary):
        import requests

        client = CivitClient('https://fixture.invalid', '')
        ok = requests.Response()
        ok.status_code = 200
        ok._content = json.dumps(self.model).encode()
        for control in (None, lambda: False):
            for raw in (*unsupported, *ordinary):
                busy = requests.Response()
                busy.status_code = 429
                busy.headers['Retry-After'] = raw
                sleeps = []

                def sleep(seconds):
                    # Bound the fake too: a stuck subtraction must fail, not
                    # chew through a few million damn mock calls.
                    self.assertIn(raw, ordinary)
                    self.assertLess(len(sleeps), max(8, ordinary[raw] * 2))
                    if control:
                        self.assertTrue(0 < seconds <= 0.5)
                    sleeps.append(seconds)

                with (self.subTest(raw=raw[:40], controlled=control is not None),
                      patch.object(client.session, 'get', side_effect=[busy, ok]) as get,
                      patch('time.time', return_value=now.timestamp()),
                      patch('time.sleep', sleep)):
                    if raw in unsupported:
                        with self.assertRaises(requests.HTTPError) as error:
                            client.get_model(1, should_stop=control)
                        self.assertIs(error.exception.response, busy)
                        self.assertEqual(sleeps, [])
                        get.assert_called_once()
                    else:
                        self.assertEqual(client.get_model(1, should_stop=control), self.model)
                        self.assertAlmostEqual(sum(sleeps), ordinary[raw])
                        self.assertEqual(get.call_count, 2)

    def test_final_logs_release_error_records_terminal_status_before_unlock(self):
        from civitmatrix import run_lock
        from civitmatrix.status_control import status_exit_code

        write = run_lock._write_fd
        unlock = run_lock._unlock
        for mode in ('batch', 'heal'):
            for shared in (False, True):
                with self.subTest(mode=mode, shared=shared):
                    self.out = self.logs if shared else self.logs.parent / 'out'
                    phases = []
                    injected = []

                    def fail(fd, payload):
                        if payload.get('held') is False and payload['outDir'] == str(self.logs):
                            injected.append(fd)
                            raise OSError('final log release')
                        write(fd, payload)

                    def observe(fd):
                        if fd in injected:
                            phases.append(self.job()['phase'])
                        unlock(fd)

                    with (patch.object(run_lock, '_write_fd', fail), patch.object(run_lock, '_unlock', observe),
                          patch.object(downloader, 'process_one', return_value='ok'),
                          self.assertRaisesRegex(OSError, 'final log release')):
                        getattr(self, mode)()
                    self.assertEqual(phases, ['error'])
                    self.assertEqual(status_exit_code(self.job()), 2)
                    self.assertTrue(self.job()['finishedAt'])
                    for directory in {self.out, self.logs}:
                        with RunLock.acquire(directory, 'next'):
                            pass

    def test_cancel_during_completion_events_corrects_last_cache_record(self):
        emit = downloader.JobState.emit
        for boundary in ('listing_done', 'listing_cache_write'):
            with self.subTest(boundary=boundary):
                phases = []

                def interrupt(job, event, **fields):
                    emit(job, event, **fields)
                    if event == boundary and not phases:
                        phases.append(self.job()['phase'])
                        self.cancel()

                with patch.object(downloader.JobState, 'emit', interrupt):
                    code = self.batch(tag_include=['missing'], refresh_listing=True)
                self.assertEqual(phases, ['running'])
                self.assertEqual((code, self.job()['phase']), (4, 'cancelled'))
                self.assertFalse(self.meta()['complete'])
                events = [json.loads(line) for line in self.logger.events_path.read_text().splitlines()]
                events = [e for e in events if e['runId'] == self.job()['runId']]
                self.assertNotIn('run_done', [e['event'] for e in events])
                writes = [e for e in events if e['event'] == 'listing_cache_write']
                self.assertFalse(writes[-1]['complete'])
                self.assertEqual(len({e['key'] for e in writes}), 1)
                self.assertEqual(writes[-1]['pages'], self.meta()['pages'])
                self.assertEqual(writes[-1]['items'], self.meta()['items'])


def signal_fixture():
    from civitmatrix import stream_run

    mode, boundary = sys.argv[1:]
    root = Path(os.environ['TMPDIR'])
    registry = os.environ['CIVITMATRIX_LOCK_REGISTRY']
    case = JobTests()
    case.setUp()
    os.environ['CIVITMATRIX_LOCK_REGISTRY'] = registry
    case.logs, case.out = root / 'logs', root / 'out'
    case.logger = RunLogger(case.logs)
    case.logger.log = Mock()
    previous = signal.getsignal(signal.SIGINT)
    write = downloader.JobState._write
    shutdown = stream_run.ThreadPoolExecutor.shutdown
    started = threading.Event()
    finish = threading.Event()
    fired = False

    def interrupt():
        nonlocal fired
        fired = True
        (root / 'signalled').touch()
        signal.raise_signal(signal.SIGINT)
        if boundary in ('force', 'wait', 'shutdown'):
            signal.raise_signal(signal.SIGINT)

    def writing(job):
        if not fired and (boundary == 'initial' or (
            boundary in ('locked', 'force') and job._lock.locked() and 'lockPath' in job._data
        )):
            interrupt()
        write(job)

    def worker(*args, **kwargs):
        started.set()
        finish.wait(2)
        (root / 'worker-finished').touch()
        return 'ok'

    def waiting(*args, **kwargs):
        assert started.wait(1)
        if boundary == 'wait':
            interrupt()
        raise RuntimeError('unwind into executor shutdown')

    def closing(pool, *args, **kwargs):
        if boundary == 'shutdown':
            assert started.is_set()
            interrupt()
        return shutdown(pool, *args, **kwargs)

    try:
        with (patch.object(downloader.JobState, '_write', writing),
              patch.object(downloader, 'process_one', worker),
              patch.object(stream_run, 'wait', waiting),
              patch.object(stream_run.ThreadPoolExecutor, 'shutdown', closing)):
            code = case.batch(concurrency=2) if mode == 'batch' else case.heal()
            assert case.job()['phase'] == 'cancelled' and not case.fetch.called
            assert signal.getsignal(signal.SIGINT) is previous
            sys.exit(code)
    finally:
        if boundary in ('force', 'wait', 'shutdown'):
            (root / 'unwound').touch()
        finish.set()
        case.doCleanups()
