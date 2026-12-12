"""Offline control-plane tests: parse real requests, intercept all launches."""

import inspect
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr
from email.message import Message
from pathlib import Path
from unittest.mock import Mock, patch

from civitmatrix import cli, directories_config, downloader
from civitmatrix.ui import server

ROOT = Path(__file__).resolve().parents[1]


class Controls(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        enter = stack.enter_context
        self.root = Path(enter(tempfile.TemporaryDirectory()))
        enter(patch.dict(os.environ, HOME=str(self.root), TMPDIR=str(self.root),
                         CIVITMATRIX_LOCK_REGISTRY=str(self.root / 'locks'),
                         CIVITAI_API_KEY='fixture', WRITE_SWARM='1', clear=True))
        enter(patch.object(Path, 'cwd', return_value=self.root))
        enter(patch.object(cli, 'load_dotenv'))
        enter(patch.object(cli, 'CivitClient'))
        enter(patch.object(server, 'load_dotenv'))
        enter(patch.object(server, 'CivitClient'))
        enter(patch.object(cli.RunLogger, 'log'))
        self.batch = enter(patch.object(cli, 'run_batch', return_value=0))
        self.heal = enter(patch.object(cli, 'run_heal', return_value=0))
        self.ui = enter(patch.object(server, 'run_ui', return_value=0))
        enter(patch.object(server, '_run_proc', None))
        enter(patch.object(server, '_session_token', 'fixture'))
        enter(patch.object(server.time, 'sleep'))
        self.spawn = enter(patch.object(server.subprocess, 'Popen'))
        self.spawn.return_value.poll.return_value = None
        self.spawn.return_value.pid = 321
        self.response = enter(patch.object(server, '_json_response'))
        self.handler = object.__new__(server.Handler)
        self.paths = server._paths()
        self.paths['logs'].mkdir()

    def post(self, route, **body):
        raw = json.dumps(body).encode()
        self.handler.rfile = io.BytesIO(raw)
        self.handler.path = '/api/' + route
        self.handler.headers = Message()
        self.handler.headers['Content-Length'] = str(len(raw))
        self.handler.headers[server.SESSION_HEADER] = 'fixture'
        self.handler.do_POST()
        return self.response.call_args.args[2]

    def test_conflicting_modes_never_dispatch(self):
        for args in (['--cli', '--ui'], ['--ui', '--cli'], ['--ui', '--heal'], ['--dry-run', '--ui']):
            with self.subTest(args=args), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as err:
                    cli.main(args)
                self.assertEqual(err.exception.code, 2)
        self.ui.assert_not_called()
        self.batch.assert_not_called()
        self.heal.assert_not_called()

    def test_ui_only_and_cli_modes(self):
        for args in ([], ['--ui'], ['--no-open'], ['--ui', '--no-open'],
                     ['--no-open', '--ui'], ['--ui', '--ui', '--no-open']):
            with self.subTest(args=args):
                self.assertEqual(cli.main(args), 0)
                self.ui.assert_called_with(open_browser='--no-open' not in args)
        self.batch.assert_not_called()
        self.assertEqual(cli.main(['--cli']), 0)
        self.batch.assert_called_once()

    def test_powershell_ui_branch_precedes_implicit_cli(self):
        script = (ROOT / 'run.ps1').read_text(encoding='utf-8')
        self.assertTrue(script.isascii(), "Windows PowerShell 5.1 reads BOM-less scripts as ANSI")
        before = script.split('civitmatrix --cli @args')[0]
        self.assertIn('$args -contains "--ui"', before)
        self.assertIn('civitmatrix @args', before)

    def test_heal_skip_verify_disables_automatic_cleanup(self):
        for env_value, flags, cleanup in [('0', ['--skip-verify'], False), ('1', [], False),
                                           ('1', ['--no-skip-verify'], True)]:
            with self.subTest(flags=flags):
                os.environ['SKIP_VERIFY'] = env_value
                self.assertEqual(cli.main(['--cli', '--heal', *flags]), 0)
                self.assertIs(self.heal.call_args.kwargs['library_cleanup'], cleanup)

    def test_run_and_heal_use_form_options_over_environment(self):
        for route, runner in [('run', self.batch), ('heal', self.heal)]:
            for swarm in (False, True, None):
                with self.subTest(route=route, swarm=swarm):
                    server._run_proc = None
                    options = {} if swarm is None else {'writeSwarm': swarm}
                    result = self.post(route, type='Checkpoint', libraryCleanup=False,
                                       keepOldVersions=True, dryRun=True, downloadAll=True,
                                       refreshSidecars=True, allowDeletions=True, **options)
                    self.assertEqual(cli.main(result['argv']), 0)
                    args = runner.call_args.kwargs
                    self.assertEqual((args['library_cleanup'], args['keep_old_versions'],
                                      args['write_swarm'], args['dry_run'], args['allow_deletions']),
                                     (False, True, swarm is not False, True, False))
                    if route == 'heal':
                        self.assertTrue(args['refresh_sidecars'])

    def test_lora_seed_survives_save_without_replacing_root_or_saved_paths(self):
        custom = str(self.root / 'Custom LoRA')
        models = self.root / 'Models'
        os.environ.update(LORA_DIR=custom, MODELS_ROOT=str(models))
        path = self.paths['dirs']
        cfg = directories_config.load_directories(path)
        with self.subTest(seed=True):
            self.assertEqual(cfg['paths']['LORA'], custom)
        self.assertEqual(cfg['modelsRoot'], str(models))
        self.assertEqual(cfg['paths']['Checkpoint'], str(models / 'StableDiffusion'))
        with self.subTest(save=True):
            self.assertEqual(self.post('directories', **cfg)['paths']['LORA'], custom)
            self.assertIn('LORA_DIR=' + custom, (self.root / '.env').read_text(encoding='utf-8'))
        saved = str(self.root / 'Saved')
        path.write_text(json.dumps({'paths': {'LORA': saved}}), encoding='utf-8')
        self.assertEqual(directories_config.load_directories(path)['paths']['LORA'], saved)
        self.assertEqual(self.post('directories', paths={'VAE': 'other'})['paths']['LORA'], saved)
        self.assertEqual(os.environ['LORA_DIR'], saved)

    def failures(self):
        self.paths['failed'].write_text('{"modelId":1,"versionId":2,"retryable":true}\n', encoding='utf-8')

    def test_retry_does_not_resume_external_owner_before_child_admission(self):
        self.failures()
        pause = self.paths['logs'] / 'pause.request'
        pause.touch()
        self.spawn.return_value.poll.return_value = 3
        with patch.object(server, 'request_resume_cli') as resume:
            result = self.post('retry-failed', writeSwarm=False)
            self.assertEqual(result['exitCode'], 3)
            resume.assert_not_called()
        self.assertTrue(pause.exists())

    def test_retry_round_trip_from_admitted_job_without_manifest(self):
        self.failures()
        os.environ.update(MATCH_BASE_VERSION='0', RESUME_PARTIALS='0')
        body = dict(type='Checkpoint', baseModel='SDXL', format='GGUF', usersDeny='user',
                    minLikes=3, nsfw=False, baseOnly=True, keepOldVersions=True,
                    libraryCleanup=False, updateOnly=True, writeSwarm=False, dryRun=True,
                    downloadAll=False, selection=[{'modelId': 1, 'versionIds': [9]}])
        self.assertEqual(cli.main(self.post('run', **body)['argv']), 0)
        origin = self.batch.call_args.kwargs
        # Stop at the admitted metadata write. No real writer or transfer.
        job = Mock()
        job.set_meta.side_effect = StopIteration
        with patch.object(downloader, '_job') as context, self.assertRaises(StopIteration):
            context.return_value.__enter__.return_value = (job, Mock(), Mock())
            inspect.unwrap(downloader.run_batch)(**origin)
        meta = job.set_meta.call_args.kwargs
        self.assertNotIn('allowDeletions', meta)
        self.paths['job'].write_text(json.dumps(meta), encoding='utf-8')
        server._run_proc = None
        self.assertEqual(cli.main(self.post('retry-failed')['argv']), 0)
        actual = self.batch.call_args.kwargs
        for k in ('model_type', 'out_dir', 'base_model', 'file_format', 'match_base_version',
                  'users_deny', 'min_likes', 'nsfw', 'base_only', 'update_only', 'dry_run',
                  'keep_old_versions', 'library_cleanup', 'write_swarm'):
            with self.subTest(option=k):
                self.assertEqual(actual[k], origin[k])
        self.assertTrue(actual['retry_failed'])
        self.assertTrue(actual['resume'])
        self.assertIsNone(actual['selection_map'])

    def test_retry_prefers_later_cli_even_if_basic_fields_match(self):
        self.failures()
        result = self.post('run', type='LORA', baseModel='Anima', sort='Newest', format='GGUF',
                           downloadAll=True, updateOnly=True, dryRun=True)
        out = result['argv'][result['argv'].index('--out') + 1]
        self.spawn.return_value.poll.return_value = 0
        job = dict(outDir=out, modelType='LORA', baseModel='Anima', sort='Newest',
                   format='SafeTensor', matchBaseVersion=False, libraryCleanup=True,
                   keepOldVersions=True, updateOnly=False, dryRun=False, writeSwarm=True,
                   skipVerify=True, allowDeletions=True)
        self.paths['job'].write_text(json.dumps(job), encoding='utf-8')
        proc = Mock(pid=123)
        proc.poll.return_value = None
        self.spawn.return_value = proc
        self.assertEqual(cli.main(self.post('retry-failed', writeSwarm=False)['argv']), 0)
        args = self.batch.call_args.kwargs
        self.assertEqual(args['file_format'], 'SafeTensor')
        self.assertTrue(args['keep_old_versions'])
        for k in ('write_swarm', 'match_base_version', 'update_only', 'dry_run',
                  'skip_verify', 'library_cleanup', 'allow_deletions'):
            self.assertFalse(args[k], k)

    def test_retry_never_inherits_a_verification_opt_out(self):
        self.failures()
        os.environ['SKIP_VERIFY'] = '1'
        for skip in (False, True):
            with self.subTest(skip=skip):
                server._run_proc = None
                self.paths['job'].write_text(json.dumps(dict(outDir='weights', skipVerify=skip, libraryCleanup=True)),
                                             encoding='utf-8')
                self.assertEqual(cli.main(self.post('retry-failed')['argv']), 0)
                args = self.batch.call_args.kwargs
                self.assertFalse(args['skip_verify'])
                self.assertFalse(args['library_cleanup'])

    def test_cli_retry_of_ui_manifest_does_not_promote_dry_run(self):
        os.environ['MATCH_BASE_VERSION'] = '0'
        result = self.post('run', downloadAll=True, baseModel='SDXL', dryRun=True,
                           writeSwarm=False, updateOnly=True)
        argv = result['argv']
        manifest = argv[argv.index('--job-manifest') + 1]
        self.assertEqual(cli.main(['--cli', '--retry-failed', '--job-manifest', manifest]), 0)
        args = self.batch.call_args.kwargs
        self.assertTrue(args['dry_run'])
        self.assertTrue(args['update_only'])
        self.assertTrue(args['match_base_version'])
        self.assertFalse(args['write_swarm'])

    def test_legacy_retry_without_status_or_with_known_cli_destination(self):
        self.failures()
        fallback = self.root / 'LoRA'
        os.environ['LORA_DIR'] = str(fallback)
        for saved in (None, {'modelType': 'Checkpoint', 'outDir': 'weights', 'baseModel': 'SDXL',
                             'sort': 'Newest', 'libraryCleanup': True}):
            with self.subTest(saved=saved):
                server._run_proc = None
                if saved:
                    self.paths['job'].write_text(json.dumps(saved), encoding='utf-8')
                self.assertEqual(cli.main(self.post('retry-failed')['argv']), 0)
                args = self.batch.call_args.kwargs
                self.assertEqual(args['out_dir'], self.root / 'weights' if saved else fallback)
                self.assertEqual(args['model_type'], 'Checkpoint' if saved else 'LORA')
                self.assertEqual(args['library_cleanup'], bool(saved))
                self.assertFalse(args['allow_deletions'])

    def test_child_fallback_pins_launch_floor_and_skip_restriction_not_request_fields(self):
        self.failures()
        for floor, skip, current in ((50, True, 2), (40, False, 2), (0, False, 15)):
            with self.subTest(floor=floor, skip=skip, current=current):
                server._run_proc = None
                self.spawn.return_value.poll.side_effect = [None, 0, None]
                os.environ.update(DISK_FLOOR_GIB=str(floor), SKIP_VERIFY='yes' if skip else '0')
                argv = self.post('run', type='Checkpoint', downloadAll=True, libraryCleanup=True,
                                 diskFloorGib=999, skipVerify=not skip)['argv']
                self.assertEqual(cli.main(argv), 0)
                initial = self.batch.call_args.kwargs
                self.assertEqual((initial['disk_floor_gib'], initial['skip_verify']), (floor, skip))
                self.assertFalse(self.paths['job'].exists())
                os.environ.update(DISK_FLOOR_GIB=str(current), SKIP_VERIFY='0')
                retry = self.post('retry-failed', libraryCleanup=True, diskFloorGib=0, skipVerify=True)
                self.assertEqual(cli.main(retry['argv']), 0)
                args = self.batch.call_args.kwargs
                self.assertEqual((args['disk_floor_gib'], args['skip_verify'], args['library_cleanup']),
                                 (max(floor, current), False, not skip))
                saved = json.loads(Path(argv[argv.index('--job-manifest') + 1]).read_bytes())
                self.assertEqual((saved.get('diskFloorGib'), saved.get('skipVerify')), (floor, skip))

    def test_retry_with_only_child_manifest_keeps_ui_options(self):
        self.failures()
        os.environ['MATCH_BASE_VERSION'] = '0'
        self.post('run', type='Checkpoint', baseModel='SDXL', format='GGUF', downloadAll=True,
                  updateOnly=True, dryRun=True, keepOldVersions=True, libraryCleanup=False)
        self.spawn.return_value.poll.side_effect = [0, None]
        self.assertEqual(cli.main(self.post('retry-failed', writeSwarm=False)['argv']), 0)
        args = self.batch.call_args.kwargs
        for k in ('update_only', 'dry_run', 'keep_old_versions', 'match_base_version'):
            self.assertTrue(args[k], k)
        self.assertFalse(args['library_cleanup'])
        self.assertFalse(args['write_swarm'])
        self.assertEqual(args['file_format'], 'GGUF')

    def test_heal_is_not_a_source_of_batch_retry_options(self):
        self.failures()
        self.paths['job'].write_text(json.dumps(dict(mode='heal', outDir='unrelated', libraryCleanup=True)),
                                     encoding='utf-8')
        result = self.post('retry-failed')
        self.assertFalse(result['ok'])
        self.spawn.assert_not_called()

    def test_corrupt_status_does_not_borrow_stale_manifest(self):
        self.failures()
        self.post('run', downloadAll=True, type='Checkpoint')
        self.spawn.return_value.poll.side_effect = [0, None]
        self.paths['job'].write_text('{', encoding='utf-8')
        result = self.post('retry-failed')
        self.assertFalse(result['ok'])
        self.spawn.assert_called_once()

    def test_failed_child_cannot_supply_missing_batch_context(self):
        self.failures()
        for immediate in (True, False):
            with self.subTest(immediate=immediate):
                server._run_proc = None
                self.spawn.reset_mock()
                child = Mock(pid=51)
                child.poll.return_value = 3 if immediate else None
                self.spawn.return_value = child
                started = self.post('run', downloadAll=True, type='Checkpoint', format='GGUF')
                self.assertEqual(started['ok'], not immediate)
                child.poll.return_value = 3
                retry = Mock(pid=52)
                retry.poll.return_value = None
                self.spawn.return_value = retry
                self.assertFalse(self.post('retry-failed')['ok'])
                self.spawn.assert_called_once()
                self.paths['job'].write_text('{"outDir":"prior","format":"SafeTensor"}', encoding='utf-8')
                self.assertEqual(cli.main(self.post('retry-failed')['argv']), 0)
                self.assertEqual(self.batch.call_args.kwargs['out_dir'], self.root / 'prior')
                self.assertEqual(self.batch.call_args.kwargs['file_format'], 'SafeTensor')
                self.paths['job'].unlink()

    def test_maintenance_cannot_reset_batch_retry_to_ambient_defaults(self):
        self.failures()
        os.environ['LORA_DIR'] = str(self.root / 'Ambient')
        for initial, final in ((3, 3), (None, 3), (0, 0), (None, 0)):
            for steps in (('categorize',), ('categorize', 'categorize'), ('heal',)):
                with self.subTest(initial=initial, final=final, steps=steps):
                    server._run_proc = None
                    child = self.spawn.return_value = Mock(pid=51)
                    child.poll.return_value = initial
                    result = self.post('run', downloadAll=True, type='Checkpoint', format='GGUF',
                                       dryRun=True, updateOnly=True, keepOldVersions=True, libraryCleanup=False)
                    self.assertEqual(result['ok'], initial != 3)
                    child.poll.return_value = final
                    for route in steps:
                        self.spawn.return_value = Mock(pid=52)
                        self.spawn.return_value.poll.return_value = 0
                        self.assertTrue(self.post(route, dryRun=True, apply=False)['ok'])
                    self.spawn.reset_mock()
                    self.spawn.return_value = Mock(pid=53)
                    self.spawn.return_value.poll.return_value = None
                    self.assertFalse(self.post('retry-failed')['ok'])
                    self.spawn.assert_not_called()
                    # A published batch still wins over unrelated maintenance.
                    self.paths['job'].write_text('{"outDir":"known","dryRun":true}', encoding='utf-8')
                    self.assertEqual(cli.main(self.post('retry-failed')['argv']), 0)
                    self.assertEqual(self.batch.call_args.kwargs['out_dir'], self.root / 'known')
                    self.assertTrue(self.batch.call_args.kwargs['dry_run'])
                    self.paths['job'].unlink()

    def test_successful_child_needs_its_intact_batch_manifest(self):
        self.failures()
        self.spawn.return_value.poll.return_value = 0
        self.assertTrue(self.post('run', downloadAll=True, type='Checkpoint', dryRun=True,
                                  updateOnly=True, format='GGUF')['ok'])
        argv = self.spawn.call_args.args[0]
        path = Path(argv[argv.index('--job-manifest') + 1])
        original = path.read_bytes()
        partial = json.loads(original)
        del partial['dryRun']
        for content in (None, '{', '{}', '{"outDir":" "}', json.dumps(partial)):
            with self.subTest(content=content):
                if content is None:
                    path.unlink()
                else:
                    path.write_text(content, encoding='utf-8')
                self.assertFalse(self.post('retry-failed')['ok'])
                self.spawn.assert_called_once()
        path.write_bytes(original)
        self.assertTrue(self.post('retry-failed')['ok'])
        # A successful retry also carries a snapshot, unlike maintenance.
        self.spawn.return_value = Mock(pid=54)
        self.spawn.return_value.poll.return_value = None
        self.assertEqual(cli.main(self.post('retry-failed')['argv']), 0)
        self.assertTrue(self.batch.call_args.kwargs['dry_run'])
        self.assertTrue(self.batch.call_args.kwargs['update_only'])
        self.assertEqual(self.batch.call_args.kwargs['file_format'], 'GGUF')

    def test_destinationless_legacy_retry_is_not_itself_a_batch_destination(self):
        self.failures()
        self.spawn.return_value.poll.return_value = 0
        self.assertTrue(self.post('retry-failed')['ok'])
        self.assertFalse(self.post('retry-failed')['ok'])
        self.spawn.assert_called_once()

    def test_present_but_incomplete_job_never_falls_back_to_defaults(self):
        self.failures()
        early = dict(runId='startup', phase='error', counts={}, current=None, lockPath='locks')
        cases = [{}, early, {'outDir': 'somewhere', 'mode': 'other'}]
        for value in (None, '', '  ', 'bad\x00name', True, ['wrong']):
            cases.append(dict(early, outDir=value))
        for saved in cases:
            with self.subTest(saved=saved):
                server._run_proc = None
                self.paths['job'].write_text(json.dumps(saved), encoding='utf-8')
                self.assertFalse(self.post('retry-failed')['ok'])
        self.spawn.assert_not_called()

    def retry_file(self, **job):
        server._run_proc = None
        self.failures()
        self.paths['job'].write_text(json.dumps(dict(outDir='weights', **job)), encoding='utf-8')
        argv = self.post('retry-failed')['argv']
        return Path(argv[argv.index('--job-manifest') + 1])

    def test_generated_retry_is_not_a_catalog_or_a_verification_opt_out(self):
        path = self.retry_file(libraryCleanup=True)
        base = ['--cli', '--job-manifest', str(path)]
        for extra in ([], ['--retry-failed', '--skip-verify'], ['--retry-failed', '--allow-deletions'],
                      ['--retry-failed', '--heal'], ['--retry-failed', '--no-resume-partials']):
            with self.subTest(extra=extra):
                self.assertEqual(cli.main(base + extra), 2)
        os.environ.update(SKIP_VERIFY='1', RESUME_PARTIALS='0')
        self.assertEqual(cli.main([*base, '--retry-failed']), 0)
        args = self.batch.call_args.kwargs
        self.assertTrue(args['retry_failed'])
        self.assertFalse(args['skip_verify'])
        self.assertTrue(args['resume'])
        self.assertFalse(args['library_cleanup'])
        self.assertFalse(args['allow_deletions'])
        self.assertEqual(self.batch.call_count, 1)
        self.heal.assert_not_called()

    def test_invalid_retry_markers_fail_closed(self):
        path = self.retry_file()
        data = json.loads(path.read_text(encoding='utf-8'))
        self.assertIs(data.get('retryOnly'), True)
        for bad in (False, 1, None, 'true', [], {}):
            path.write_text(json.dumps(dict(data, retryOnly=bad)), encoding='utf-8')
            for extra in ([], ['--retry-failed']):
                self.assertEqual(cli.main(['--cli', '--job-manifest', str(path), *extra]), 2)
        self.batch.assert_not_called()

    def test_retry_keeps_strictest_disk_floor_including_replay(self):
        for saved, current, replay, expected in [(50, 2, 0, 50), (0, 15, 2, 15), (3, 4, 20, 20),
                                                  (0, 0, 0, 0), (-1, 2, 2, 2), ('bad', 4, 4, 4)]:
            with self.subTest(saved=saved, current=current, replay=replay):
                os.environ['DISK_FLOOR_GIB'] = str(current)
                path = self.retry_file(diskFloorGib=saved)
                argv = self.spawn.call_args.args[0][3:]
                self.assertEqual(cli.main(argv), 0)
                self.assertEqual(self.batch.call_args.kwargs['disk_floor_gib'],
                                 max(current, saved if isinstance(saved, int) else 0))
                os.environ['DISK_FLOOR_GIB'] = str(replay)
                self.assertEqual(cli.main(['--cli', '--retry-failed', '--job-manifest', str(path),
                                           '--disk-floor-gib', '0']), 0)
                self.assertEqual(self.batch.call_args.kwargs['disk_floor_gib'], expected)
        os.environ['DISK_FLOOR_GIB'] = '20'
        self.assertEqual(cli.main(['--cli', '--disk-floor-gib', '0']), 0)
        self.assertEqual(self.batch.call_args.kwargs['disk_floor_gib'], 0)

    def test_partial_save_uses_new_root_without_freezing_generated_defaults(self):
        old = self.root / 'Old'
        new = self.root / 'New'
        custom = str(self.root / 'Custom')
        os.environ.update(MODELS_ROOT=str(old), LORA_DIR='env')
        path = self.paths['dirs']
        path.write_text(json.dumps({'paths': {'LORA': custom}}), encoding='utf-8')
        for body in (dict(modelsRoot=str(new), paths={'VAE': 'vae'}), dict(paths={'UNet': 'unet'})):
            saved = self.post('directories', **body)
            for cfg in (saved, directories_config.load_directories(path)):
                self.assertEqual(cfg['modelsRoot'], str(new))
                self.assertEqual(cfg['paths']['Checkpoint'], str(new / 'StableDiffusion'))
                self.assertEqual(cfg['paths']['LORA'], custom)
                self.assertEqual(cfg['paths']['VAE'], 'vae')
            self.assertNotIn('Checkpoint', json.loads(path.read_text(encoding='utf-8'))['paths'])
        self.assertEqual(cli.main(self.post('heal', type='Checkpoint')['argv']), 0)
        self.assertEqual(self.heal.call_args.kwargs['out_dir'], new / 'StableDiffusion')

    def test_spawn_distinguishes_immediate_exit_from_ongoing_process(self):
        self.failures()
        for route in ('run', 'heal', 'retry-failed', 'categorize'):
            for exit_code in (None, 3, 0):
                with self.subTest(route=route, exit_code=exit_code):
                    server._run_proc = None
                    self.spawn.return_value.poll.return_value = exit_code
                    result = self.post(route, downloadAll=True, dryRun=True)
                    self.assertEqual(result['ok'], exit_code != 3)
                    self.assertEqual(result.get('exitCode'), exit_code)
                    self.assertEqual(self.status()['uiRunAlive'], exit_code is None)
                    if exit_code == 0:
                        self.assertNotIn('logTail', result)
                        self.assertNotIn('error', result)
                        self.assertNotIn('Retrying', result.get('message', ''))
                    if exit_code == 3:
                        self.assertIn('error', result)

    def test_fast_completed_run_retains_successful_child_fallback(self):
        self.failures()
        self.spawn.return_value.poll.side_effect = [0, 0, None]
        self.assertTrue(self.post('run', downloadAll=True, dryRun=True, format='GGUF')['ok'])
        self.assertEqual(cli.main(self.post('retry-failed')['argv']), 0)
        self.assertTrue(self.batch.call_args.kwargs['dry_run'])
        self.assertEqual(self.batch.call_args.kwargs['file_format'], 'GGUF')

    def status(self):
        self.handler._api_get('/api/status', {})
        return self.response.call_args.args[2]

    def test_categorize_reports_fast_and_delayed_exit_independent_of_job(self):
        stale = {'phase': 'done', 'runId': 'previous'}
        self.paths['job'].write_text(json.dumps(stale), encoding='utf-8')
        for immediate in (True, False):
            for code in (0, 3):
                with self.subTest(immediate=immediate, code=code):
                    server._run_proc = None
                    proc = self.spawn.return_value
                    proc.poll.return_value = code if immediate else None
                    result = self.post('categorize', apply=False)
                    self.assertEqual(result['ok'], not immediate or code == 0)
                    if immediate:
                        self.assertEqual(result['exitCode'], code)
                    else:
                        self.assertIsNone(result.get('exitCode'))
                        pending = self.status()
                        self.assertTrue(pending['uiRunAlive'])
                        self.assertIsNone(pending.get('categorize', {}).get('exitCode'))
                        proc.poll.return_value = code
                    status = self.status()
                    self.assertFalse(status['uiRunAlive'])
                    self.assertEqual(status.get('categorize'), {'pid': 321, 'exitCode': code, 'apply': False})
                    self.assertEqual(json.loads(self.paths['job'].read_text(encoding='utf-8')), stale)
                    self.assertEqual(self.status()['categorize'], status['categorize'])
                    self.assertNotIn('--apply', self.spawn.call_args.args[0])

    def test_new_cli_job_is_not_hidden_by_old_categorize_exit(self):
        self.spawn.return_value.poll.return_value = 0
        self.post('categorize', apply=True)
        self.assertTrue(self.status()['categorize']['apply'])
        self.paths['job'].write_text('{"phase":"running","runId":"next"}', encoding='utf-8')
        status = self.status()
        self.assertIsNone(status['categorize'])
        self.assertEqual(status['job']['phase'], 'running')

    def test_categorize_does_not_apply_truthy_strings(self):
        self.post('categorize', apply='false')
        self.assertNotIn('--apply', self.spawn.call_args.args[0])


class BrowserControls(unittest.TestCase):
    @unittest.skipUnless(shutil.which('node'), 'Node.js unavailable for offline DOM tests')
    def test_javascript_controls(self):
        result = subprocess.run(['node', str(ROOT / 'tests/ui_integrity.js')], cwd=ROOT,
                                capture_output=True, text=True, encoding='utf-8', timeout=20)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
