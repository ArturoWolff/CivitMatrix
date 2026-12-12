"""Exercise transport boundaries without a live service or model library."""

import json
import os
import signal
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import requests
from blake3 import blake3

from civitmatrix.client import CivitClient, DownloadIntegrityError
from civitmatrix.download_one import process_one
from civitmatrix.downloader import run_batch
from civitmatrix.http_policy import OriginMismatch
from civitmatrix.indexer import (
    LocalInstallIdentities, file_binding, load_local_index, load_local_install_identities,
    load_local_model_max_versions,
)
from civitmatrix.job_state import JobState
from civitmatrix.logging_io import RunLogger
from civitmatrix.listing_cache import ListingCacheWriter, iter_cached_models, make_cache_key, probe_cache
from civitmatrix.rate_limit import BandwidthLimiter
from civitmatrix.sm_sidecars import build_swarm_json
from civitmatrix.verify_blake3 import verify_weight_blake3


class RateTests(unittest.TestCase):
    def test_oversized_request_charges_shared_bucket(self):
        now = 0.0

        def advance(seconds):
            nonlocal now
            now += seconds
            self.assertLess(now, 5, "stalled waiting for more than bucket capacity")

        with patch("civitmatrix.rate_limit.time.monotonic", lambda: now), \
                patch("civitmatrix.rate_limit.time.sleep", advance):
            limiter = BandwidthLimiter(512 * 1024)
            limiter.acquire(1024 * 1024)
            self.assertAlmostEqual(now, 1)
            limiter.acquire(512 * 1024)
            self.assertAlmostEqual(now, 2)


def response(body, status=200, headers=None):
    result = MagicMock(status_code=status, headers=headers or {})
    result.__enter__.return_value = result
    result.iter_content.return_value = [body]
    return result


class TransportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dest = self.root / "foo.safetensors"
        self.partial = self.root / "foo.safetensors.partial"
        self.info = self.root / "foo.cm-info.json"
        self.url = "https://cdn.invalid/file"
        self.client = CivitClient("https://api.invalid", "")
        self.client.session = Mock()
        self.client.download_session = Mock()
        self.get = self.client.download_session.get
        sleep = patch("civitmatrix.client.time.sleep")
        sleep.start()
        self.addCleanup(sleep.stop)

    def download(self, **kwargs):
        self.client.download(self.url, self.dest, max_retries=1, cli_progress=False, **kwargs)

    def test_empty_body_never_publishes(self):
        self.dest.write_bytes(b"old")
        for headers in ({}, {"Content-Length": "0"}):
            with self.subTest(headers=headers):
                self.get.return_value = response(b"", headers=headers)
                with self.assertRaises(DownloadIntegrityError):
                    self.download()
                self.assertEqual(self.dest.read_bytes(), b"old")

    def test_unsafe_partials_are_not_used(self):
        victim = self.root / "victim"
        for kind in ("symlink", "dangling", "hardlink", "directory"):
            for resume in (True, False):
                with self.subTest(kind=kind, resume=resume):
                    self.partial.unlink(missing_ok=True)
                    self.dest.unlink(missing_ok=True)
                    (self.root / "absent").unlink(missing_ok=True)
                    victim.write_bytes(b"abc")
                    try:
                        if kind == "directory":
                            self.partial.mkdir()
                        elif kind == "hardlink":
                            self.partial.hardlink_to(victim)
                        else:
                            self.partial.symlink_to(victim if kind == "symlink" else self.root / "absent")
                    except OSError as exc:
                        self.skipTest(str(exc))
                    self.get.return_value = (response(b"def", 206, {"Content-Range": "bytes 3-5/6"})
                                             if resume and kind in ("symlink", "hardlink")
                                             else response(b"new"))
                    self.get.reset_mock()
                    try:
                        with self.assertRaises(OSError):
                            self.download(resume=resume)
                        self.get.assert_not_called()
                        self.assertEqual(victim.read_bytes(), b"abc")
                        self.assertFalse((self.root / "absent").exists())
                        self.assertFalse(self.dest.exists())
                        self.partial.lstat()
                    finally:
                        if kind == "directory":
                            self.partial.rmdir()

    def test_partial_swapped_during_request_is_not_written(self):
        victim = self.root / "victim"
        victim.write_bytes(b"old")

        def swap(*args, **kwargs):
            self.partial.unlink(missing_ok=True)
            try:
                self.partial.symlink_to(victim)
            except OSError as exc:
                self.skipTest(str(exc))
            return response(b"def", 206, {"Content-Range": "bytes 3-5/6"}) if resume else response(b"new")

        self.get.side_effect = swap
        for resume in (False, True):
            with self.subTest(resume=resume):
                self.partial.unlink(missing_ok=True)
                if resume:
                    self.partial.write_bytes(b"abc")
                with self.assertRaises(OSError):
                    self.download(resume=resume)
                self.assertEqual(victim.read_bytes(), b"old")
                self.assertTrue(self.partial.is_symlink())

    def test_retry_does_not_adopt_a_late_partial(self):
        def arrive(*args):
            self.partial.write_bytes(b"foreign")

        for resume in (False, True):
            with self.subTest(resume=resume), patch("civitmatrix.client.time.sleep", arrive):
                self.partial.unlink(missing_ok=True)
                self.get.reset_mock()
                self.get.side_effect = [requests.ConnectionError(), response(b"good")]
                with self.assertRaises(OSError):
                    self.client.download(self.url, self.partial, resume=resume, stage_only=True,
                                         max_retries=2, cli_progress=False)
                self.get.assert_called_once()
                self.assertEqual(self.partial.read_bytes(), b"foreign")

    def test_partial_replaced_before_publication_is_preserved(self):
        result = response(b"data")
        self.get.return_value = result

        def swap(*args):
            replacement = self.root / "other"
            replacement.write_bytes(b"mine")
            replacement.replace(self.partial)
            return False

        result.__exit__.side_effect = swap
        with self.assertRaises(OSError):
            self.download()
        self.assertEqual(self.partial.read_bytes(), b"mine")
        self.assertFalse(self.dest.exists())

    def test_foreign_partial_survives_integrity_cleanup(self):
        result = response(b"short", headers={"Content-Length": "100"})
        self.get.return_value = result

        def swap(*args):
            other = self.root / "other"
            other.write_bytes(b"foreign")
            other.replace(self.partial)
            return False

        result.__exit__.side_effect = swap
        with self.assertRaises((OSError, DownloadIntegrityError)):
            self.download()
        self.assertTrue(self.partial.exists())
        self.assertEqual(self.partial.read_bytes(), b"foreign")

    def process(self, digest=None, images=None, **kwargs):
        file = {"name": self.dest.name, "downloadUrl": self.url,
                "hashes": {} if digest is None else {"BLAKE3": digest}}
        version = {"id": 2, "baseModel": "Anima", "files": [file], "images": images or []}
        model = {"id": 1, "name": "Foo", "modelVersions": [version]}
        with patch("civitmatrix.download_progress.DownloadProgress._print_cli"):
            return process_one(self.client, model, self.root, set(), set(), set(), Mock(),
                               base_model="Anima", match_base_version=False, dry_run=False, **kwargs)

    def test_resume_requires_verifiable_digest(self):
        digest = blake3(b"abcdef").hexdigest()

        def serve(url, *, headers, **kwargs):
            if "Range" in headers:
                return response(b"def", 206, {"Content-Range": "bytes 3-5/6"})
            return response(b"abcdef")

        self.get.side_effect = serve
        for advertised, skip, resume in ((None, False, False), (digest, True, False),
                                         ("AA", False, False), ("Z" * 64, False, False),
                                         (digest, False, True)):
            with self.subTest(advertised=advertised, skip=skip):
                self.get.reset_mock()
                self.dest.unlink(missing_ok=True)
                self.info.unlink(missing_ok=True)
                self.partial.write_bytes(b"abc" if resume else b"bad")
                result = self.process(advertised, skip_verify=skip)
                headers = self.get.call_args_list[0].kwargs["headers"]
                self.assertEqual(headers.get("Range"), "bytes=3-" if resume else None)
                if advertised in (digest, None):
                    self.assertEqual(result, "ok")
                    self.assertEqual(self.dest.read_bytes(), b"abcdef")

    def test_precommit_failures_leave_previous_bundle_alone(self):
        for error, status in ((PermissionError(), "forbidden"), (FileNotFoundError(), "not_found"),
                              (OSError(), "error")):
            with self.subTest(status=status):
                self.dest.unlink(missing_ok=True)
                self.info.unlink(missing_ok=True)

                def fail(*args, **kwargs):
                    self.dest.write_bytes(b"unrelated")
                    self.info.write_bytes(b"{}")
                    raise error

                self.get.side_effect = fail
                self.assertEqual(self.process(), status)
                self.assertTrue(self.dest.exists() and self.info.exists())
                self.assertEqual(self.dest.read_bytes(), b"unrelated")
                self.assertEqual(self.info.read_bytes(), b"{}")

    def test_no_empty_install_from_batch_client(self):
        with patch.object(self.client, "download", side_effect=lambda url, dest, **kw: dest.touch()):
            self.assertEqual(self.process(), "error")
        self.assertFalse(self.info.exists())
        self.assertFalse(self.dest.exists())

    def test_replaced_weight_is_not_deleted_on_verification_failure(self):
        self.get.return_value = response(b"download")

        def swap(*args, **kwargs):
            other = self.root / "other"
            other.write_bytes(b"foreign")
            other.replace(self.dest)
            self.partial.write_bytes(b"other partial")
            return "fail", None, "mismatch"

        with patch("civitmatrix.download_one.verify_weight_blake3", side_effect=swap):
            self.assertEqual(self.process("A" * 64), "error")
        self.assertEqual(self.dest.read_bytes(), b"foreign")
        self.assertEqual(self.partial.read_bytes(), b"other partial")
        self.get.assert_called_once()

    def test_batch_preview_uses_private_staging(self):
        tmp = self.root / "foo.preview.download"
        partial = self.root / "foo.preview.download.partial"
        victim = self.root / "victim"
        victim.write_bytes(b"mine")
        tmp.write_bytes(b"other preview")
        try:
            partial.symlink_to(victim)
        except OSError as exc:
            self.skipTest(str(exc))
        self.get.side_effect = [response(b"weight"), response(b"GIF89a")]
        self.assertEqual(self.process(images=[{"url": self.url}]), "ok")
        final = self.root / "foo.preview.gif"
        self.assertTrue(final.exists())
        self.assertEqual(final.read_bytes(), b"GIF89a")
        self.assertEqual(victim.read_bytes(), b"mine")
        self.assertTrue(partial.is_symlink())
        self.assertEqual(tmp.read_bytes(), b"other preview")

    def test_failed_verification_preserves_unowned_preview_temp(self):
        tmp = self.root / "foo.preview.download"
        tmp.write_bytes(b"other preview")
        self.get.return_value = response(b"wrong payload")
        self.assertEqual(self.process("A" * 64), "verify_fail")
        self.assertTrue(tmp.exists())
        self.assertEqual(tmp.read_bytes(), b"other preview")
        self.assertFalse(self.dest.exists())

    def test_opt_in_swarm_does_not_write_through_link(self):
        victim = self.root / "victim"
        victim.write_bytes(b"mine")
        swarm = self.root / "foo.swarm.json"
        self.get.return_value = response(b"weight")
        self.assertEqual(self.process(), "ok")
        self.assertFalse(swarm.exists())
        self.dest.unlink()
        self.info.unlink()
        try:
            swarm.symlink_to(victim)
        except OSError as exc:
            self.skipTest(str(exc))
        swarm.unlink()

        def arrive(*args, **kwargs):
            swarm.symlink_to(victim)
            return build_swarm_json(*args, **kwargs)

        with patch("civitmatrix.download_one.build_swarm_json", side_effect=arrive):
            result = self.process(write_swarm=True)
        self.assertEqual(victim.read_bytes(), b"mine")
        self.assertTrue(swarm.is_symlink())
        self.assertEqual(result, "error")
        swarm.unlink()
        self.dest.unlink(missing_ok=True)
        self.info.unlink(missing_ok=True)
        self.assertEqual(self.process(write_swarm=True), "ok")
        self.assertEqual(json.loads(swarm.read_text())["modelspec.title"], "Foo")

    def test_matching_malformed_digest_is_not_a_skip_proof(self):
        file = {"id": 3, "name": self.dest.name, "downloadUrl": self.url,
                "hashes": {"BLAKE3": "AA"}, "metadata": {"format": "SafeTensor"}}
        model = {"id": 1, "type": "LORA", "creator": {"username": "artist"},
                 "modelVersions": [{"id": 2, "baseModel": "Anima", "files": [file]}]}
        self.get.return_value = response(b"wrong")
        index = LocalInstallIdentities()
        args = self.client, model, self.root, set(), set(), set(), Mock()
        with patch("civitmatrix.download_progress.DownloadProgress._print_cli"):
            self.assertEqual(process_one(*args, base_model="Anima", match_base_version=False,
                                         dry_run=False, skip_verify=True, local_install_identities=index), "ok")
        status = process_one(*args, base_model="Anima", match_base_version=False,
                             dry_run=True, local_install_identities=index)
        self.assertEqual(status, "dry_run")

    def test_untouched_partial_is_not_a_fresh_download(self):
        self.partial.write_bytes(b"old")
        with patch.object(self.client, "download", return_value=None):
            self.assertEqual(self.process(), "error")
        self.assertEqual(self.partial.read_bytes(), b"old")
        self.assertFalse(self.dest.exists())
        self.assertFalse(self.info.exists())

    def test_preexisting_weight_is_not_a_download(self):
        self.dest.write_bytes(b"old")
        self.info.write_bytes(b"{}")
        with patch.object(self.client, "download"):
            result = self.process("A" * 64)
        self.assertTrue(self.dest.exists())
        self.assertEqual(self.dest.read_bytes(), b"old")
        self.assertEqual(self.info.read_bytes(), b"{}")
        self.assertEqual(result, "error")

    def test_link_added_while_waiting_for_bandwidth(self):
        self.partial.write_bytes(b"abc")
        self.get.return_value = response(b"def", 206, {"Content-Range": "bytes 3-5/6"})
        alias = self.root / "alias"

        def link(_):
            try:
                alias.hardlink_to(self.partial)
            except OSError as exc:
                self.skipTest(str(exc))

        with patch.object(self.client.rate_limiter, "acquire", side_effect=link):
            with self.assertRaises(OSError):
                self.download()
        self.assertEqual(alias.read_bytes(), b"abc")
        self.assertFalse(self.dest.exists())


class PageTests(unittest.TestCase):
    def setUp(self):
        self.client = CivitClient("https://api.invalid", "")
        self.models = self.client.base_url + "/api/v1/models"
        sleep = patch("civitmatrix.client.time.sleep")
        sleep.start()
        self.addCleanup(sleep.stop)

    def test_invalid_page_does_not_reach_consumers(self):
        for page in ({}, {"items": None}, {"items": {}}, {"items": [1]},
                     {"items": [], "metadata": []}, {"items": [], "metadata": {"nextPage": 0}},
                     {"items": [], "metadata": {"nextCursor": {}}}):
            with self.subTest(page=page), patch.object(self.client, "get_json", return_value=page):
                callback = Mock()
                with self.assertRaises(ValueError):
                    list(self.client.iter_models(on_page=callback))
                callback.assert_not_called()
        for page in ({"items": []}, {"items": [], "metadata": {"nextPage": None}}):
            with patch.object(self.client, "get_json", return_value=page):
                self.assertEqual(list(self.client.iter_models()), [])

    def test_cycle_stops_before_repeating_requests_or_items(self):
        for key, value in (("nextPage", self.models + "?page=2"), ("nextCursor", "abc")):
            page = {"items": [{"id": 1}], "metadata": {key: value}}
            with self.subTest(key=key), patch.object(self.client, "get_json", side_effect=[page, page, {}]) as get:
                callback = Mock()
                models = self.client.iter_models(on_page=callback)
                self.assertEqual(next(models), {"id": 1})
                with self.assertRaises(ValueError):
                    next(models)
                self.assertEqual(get.call_count, 2)
                callback.assert_called_once()
        page = {"items": [], "metadata": {"nextPage": "https://elsewhere.invalid"}}
        with patch.object(self.client, "get_json", return_value=page) as get:
            with self.assertRaises(OriginMismatch):
                list(self.client.iter_models())
            get.assert_called_once()

    def test_prepared_dot_segment_cycle_does_not_repeat_requests(self):
        self.client.session.trust_env = False
        paths = []

        def send(session, request, **kwargs):
            paths.append(request.path_url)
            result = requests.Response()
            result.status_code = 200
            again = "https://api.invalid/api/./v1/models?nsfw=true&limit=100&sort=Highest+Rated"
            result._content = json.dumps({"items": [{"id": 1}], "metadata": {"nextPage": again}}).encode()
            return result

        callback = Mock()
        yielded = []
        with patch.object(requests.Session, "send", send), self.assertRaises(ValueError):
            yielded.extend(self.client.iter_models(on_page=callback))
        self.assertEqual(paths, ["/api/v1/models?nsfw=true&limit=100&sort=Highest+Rated"])
        callback.assert_not_called()
        self.assertEqual(yielded, [])

    def test_cycle_back_to_initial_request(self):
        again = self.models + "?sort=Highest%20Rated&limit=100&nsfw=true#fragment"
        page = {"items": [{"id": 1}], "metadata": {"nextPage": again}}
        with patch.object(self.client, "get_json", return_value=page) as get:
            with self.assertRaises(ValueError):
                next(self.client.iter_models())
            get.assert_called_once()


class CacheTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.query: dict = dict(base_url="https://api.invalid", base_model="Anima",
                                model_type="LORA", sort="Newest", nsfw=True)
        fields = dict(baseUrl="https://api.invalid", baseModel="Anima", modelType="LORA",
                      sort="Newest", nsfw=True)
        self.writer = ListingCacheWriter(self.root, key=make_cache_key(**self.query), key_fields=fields)
        self.writer.begin()
        self.writer.append_page(page=1, next_page=None, items=[{"id": 1}])
        self.meta = self.writer.finalize(complete=True)
        self.rows = self.writer.jsonl_path

    def probe(self):
        return probe_cache(self.root, **self.query)[0]

    def test_truncation_and_false_counts_are_corrupt(self):
        self.assertEqual(self.probe(), "ok")
        for changes in ({"pages": 2}, {"items": 2}, {"pages": True}, {"items": 1.0},
                        {"complete": "true"}, {"items": None}):
            with self.subTest(changes=changes):
                self.writer.meta_path.write_text(json.dumps({**self.meta, **changes}))
                self.assertEqual(self.probe(), "corrupt")
        self.writer.meta_path.write_text(json.dumps(self.meta))
        self.rows.write_text("")
        self.assertEqual(self.probe(), "corrupt")

    def test_bad_rows_cannot_be_replayed(self):
        good = {"page": 1, "nextPage": None, "items": [{"id": 1}]}
        for row in ({**good, "page": 2}, {**good, "page": True}, {**good, "items": [None]},
                    {**good, "nextPage": []}, {"page": 1, "nextPage": None}, {**good, "items": None}):
            with self.subTest(row=row):
                self.rows.write_text(json.dumps(row) + "\n")
                self.assertEqual(self.probe(), "corrupt")
                with self.assertRaises(ValueError):
                    list(iter_cached_models(self.rows))
        self.writer.begin()
        self.writer.append_page(page=1, next_page=None, items=[])
        self.writer.finalize(complete=True)
        self.assertEqual(self.probe(), "ok")
        self.assertEqual(list(iter_cached_models(self.rows)), [])

    def test_truncation_after_probe_is_not_an_empty_listing(self):
        self.assertEqual(self.probe(), "ok")
        self.rows.write_text("")
        with self.assertRaises(ValueError):
            list(iter_cached_models(self.rows))

    def test_failed_invalidation_does_not_truncate(self):
        old = self.rows.read_bytes()
        with patch.object(self.writer, "_write_meta", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.writer.begin()
        self.assertEqual(self.rows.read_bytes(), old)
        self.assertEqual(self.probe(), "ok")

    def test_complete_marker_needs_terminal_page(self):
        self.writer.begin()
        self.writer.append_page(page=1, next_page="https://api.invalid/page2", items=[])
        self.writer.finalize(complete=True)
        self.assertEqual(self.probe(), "corrupt")

    def test_cache_refresh_does_not_truncate_a_link_target(self):
        victim = self.root / "victim"
        victim.write_bytes(b"mine")
        self.rows.unlink()
        try:
            self.rows.symlink_to(victim)
        except OSError as exc:
            self.skipTest(str(exc))
        try:
            self.writer.begin()
        except OSError:
            pass
        else:
            self.writer.finalize(complete=False)
        self.assertEqual(victim.read_bytes(), b"mine")


class BatchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.client = CivitClient("https://api.invalid", "")
        for session in (self.client.session, self.client.download_session):
            session.trust_env = False
            self.addCleanup(session.close)
        self.addCleanup(signal.signal, signal.SIGINT, signal.getsignal(signal.SIGINT))
        self.digest = blake3(b"good").hexdigest()
        self.by_hash = False
        self.file = {"id": 3, "name": "foo.safetensors", "downloadUrl": "https://cdn.invalid/weight",
                     "metadata": {"format": "SafeTensor"}, "hashes": {"BLAKE3": self.digest}}
        self.version = {"id": 2, "baseModel": "Anima", "files": [self.file]}
        self.model = {"id": 1, "name": "Foo", "type": "LORA", "creator": {"username": "alice"},
                      "modelVersions": [self.version]}
        self.reset_output("out")

    def reset_output(self, name):
        self.out = self.root / name
        self.out.mkdir()
        self.dest = self.out / self.file["name"]
        self.partial = self.out / "foo.safetensors.partial"
        self.info = self.out / "foo.cm-info.json"
        self.swarm = self.out / "foo.swarm.json"
        self.preview = self.out / "foo.preview.png"
        self.logger = RunLogger(self.root / (name + "-logs"))
        self.gets = []
        self.events = []

    def batch(self, *, body=b"good", hook=None, copies=1, fail_report=None, expected_exit=0, **kwargs):
        def fire(point):
            self.events.append(point)
            if hook:
                hook(point)
            if point == fail_report and self.events.count(point) == 1:
                raise OSError("report storage full")

        append = self.logger.append_jsonl

        def observe_append(path, row):
            if path == self.logger.manifest_path:
                fire("manifest")
            return append(path, row)

        emit = JobState.emit

        def observe(job, event, **fields):
            fire(event)
            return emit(job, event, **fields)

        def send(session, request, **options):
            result = requests.Response()
            result.status_code = 200
            result._content_consumed = True
            result._content = b""
            if request.method == "HEAD":
                return result
            if request.path_url.startswith("/api/v1/models?"):
                fire("listing")
                result._content = json.dumps({"items": [self.model] * copies}).encode()
            elif request.path_url == "/api/v1/models/1":
                result._content = json.dumps(self.model).encode()
            elif request.path_url == "/weight":
                self.gets.append(request.headers.get("Range"))
                fire("weight")
                if self.gets[-1] == "bytes=2-":
                    result.status_code = 206
                    result.headers["Content-Range"] = "bytes 2-3/4"
                    result._content = body[2:]
                else:
                    result._content = body
            elif request.path_url == "/preview":
                fire("preview")
                result._content = b"GIF89a"
            elif request.path_url.startswith("/api/v1/model-versions/by-hash/") and self.by_hash:
                fire("lookup")
                result._content = json.dumps({**self.version, "modelId": 1}).encode()
            else:
                result.status_code = 404
            return result

        with (patch.dict(os.environ, CIVITMATRIX_LOCK_REGISTRY=str(self.root / "locks")),
              patch.object(requests.Session, "send", send), patch.object(JobState, "emit", observe),
              patch.object(self.logger, "append_jsonl", observe_append),
              patch.object(self.logger, "log") as log, patch("civitmatrix.client.time.sleep"),
              patch("civitmatrix.download_progress.DownloadProgress._print_cli")):
            result = run_batch(client=self.client, out_dir=self.out, logger=self.logger,
                               base_model="Anima", model_type="LORA", sort="Newest", nsfw=True,
                               match_base_version=True, concurrency=1, limit=0, retry_failed=False,
                               dry_run=False, disk_floor_gib=0, **kwargs)
        self.logs = [str(call.args[0]) for call in log.call_args_list]
        self.assertEqual(result, expected_exit)
        counts = json.loads(self.logger.job_path.read_text())["counts"]
        self.assertEqual(counts["processed"], copies)
        return counts

    def test_completion_error_never_retries_or_installs(self):
        def fail(point):
            if point == "download_complete":
                raise OSError("event storage full")

        counts = self.batch(body=b"bad", hook=fail)
        self.assertEqual(counts.get("error"), 1)
        self.assertEqual(self.gets, [None])
        self.assertFalse(self.dest.exists())
        self.assertFalse(self.info.exists())
        self.assertFalse(self.partial.exists())

    def test_standalone_completion_error_is_not_retried(self):
        def fail(event, fields):
            if event == "download_complete":
                raise OSError("event storage full")

        with (patch.object(self.client.download_session, "get", return_value=response(b"good")) as get,
              patch("civitmatrix.client.time.sleep"), self.assertRaises(OSError)):
            self.client.download(self.file["downloadUrl"], self.dest, on_event=fail, cli_progress=False)
        self.assertEqual(get.call_count, 1)
        self.assertEqual(self.dest.read_bytes(), b"good")

    def test_batch_never_publishes_before_verification(self):
        visible = []

        def observe(point):
            if point == "download_complete":
                visible.append(self.dest.exists())

        counts = self.batch(body=b"bad", hook=observe)
        self.assertEqual(counts.get("verify_fail"), 1)
        self.assertEqual(visible, [False, False])
        self.assertFalse(self.dest.exists())
        self.assertFalse(self.partial.exists())

    def test_no_clobber_with_resume_and_late_arrivals(self):
        self.partial.write_bytes(b"go")
        self.assertEqual(self.batch().get("ok"), 1)
        self.assertEqual(self.gets, ["bytes=2-"])
        self.assertEqual(self.dest.read_bytes(), b"good")
        self.assertFalse(self.partial.exists())
        self.assertEqual(self.batch().get("skip_hash"), 1)
        self.reset_output("indexed")
        self.dest.write_bytes(b"existing")
        self.assertEqual(self.batch().get("ok"), 1)
        self.assertEqual(self.dest.read_bytes(), b"existing")
        self.assertEqual((self.out / "foo-v2.safetensors").read_bytes(), b"good")

        def arrive(point):
            if point == timing:
                self.dest.write_bytes(b"foreign")

        for timing in ("listing", "weight", "download_complete", "verify_retry"):
            with self.subTest(timing=timing):
                self.reset_output(timing)
                if timing == "weight":
                    self.partial.write_bytes(b"go")
                counts = self.batch(hook=arrive, body=b"good" if timing == "weight" else b"bad")
                self.assertIn(timing, self.events)
                if timing == "weight":
                    self.assertEqual(self.gets, ["bytes=2-"])
                self.assertTrue(self.dest.exists() and self.dest.read_bytes() == b"foreign")
                self.assertFalse(self.info.exists())
                self.assertNotIn("ok", counts)
                self.assertFalse(self.partial.exists())

    def test_changed_partial_is_not_retried_or_adopted(self):
        def arrive(point):
            if point == "download_complete":
                other = self.out / "other"
                other.write_bytes(b"foreign")
                other.replace(self.partial)

        counts = self.batch(hook=arrive)
        self.assertEqual(self.gets, [None])
        self.assertEqual(counts.get("error"), 1)
        self.assertEqual(self.partial.read_bytes(), b"foreign")
        self.assertFalse(self.dest.exists())
        self.assertFalse(self.info.exists())

    def test_skipped_weight_stays_private_until_companions_ready(self):
        self.version["images"] = [{"url": "https://cdn.invalid/preview"}]

        def fail(point):
            if point == timing:
                visible.append(self.dest.exists())
                if point == "preview":
                    self.info.write_bytes(b"foreign")
                else:
                    raise OSError("event storage full")

        def full_disk(*args):
            fail("metadata")

        for skip in (False, True):
            self.file["hashes"] = {"BLAKE3": self.digest} if skip else {}
            for timing in ("verify_skipped", "preview", "metadata"):
                with self.subTest(skip=skip, timing=timing):
                    self.reset_output(f"{skip}-{timing}")
                    visible = []
                    with patch("civitmatrix.download_one.write_cm_info", side_effect=full_disk):
                        counts = self.batch(body=b"new", hook=fail, skip_verify=skip, write_swarm=True)
                    self.assertEqual(counts.get("error"), 1)
                    self.assertEqual(visible, [False])
                    self.assertFalse(self.dest.exists())
                    self.assertFalse(self.partial.exists())
                    self.assertFalse(self.swarm.exists())
                    self.assertFalse((self.out / "foo.preview.gif").exists())
                    if timing == "preview":
                        self.assertEqual(self.info.read_bytes(), b"foreign")
                    else:
                        self.assertFalse(self.info.exists())
                    self.assertNotIn("keeping verified weight", str(self.logs))

    def test_failed_skipped_install_rolls_back_only_its_own_files(self):
        self.version["images"] = [{"url": "https://cdn.invalid/preview"}]

        def swap(point):
            if point == timing and replacement:
                other = self.root / "other"
                other.write_bytes(b"foreign")
                other.replace(replacement)

        for skip in (False, True):
            self.file["hashes"] = {"BLAKE3": self.digest} if skip else {}
            cases = [("download_ok", name) for name in (None, "dest", "info", "swarm")]
            for timing, name in [*cases, ("manifest", None), ("manifest", "swarm")]:
                with self.subTest(skip=skip, timing=timing, name=name):
                    self.reset_output(f"late-{skip}-{timing}-{name}")
                    replacement = getattr(self, name) if name else None
                    with patch("civitmatrix.downloader.process_one", wraps=process_one) as worker:
                        counts = self.batch(body=b"new", hook=swap, fail_report=timing,
                                            skip_verify=skip, write_swarm=True)
                    self.assertIn("download_ok", self.events)
                    self.assertIn(timing, self.events)
                    self.assertEqual(counts.get("error"), 1)
                    self.assertEqual(list(self.out.glob("foo.*")), [replacement] if replacement else [])
                    self.assertFalse(worker.call_args.kwargs["local_install_identities"].source_records)
                    self.assertEqual(worker.call_args.args[3:5], (set(), set()))
                    self.assertFalse(self.logger.manifest_path.exists())
                    if replacement:
                        self.assertEqual(replacement.read_bytes(), b"foreign")
                    self.assertNotIn("keeping verified weight", str(self.logs))

    def test_verified_bytes_survive_companion_failure(self):
        with patch("civitmatrix.download_one.write_cm_info", side_effect=OSError("disk full")):
            counts = self.batch()
        self.assertEqual(counts.get("error"), 1)
        self.assertEqual(self.dest.read_bytes(), b"good")
        self.assertIn("keeping verified weight", str(self.logs))
        self.assertNotIn(2, load_local_index(self.out)[1])

    def test_fresh_unverified_does_not_grant_skip_authority(self):
        for skip in (True, False):
            with self.subTest(skip=skip):
                self.reset_output(f"skip-{skip}")
                if not skip:
                    self.file["hashes"] = {}
                self.partial.write_bytes(b"go")
                counts = self.batch(body=b"new", skip_verify=skip)
                self.assertEqual(counts.get("ok"), 1)
                self.assertEqual(self.gets, [None])
                self.assertEqual(self.dest.read_bytes(), b"new")
                self.assertIn("verify_skipped", self.events)
                self.assertNotIn("verify_ok", self.events)
                self.assertNotIn(self.digest.upper(), load_local_index(self.out)[0])

    def test_repeated_model_after_reporting_failure(self):
        for point in ("download_ok", "manifest"):
            with self.subTest(point=point):
                self.reset_output(point)
                with patch("civitmatrix.downloader.process_one", wraps=process_one) as worker:
                    counts = self.batch(copies=2, fail_report=point, library_cleanup=False)
                self.assertEqual(counts.get("error"), 1)
                self.assertEqual(self.gets, [None])
                self.assertEqual(counts.get("skip_hash"), 1)
                self.assertEqual(self.dest.read_bytes(), b"good")
                self.assertEqual(list(self.out.glob("*.cm-info.json")), [self.info])
                self.assertFalse(self.logger.manifest_path.exists())
                self.assertEqual(worker.call_args.args[3:6], load_local_index(self.out))
                installed = worker.call_args.kwargs["local_install_identities"]
                cold = load_local_install_identities(self.out)
                self.assertEqual(installed.records, cold.records)
                self.assertEqual(installed.source_records, cold.source_records)

    def seed_update(self):
        self.model["modelVersions"] = [{**self.version, "id": 3}, self.version]
        (self.out / "old.safetensors").write_bytes(b"old")
        (self.out / "old.cm-info.json").write_text(json.dumps({
            "ModelId": 1, "VersionId": 1, "BaseModel": "Anima",
            "Hashes": {"BLAKE3": blake3(b"old").hexdigest()},
        }))

    def test_invalid_files_cannot_advance_update_only_or_repeat_downloads(self):
        for i, extra in enumerate(({"id": True}, {"id": 0}, {"type": ""}, {"metadata": {"fp": 16}},
                                   {"metadata": []}, {})):
            with self.subTest(extra=extra):
                self.reset_output(f"invalid-{i}")
                self.seed_update()
                self.model["modelVersions"][0]["files"] = [dict(self.file, **extra)]
                with patch("civitmatrix.downloader.process_one", wraps=process_one) as worker:
                    for _ in range(2):
                        self.batch(update_only=True, selection_map={1: [3, 2]}, expected_exit=int(bool(extra)))
                        cold = load_local_model_max_versions(self.out, by_base=True)
                        self.assertEqual(worker.call_args.kwargs["local_max_versions"], cold)
                        self.assertEqual(cold, {(1, "Anima"): 2 if extra else 3})
                self.assertEqual(self.gets, [None])
                self.assertEqual(json.loads(self.info.read_bytes())["VersionId"], 2 if extra else 3)

    def test_malformed_generated_cm_never_grants_success_or_warm_credit(self):
        with (patch("civitmatrix.download_one.build_cm_info", return_value={"RemoteFileId": 0}),
              patch("civitmatrix.downloader.process_one", wraps=process_one) as worker):
            counts = self.batch()
        self.assertEqual(counts.get("error"), 1)
        self.assertEqual(self.dest.read_bytes(), b"good")
        self.assertFalse(self.info.exists())
        self.assertNotIn("download_ok", self.events)
        self.assertEqual(worker.call_args.args[3:6], load_local_index(self.out))
        self.assertFalse(worker.call_args.kwargs["local_install_identities"].records)

    def test_update_only_after_reporting_failure(self):
        for point in ("download_ok", "manifest"):
            with self.subTest(point=point):
                self.reset_output(point)
                self.seed_update()
                with (patch("civitmatrix.downloader.process_one", wraps=process_one) as worker,
                      patch("civitmatrix.download_one.maybe_prune_old_versions") as prune):
                    counts = self.batch(update_only=True, selection_map={1: [3, 2]},
                                        fail_report=point, expected_exit=1)
                self.assertEqual(counts.get("error"), 1)
                self.assertEqual(json.loads(self.logger.job_path.read_text())["phase"], "error")
                self.assertEqual(worker.call_count, 2)
                self.assertIn("fail", self.events)
                maxima = worker.call_args.kwargs["local_max_versions"]
                self.assertEqual(maxima, load_local_model_max_versions(self.out, by_base=True))
                self.assertEqual(maxima, {(1, "Anima"): 3})
                self.assertEqual(worker.call_args.args[3:6], load_local_index(self.out))
                self.assertEqual(self.gets, [None])
                self.assertIn("skip_uptodate", self.events)
                prune.assert_not_called()

    def test_update_only_uses_same_verified_versions_as_rescan(self):
        for mode in ("missing", "skip", "verified"):
            with self.subTest(mode=mode):
                self.reset_output(mode)
                self.file["hashes"] = {} if mode == "missing" else {"BLAKE3": self.digest}
                self.seed_update()
                with patch("civitmatrix.downloader.process_one", wraps=process_one) as worker:
                    self.batch(update_only=True, selection_map={1: [3, 2]},
                               skip_verify=mode == "skip", library_cleanup=False)
                self.assertEqual(worker.call_count, 2)
                self.assertEqual(len(self.gets), 1 if mode == "verified" else 2)
                self.assertEqual("skip_uptodate" in self.events, mode == "verified")
                self.assertEqual(worker.call_args.args[3:6], load_local_index(self.out))
                self.assertEqual(worker.call_args.kwargs["local_max_versions"],
                                 load_local_model_max_versions(self.out, by_base=True))

    def test_changed_file_after_successful_hash_is_not_installed(self):
        def verify(*args, **kwargs):
            result = verify_weight_blake3(*args, **kwargs)
            self.assertEqual(result[0], "ok")
            target.write_bytes(b"foreign")
            return result

        for name in ("dest", "partial"):
            with self.subTest(name=name), patch("civitmatrix.download_one.verify_weight_blake3", verify):
                self.reset_output(name)
                target = getattr(self, name)
                counts = self.batch(write_swarm=True)
                self.assertEqual(target.read_bytes(), b"foreign")
                self.assertEqual(counts.get("error"), 1)
                self.assertNotIn("verify_ok", self.events)
                self.assertNotIn("download_ok", self.events)
                self.assertFalse(self.info.exists())
                self.assertFalse(self.swarm.exists())

    def test_no_replace_fallback_when_hardlinks_unsupported(self):
        with patch.object(Path, "hardlink_to", side_effect=OSError("no hard links")) as link:
            counts = self.batch()
        link.assert_called_once()
        self.assertEqual(counts.get("error"), 1)
        self.assertFalse(self.dest.exists())
        self.assertFalse(self.info.exists())
        self.assertFalse(self.partial.exists())

    def test_verified_weight_swapped_before_metadata(self):
        self.version["images"] = [{"url": "https://cdn.invalid/preview"}]

        def swap(point):
            if point == timing:
                replacement = self.out / "other"
                replacement.write_bytes(b"foreign")
                replacement.replace(self.dest)

        for timing in ("verify_ok", "preview"):
            with self.subTest(timing=timing):
                self.reset_output(timing)
                counts = self.batch(hook=swap, write_swarm=True)
                self.assertIn(timing, self.events)
                self.assertEqual(self.dest.read_bytes(), b"foreign")
                self.assertEqual(counts.get("error"), 1)
                self.assertNotIn("download_ok", self.events)
                self.assertFalse(self.logger.manifest_path.exists())
                self.assertFalse(self.info.exists())
                self.assertFalse(self.swarm.exists())
                self.assertFalse((self.out / "foo.preview.gif").exists())
                self.assertNotIn(self.digest.upper(), load_local_index(self.out)[0])

    def test_foreign_orphan_companions_reserve_the_stem(self):
        self.version["images"] = [{"url": "https://cdn.invalid/preview"}]
        for sibling in ("swarm", "preview"):
            with self.subTest(sibling=sibling):
                self.reset_output(sibling)
                original = getattr(self, sibling)
                original.write_bytes(b"mine")
                counts = self.batch(write_swarm=True)
                self.assertEqual(counts.get("ok"), 1)
                self.assertTrue(original.exists() and original.read_bytes() == b"mine")
                self.assertFalse(self.dest.exists())
                for suffix in ("safetensors", "preview.gif", "cm-info.json", "swarm.json"):
                    self.assertTrue((self.out / f"foo-v2.{suffix}").is_file())

    def test_mixed_case_late_weight_blocks_shared_metadata(self):
        def arrive(point):
            if point == timing:
                sibling.write_bytes(b"foreign")

        self.version["images"] = [{"url": "https://cdn.invalid/preview"}]
        cases = (("safetensors", "GGUF", "weight"), ("safetensors", "SFT", "preview"),
                 ("safetensors", "SafeTensors", "weight"), ("gguf", "SaFeTeNsOrS", "preview"))
        for index, (ext, late, timing) in enumerate(cases):
            with self.subTest(ext=ext, late=late, timing=timing):
                self.file["name"] = f"foo.{ext}"
                self.file["metadata"]["format"] = "GGUF" if ext == "gguf" else "SafeTensor"
                self.reset_output(f"mixed-{index}")
                sibling = self.out / f"foo.{late}"
                counts = self.batch(hook=arrive, write_swarm=True)
                self.assertIn(timing, self.events)
                self.assertEqual(sibling.read_bytes(), b"foreign")
                self.assertEqual(counts.get("error"), 1)
                self.assertFalse(self.info.exists())
                self.assertFalse(self.swarm.exists())
                self.assertFalse((self.out / "foo.preview.gif").exists())
                self.assertNotIn(2, load_local_index(self.out)[1])
                self.assertNotIn("download_ok", self.events)

    def test_download_ok_invalidation_removes_only_owned_companions(self):
        self.file["name"] = "foo.gguf"
        self.file["metadata"]["format"] = "GGUF"
        self.version["images"] = [{"url": "https://cdn.invalid/preview"}]

        def invalidate(point):
            if point == timing:
                if replace_swarm:
                    other = self.root / "other"
                    other.write_bytes(b"foreign")
                    other.replace(self.swarm)
                    raise OSError("event storage full")
                sibling.write_bytes(b"foreign")

        for timing, replace_swarm in (("download_ok", False), ("download_ok", True), ("manifest", True)):
            with self.subTest(timing=timing, replace_swarm=replace_swarm):
                self.reset_output(f"invalid-{timing}-{replace_swarm}")
                sibling = self.out / "foo.SaFeTeNsOrS"
                with patch("civitmatrix.downloader.process_one", wraps=process_one) as worker:
                    counts = self.batch(hook=invalidate, write_swarm=True)
                self.assertIn("download_ok", self.events)
                self.assertIn(timing, self.events)
                self.assertEqual(counts.get("error"), 1)
                self.assertEqual(self.dest.read_bytes(), b"good")
                foreign = self.swarm if replace_swarm else sibling
                self.assertEqual(foreign.read_bytes(), b"foreign")
                self.assertCountEqual(self.out.glob("foo.*"), [self.dest, foreign])
                self.assertEqual(load_local_index(self.out), (set(), set(), {"foo"}))
                self.assertEqual(worker.call_args.args[3:6], load_local_index(self.out))
                self.assertFalse(worker.call_args.kwargs["local_install_identities"].records)
                self.assertFalse(worker.call_args.kwargs["local_install_identities"].source_records)

    def test_late_companion_blocks_publication(self):
        self.version["images"] = [{"url": "https://cdn.invalid/preview"}]

        def arrive(point):
            if point == timing:
                original.write_bytes(b"foreign")

        for timing in ("weight", "preview"):
            for name in ("foo.cm-info.json", "foo.swarm.json", "foo.preview.png", "foo.preview.gif"):
                with self.subTest(timing=timing, name=name):
                    self.reset_output(timing + name)
                    original = self.out / name
                    counts = self.batch(hook=arrive, write_swarm=True)
                    self.assertIn(timing, self.events)
                    self.assertTrue(original.is_file() and original.read_bytes() == b"foreign")
                    self.assertEqual(counts.get("error"), 1)
                    self.assertNotIn("download_ok", self.events)
                    self.assertFalse(self.logger.manifest_path.exists())
                    for companion in (self.info, self.swarm, self.preview, self.out / "foo.preview.gif"):
                        if companion != original:
                            self.assertFalse(companion.exists())

    def test_stale_lookup_cannot_confirm_replaced_bytes(self):
        self.file["hashes"]["BLAKE3"] = "A" * 64
        self.by_hash = True

        def swap(point):
            if point == "lookup":
                self.partial.write_bytes(b"foreign")

        counts = self.batch(hook=swap)
        self.assertIn("lookup", self.events)
        self.assertEqual(counts.get("error"), 1)
        self.assertEqual(self.partial.read_bytes(), b"foreign")
        self.assertFalse(self.dest.exists())
        self.assertNotIn("verify_ok_stale_meta", self.events)

    def test_duplicate_receipt_does_not_overwrite_changed_sidecar(self):
        self.assertEqual(self.batch().get("ok"), 1)
        self.file["hashes"]["BLAKE3"] = "A" * 64
        self.by_hash = True

        def swap(path):
            if path == self.info and self.info.read_bytes() != b'{}':
                self.info.write_bytes(b'{}')
            return file_binding(path)

        with patch("civitmatrix.sm_sidecars.file_binding", side_effect=swap):
            counts = self.batch()
        self.assertIn("verify_ok_stale_meta", self.events)
        self.assertEqual(self.info.read_bytes(), b'{}')
        self.assertEqual(counts.get("error"), 1)
        self.assertEqual((self.out / "foo-v2.safetensors").read_bytes(), b"good")

    def test_replaced_duplicate_is_not_discarded_after_receipt_write(self):
        self.assertEqual(self.batch().get("ok"), 1)
        self.file["hashes"]["BLAKE3"] = "A" * 64
        self.by_hash = True
        fresh = self.out / "foo-v2.safetensors"

        replace = Path.replace

        def swap(source, path):
            result = replace(source, path)
            if path == self.info:
                other = self.out / "other"
                other.write_bytes(b"foreign")
                other.replace(fresh)
            return result

        with patch.object(Path, "replace", swap):
            counts = self.batch()
        self.assertIn("verify_ok_stale_meta", self.events)
        self.assertEqual(self.dest.read_bytes(), b"good")
        self.assertTrue(fresh.exists() and fresh.read_bytes() == b"foreign")
        self.assertEqual(counts.get("error"), 1)

    def test_collision_during_exclusive_publication(self):
        hardlink = Path.hardlink_to

        def arrive(path, target):
            if path == late:
                path.write_bytes(b"late")
            hardlink(path, target)

        for name in ("foo.safetensors", "foo.cm-info.json", "foo.swarm.json", "foo.preview.gif"):
            with self.subTest(name=name), patch.object(Path, "hardlink_to", arrive):
                self.reset_output(name)
                self.version["images"] = [{"url": "https://cdn.invalid/preview"}]
                late = self.out / name
                counts = self.batch(write_swarm=True)
                self.assertEqual(late.read_bytes(), b"late")
                self.assertEqual(counts.get("error"), 1)
                self.assertNotIn("download_ok", self.events)

    def test_first_destination_lstat_failure_after_link(self):
        lstat = Path.lstat

        def fail_once(path):
            nonlocal failed
            st = lstat(path)
            if not failed and path == target and st.st_nlink == 2:
                failed = True
                raise OSError("first linked snapshot failed")
            return st

        for mode in ("missing", "skip", "cm", "verified"):
            with self.subTest(mode=mode):
                self.reset_output(mode)
                self.file["hashes"] = {} if mode == "missing" else {"BLAKE3": self.digest}
                target = self.info if mode == "cm" else self.dest
                failed = False
                with (patch.object(Path, "lstat", fail_once),
                      patch("civitmatrix.downloader.process_one", wraps=process_one) as worker):
                    counts = self.batch(skip_verify=mode == "skip")
                self.assertTrue(failed)
                self.assertEqual(counts.get("error"), 1)
                self.assertNotIn("download_ok", self.events)
                self.assertEqual(worker.call_args.args[3:5], (set(), set()))
                self.assertEqual(load_local_index(self.out)[:2], (set(), set()))
                self.assertFalse(self.info.exists())
                if mode in ("cm", "verified"):
                    self.assertEqual(self.dest.read_bytes(), b"good")
                    self.assertEqual(self.dest.lstat().st_nlink, 1)
                    self.assertFalse(self.partial.exists())
                else:
                    self.assertFalse(self.dest.exists())
                    if self.partial.exists():
                        self.assertEqual(self.partial.lstat().st_nlink, 1)

    def test_lost_verified_destination_keeps_only_copy_even_with_coarse_ctime(self):
        lstat = Path.lstat
        replaced = False
        before = None

        def coarse_binding(path):
            nonlocal before
            binding = file_binding(path)
            if path == self.partial and binding:
                if replaced and before is not None:
                    return binding._replace(changed_ns=before.changed_ns)
                before = binding
            return binding

        def swap_and_fail(path):
            nonlocal replaced
            st = lstat(path)
            if not replaced and path == self.dest and st.st_nlink == 2:
                other = self.out / "other"
                other.write_bytes(b"foreign")
                other.replace(path)
                replaced = True
                raise OSError("first linked snapshot failed")
            return st

        with (patch.object(Path, "lstat", swap_and_fail),
              patch("civitmatrix.download_one.file_binding", coarse_binding)):
            counts = self.batch()
        self.assertTrue(replaced)
        self.assertIsNotNone(before)
        self.assertEqual(counts.get("error"), 1)
        self.assertEqual(self.dest.read_bytes(), b"foreign")
        self.assertTrue(self.partial.exists() and self.partial.read_bytes() == b"good")
        self.assertFalse(self.info.exists())

    def test_provisional_link_failure_preserves_replaced_destination(self):
        hardlink = Path.hardlink_to
        unlink = Path.unlink

        def link(path, target):
            hardlink(path, target)
            if path == self.dest and replaced:
                other = self.out / "other"
                other.write_bytes(b"mine")
                other.replace(path)

        def fail_once(path, **kwargs):
            if path == self.partial and self.dest.exists():
                raise OSError("stage busy")
            return unlink(path, **kwargs)

        for replaced in (False, True):
            with (self.subTest(replaced=replaced), patch.object(Path, "hardlink_to", link),
                  patch.object(Path, "unlink", fail_once)):
                self.reset_output(f"provisional-{replaced}")
                counts = self.batch(skip_verify=True)
                self.assertEqual(counts.get("error"), 1)
                self.assertFalse(self.info.exists())
                if replaced:
                    self.assertEqual(self.dest.read_bytes(), b"mine")
                else:
                    self.assertFalse(self.dest.exists())

    def test_changed_stage_is_not_unlinked_after_publication(self):
        hardlink = Path.hardlink_to

        def swap(path, target):
            hardlink(path, target)
            if path == self.dest:
                replacement = self.out / "other"
                replacement.write_bytes(b"foreign")
                replacement.replace(target)

        for mode in ("verified", "missing", "skip"):
            with self.subTest(mode=mode), patch.object(Path, "hardlink_to", swap):
                self.file["hashes"] = {} if mode == "missing" else {"BLAKE3": self.digest}
                self.reset_output(mode)
                counts = self.batch(skip_verify=mode == "skip")
                self.assertTrue(self.partial.exists() and self.partial.read_bytes() == b"foreign")
                self.assertEqual(counts.get("error"), 1)
                self.assertFalse(self.info.exists())
                if mode == "verified":
                    self.assertEqual(self.dest.read_bytes(), b"good")
                else:
                    self.assertFalse(self.dest.exists())
