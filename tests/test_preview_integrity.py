"""Temp cleanup and preview publication must leave unrelated files alone."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from civitmatrix.partial_sweep import iter_stale_partials, purge_stale_partials
from civitmatrix.preview_media import finalize_preview_file


class PreviewIntegrity(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_sweep_only_actual_temps(self):
        keep = {"foo.preview.download.safetensors", "foo.preview.download.cm-info.json",
                "foo.preview.download.preview.png", "foo.SFT.partial", "foo.GgUf.partial",
                "foo.SafeTensors.partial"}
        stale = {"foo.preview.download", "foo.preview.download.partial", "other.partial"}
        for name in keep | stale:
            (self.root / name).touch()
        self.assertEqual({p.name for p in iter_stale_partials(self.root)}, stale)
        purge_stale_partials(self.root)
        self.assertEqual({p.name for p in self.root.iterdir()}, keep)
        self.assertEqual({p.name for p in iter_stale_partials(self.root, keep_weight_partials=False)},
                         {name for name in keep if name.endswith(".partial")})

    def test_failed_publication_keeps_previous_previews(self):
        tmp = self.root / "new"
        tmp.write_bytes(b"GIF89a")
        old = [self.root / f"foo.preview.{ext}" for ext in ("gif", "jpg")]
        for path in old:
            path.write_bytes(b"old")
        with patch.object(Path, "replace", side_effect=OSError("busy")), self.assertRaises(OSError):
            finalize_preview_file(tmp, self.root, "foo")
        self.assertTrue(all(p.is_file() and p.read_bytes() == b"old" for p in old))

    def test_only_sniffs_header(self):
        tmp = self.root / "new"
        tmp.write_bytes(b"RIFF1234WEBP" + b"x" * 1024)
        with tmp.open("rb") as stream, patch.object(Path, "open", return_value=stream), \
                patch.object(stream, "read", wraps=stream.read) as read:
            final = finalize_preview_file(tmp, self.root, "foo")
        self.assertEqual(final.name, "foo.preview.webp")
        read.assert_called_once_with(12)

    def test_literal_stem_skips_symlinks(self):
        stem = "foo[1]"
        final = self.root / f"{stem}.preview.gif"
        link = self.root / f"{stem}.preview.jpg"
        try:
            link.symlink_to(final)
        except OSError as exc:
            self.skipTest(str(exc))
        final.write_bytes(b"old")
        other = self.root / "foo1.preview.gif"
        other.touch()
        old = self.root / f"{stem}.preview.png"
        old.touch()
        tmp = self.root / "new"
        tmp.write_bytes(b"GIF89a")
        self.assertEqual(finalize_preview_file(tmp, self.root, stem), final)
        self.assertEqual(final.read_bytes(), b"GIF89a")
        self.assertTrue(link.is_symlink())
        self.assertTrue(other.exists())
        self.assertFalse(old.exists())

    def test_linked_temp_is_not_published(self):
        old = self.root / "foo.preview.png"
        old.write_bytes(b"GIF89a")
        tmp = self.root / "new"
        try:
            tmp.symlink_to(old)
        except OSError as exc:
            self.skipTest(str(exc))
        with self.assertRaises(OSError):
            finalize_preview_file(tmp, self.root, "foo")
        self.assertEqual(old.read_bytes(), b"GIF89a")
