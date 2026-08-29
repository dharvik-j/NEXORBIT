"""Baseline tests for TLE ingestion.

These pin the data-quality behaviours the Phase 1 audit found missing in
``src/utils/tle_preprocessor.py`` and ``src/core/collision_detector.py``:
checksum validation, resynchronisation after a bad line, de-duplication by
NORAD id, and nearest-epoch selection.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from noack.data import tle

L1 = "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753"
L2 = "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667"
ISS1 = "1 25544U 98067A   25069.51782528  .00016717  00000-0  30074-3 0  9993"
ISS2 = "2 25544  51.6393 130.5310 0004723 312.7500  47.3160 15.50186397 42258"

UTC = timezone.utc


class TestChecksum:
    def test_known_lines_checksum_correctly(self):
        for line in (L1, L2):
            assert tle.tle_checksum(line) == int(line[68]), line

    def test_corrupted_line_fails_checksum(self):
        bad = L1[:20] + ("9" if L1[20] != "9" else "8") + L1[21:]
        assert tle.tle_checksum(bad) != int(bad[68])

    def test_strict_mode_rejects_bad_checksum(self):
        bad = L1[:68] + str((int(L1[68]) + 1) % 10)
        with pytest.raises(tle.TleFormatError, match="checksum"):
            tle.parse_pair(bad, L2, strict_checksum=True)

    def test_lenient_mode_keeps_but_flags(self):
        bad = L1[:68] + str((int(L1[68]) + 1) % 10)
        rec = tle.parse_pair(bad, L2, strict_checksum=False)
        assert rec.checksum_ok is False


class TestParsing:
    def test_parses_valid_pair(self):
        rec = tle.parse_pair(L1, L2)
        assert rec.norad_id == 5
        assert rec.classification == "U"
        assert rec.intl_designator == "58002B"
        assert rec.epoch.year == 2000
        assert rec.checksum_ok

    def test_rejects_wrong_length(self):
        with pytest.raises(tle.TleFormatError, match="line length"):
            tle.parse_pair(L1[:60], L2)

    def test_rejects_mismatched_norad_ids(self):
        other = "2 25544  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667"
        with pytest.raises(tle.TleFormatError, match="mismatch"):
            tle.parse_pair(L1, other)

    def test_rejects_bad_prefix(self):
        with pytest.raises(tle.TleFormatError, match="prefixes"):
            tle.parse_pair(L2, L1)

    def test_malformed_dummy_tle_is_rejected(self):
        """SDARC's dummy_tle_generator emits 75/71-char lines with a corrupt
        epoch field ('25016.0.889549' — two decimal points). ``sgp4`` accepts
        them silently; strict parsing must not."""
        bad1 = "1 70000U 25A   25016.0.889549   0.00000000   0.00000000 1.000000e-04 0    1"
        bad2 = "2 70000  55.0719  58.5566 0.0001000   0.0000   0.0000  6.60374260     1"
        with pytest.raises(tle.TleFormatError):
            tle.parse_pair(bad1, bad2)


class TestPairIteration:
    def test_resynchronises_after_a_stray_line(self):
        """SDARC's preprocessor steps i += 2 unconditionally and desynchronises
        permanently after one stray line. This must recover."""
        lines = ["# comment", L1, L2, "garbage", ISS1, ISS2]
        pairs = list(tle.iter_pairs(lines))
        assert len(pairs) == 2
        assert pairs[0][1] == L1 and pairs[1][1] == ISS1

    def test_ignores_trailing_unpaired_line(self):
        assert len(list(tle.iter_pairs([L1, L2, ISS1]))) == 1


class TestDeduplication:
    @staticmethod
    def _rec(norad, epoch):
        return tle.TleRecord(norad_id=norad, line1="", line2="", epoch=epoch,
                             classification="U", intl_designator="X",
                             checksum_ok=True)

    def test_selects_one_record_per_object(self):
        t = datetime(2025, 2, 1, tzinfo=UTC)
        recs = [self._rec(1, t - timedelta(days=5)),
                self._rec(1, t - timedelta(days=1)),
                self._rec(1, t + timedelta(days=9)),
                self._rec(2, t + timedelta(days=2))]
        out = tle.select_epoch(recs, t)
        assert len(out) == 2
        assert {r.norad_id for r in out} == {1, 2}

    def test_selects_nearest_epoch_not_first_seen(self):
        t = datetime(2025, 2, 1, tzinfo=UTC)
        near = t - timedelta(hours=3)
        recs = [self._rec(1, t - timedelta(days=40)),
                self._rec(1, near),
                self._rec(1, t + timedelta(days=30))]
        out = tle.select_epoch(recs, t)
        assert out[0].epoch == near

    def test_handles_epoch_after_all_records(self):
        t = datetime(2025, 6, 1, tzinfo=UTC)
        recs = [self._rec(1, t - timedelta(days=10)),
                self._rec(1, t - timedelta(days=2))]
        assert tle.select_epoch(recs, t)[0].epoch == t - timedelta(days=2)

    def test_reports_duplicates_dropped(self):
        t = datetime(2025, 2, 1, tzinfo=UTC)
        recs = [self._rec(1, t), self._rec(1, t + timedelta(days=1)),
                self._rec(2, t)]
        rep = tle.IngestReport(path="x")
        tle.select_epoch(recs, t, rep)
        assert rep.duplicates_dropped == 1
        assert rep.distinct_objects == 2

    def test_rejects_naive_target(self):
        with pytest.raises(ValueError, match="timezone-aware"):
            tle.select_epoch([], datetime(2025, 2, 1))


class TestAgeFiltering:
    @staticmethod
    def _rec(norad, epoch):
        return tle.TleRecord(norad_id=norad, line1="", line2="", epoch=epoch,
                             classification="U", intl_designator="X",
                             checksum_ok=True)

    def test_splits_on_validity_window(self):
        t = datetime(2025, 2, 1, tzinfo=UTC)
        recs = [self._rec(1, t - timedelta(days=2)),
                self._rec(2, t - timedelta(days=52)),
                self._rec(3, t + timedelta(days=3))]
        keep, drop = tle.filter_by_age(recs, t, max_age_days=7.0)
        assert {r.norad_id for r in keep} == {1, 3}
        assert {r.norad_id for r in drop} == {2}

    def test_ages_are_signed(self):
        t = datetime(2025, 2, 1, tzinfo=UTC)
        ages = tle.propagation_ages_days(
            [self._rec(1, t - timedelta(days=3)),
             self._rec(2, t + timedelta(days=3))], t)
        assert ages[0] == pytest.approx(3.0)
        assert ages[1] == pytest.approx(-3.0)


class TestLoad:
    def test_load_roundtrip(self, tmp_path):
        p = tmp_path / "t.txt"
        p.write_text("\n".join([L1, L2, ISS1, ISS2]))
        recs, rep = tle.load(p)
        assert rep.records_parsed == 2
        assert rep.distinct_objects == 2
        assert rep.records_rejected == 0
        assert {r.norad_id for r in recs} == {5, 25544}

    def test_load_counts_rejections(self, tmp_path):
        p = tmp_path / "t.txt"
        p.write_text("\n".join([L1, L2, "1 short", "2 short"]))
        _recs, rep = tle.load(p)
        assert rep.records_parsed == 1
        assert rep.records_rejected >= 1
