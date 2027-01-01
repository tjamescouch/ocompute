import hashlib
import hmac
import json
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
for cand in (ROOT / "src", ROOT):
    if (cand / "ocompute").exists():
        sys.path.insert(0, str(cand))
        break

from ocompute.cloud_market import ComputeShareExchange, MICRO_PER_CREDIT
from ocompute.streak import (
    ComputeStreak,
    StreakConfig,
    apply_bps,
    is_jackpot,
    jackpot_digest,
    split_pool,
)

TZ = ZoneInfo("America/Edmonton")
SECRET = b"ocompute-streak-test-secret"


def ts_at(year, month, day, hour=12, minute=0) -> float:
    return datetime(year, month, day, hour, minute, tzinfo=TZ).timestamp()


def gf_out(data, p=997, scale=3, bias=1):
    return sum(((x * scale + bias) % p) for x in data) % p


def make_exchange(**cfg) -> ComputeShareExchange:
    config = StreakConfig(jackpot_secret=SECRET, jackpot_odds=0, **cfg)
    return ComputeShareExchange(fee_bps=0, lease_ttl_sec=10_000.0, streak_config=config)


def run_verified(ex, host_id, now, payout=1_000_000, data=None):
    data = data or [4, 5, 6]
    job = ex.submit_job(
        buyer_account="buyer",
        op="gf_p_mac",
        shard_payloads=[{"params": {"p": 997, "scale": 3, "bias": 1}, "data": data}],
        payout_per_shard_micro=payout,
        verification="exact",
    )
    lease = ex.lease_shard(host_id, now=now)
    out = gf_out(data)
    result = ex.submit_result(host_id, lease["shard_id"], out, kernel_ms=0.0, now=now + 0.01)
    return job, lease, result


class StreakMathTests(unittest.TestCase):
    def test_apply_bps_floors_without_float_drift(self):
        self.assertEqual(apply_bps(1, 10_500), 1)
        self.assertEqual(apply_bps(3, 10_500), 3)
        self.assertEqual(apply_bps(100, 10_500), 105)
        self.assertEqual(apply_bps(105, 15_000), 157)
        self.assertEqual(apply_bps(1_000_000, 20_000), 2_000_000)
        # 1.05 * 1.5 = 1.575, still integer micro-credits
        stacked = apply_bps(apply_bps(200_000, 10_500), 15_000)
        self.assertEqual(stacked, 315_000)

    def test_split_pool_largest_remainder_is_exact(self):
        awards = split_pool(100, {"b": 1, "a": 2})
        self.assertEqual(sum(awards.values()), 100)
        self.assertEqual(awards["a"], 67)
        self.assertEqual(awards["b"], 33)
        self.assertEqual(split_pool(10, {"x": 0, "y": 0}), {"x": 0, "y": 0})

    def test_multiplier_caps_at_two(self):
        cfg = StreakConfig()
        self.assertEqual(cfg.multiplier_bps(0), 10_000)
        self.assertEqual(cfg.multiplier_bps(1), 10_500)
        self.assertEqual(cfg.multiplier_bps(20), 20_000)
        self.assertEqual(cfg.multiplier_bps(21), 20_000)
        self.assertEqual(cfg.multiplier_bps(100), 20_000)


class StreakEngineTests(unittest.TestCase):
    def engine(self, **cfg) -> ComputeStreak:
        return ComputeStreak(config=StreakConfig(jackpot_secret=SECRET, jackpot_odds=0, **cfg))

    def test_streak_increments_once_per_calendar_day(self):
        st = self.engine()
        day1 = ts_at(2026, 12, 28)
        p1 = st.on_verified("mac", "job-a", "shard-a", 1_000_000, day1, ["mac"])
        self.assertEqual(p1.streak_days, 1)
        self.assertEqual(p1.multiplier_bps, 10_500)
        p2 = st.on_verified("mac", "job-b", "shard-b", 1_000_000, day1 + 60, ["mac"])
        self.assertEqual(p2.streak_days, 1)
        day2 = ts_at(2026, 12, 29)
        p3 = st.on_verified("mac", "job-c", "shard-c", 1_000_000, day2, ["mac"])
        self.assertEqual(p3.streak_days, 2)
        self.assertEqual(p3.multiplier_bps, 11_000)

    def test_missed_days_halve_once_each_and_floor(self):
        st = self.engine()
        # Build a 10-day streak: 19-28 Dec.
        for i, day in enumerate(range(19, 29)):
            st.on_verified("ps5", f"j{i}", f"s{i}", 1000, ts_at(2026, 12, day), ["ps5"])
        self.assertEqual(st.effective_streak("ps5", ts_at(2026, 12, 28, 18)), 10)
        # Miss the 29th only; work on the 30th: 10 // 2 = 5, then +1 = 6.
        p = st.on_verified("ps5", "j-miss1", "s-miss1", 1000, ts_at(2026, 12, 30), ["ps5"])
        self.assertEqual(p.streak_days, 6)
        # From 6 on the 30th, miss the 31st and Jan 1, work Jan 2: two halvings 6//2=3, 3//2=1, +1=2.
        p2 = st.on_verified("ps5", "j-miss2", "s-miss2", 1000, ts_at(2027, 1, 2), ["ps5"])
        self.assertEqual(p2.streak_days, 2)
        # Status on a gap day shows the halved streak before the next job.
        st2 = self.engine()
        for i, day in enumerate(range(19, 29)):
            st2.on_verified("phone", f"k{i}", f"t{i}", 1000, ts_at(2026, 12, day), ["phone"])
        self.assertEqual(st2.status(ts=ts_at(2026, 12, 30))["devices"][0]["streak_days"], 5)

    def test_edmonton_calendar_boundary(self):
        st = self.engine()
        # 2026-12-31 23:30 MST is still Dec 31 in Edmonton; 00:30 Jan 1 is a new day.
        late = datetime(2026, 12, 31, 23, 30, tzinfo=TZ).timestamp()
        early = datetime(2027, 1, 1, 0, 30, tzinfo=TZ).timestamp()
        a = st.on_verified("alienware", "j1", "s1", 1000, late, ["alienware"])
        b = st.on_verified("alienware", "j2", "s2", 1000, early, ["alienware"])
        self.assertEqual(a.day, "2026-12-31")
        self.assertEqual(b.day, "2027-01-01")
        self.assertEqual(b.streak_days, 2)

    def test_jackpot_is_deterministic_hmac_and_replayable(self):
        digest = jackpot_digest(SECRET, "job-1", "shard-1")
        self.assertEqual(digest, hmac.new(SECRET, b"job-1:shard-1", hashlib.sha256).hexdigest())
        hit = is_jackpot(SECRET, "job-1", "shard-1", odds=1)
        self.assertTrue(hit)
        miss = is_jackpot(SECRET, "job-1", "shard-1", odds=0)
        self.assertFalse(miss)
        # Same inputs, same roll.
        self.assertEqual(
            is_jackpot(SECRET, "job-xyz", "shard-xyz", 200),
            is_jackpot(SECRET, "job-xyz", "shard-xyz", 200),
        )
        st = ComputeStreak(config=StreakConfig(jackpot_secret=SECRET, jackpot_odds=1, jackpot_mult=50))
        p = st.on_verified("mac", "job-1", "shard-1", 1_000, ts_at(2026, 12, 28), ["mac"])
        self.assertTrue(p.jackpot)
        # 50x base, then 1.05 streak, combo because the only active node worked.
        self.assertEqual(p.paid_micro, apply_bps(1_000 * 50, 10_500))
        self.assertEqual(p.retroactive[0]["extra_micro"], apply_bps(p.paid_micro, 15_000) - p.paid_micro)

    def test_combo_requires_every_active_node_and_stacks_with_streak(self):
        st = self.engine()
        day = ts_at(2026, 12, 28)
        a = st.on_verified("mac", "j1", "s1", 200_000, day, ["mac", "ps5"])
        self.assertFalse(a.combo_applied)
        self.assertEqual(a.paid_micro, apply_bps(200_000, 10_500))
        b = st.on_verified("ps5", "j2", "s2", 200_000, day + 1, ["mac", "ps5"])
        self.assertTrue(b.combo_applied)
        extras = {item["host_id"]: item["extra_micro"] for item in b.retroactive}
        pre = apply_bps(200_000, 10_500)
        self.assertEqual(extras["mac"], apply_bps(pre, 15_000) - pre)
        self.assertEqual(extras["ps5"], apply_bps(pre, 15_000) - pre)
        # Later jobs the same day already include combo.
        c = st.on_verified("mac", "j3", "s3", 200_000, day + 2, ["mac", "ps5"])
        self.assertTrue(c.combo_applied)
        self.assertEqual(c.paid_micro, apply_bps(pre, 15_000))
        self.assertEqual(c.retroactive, [])

    def test_boss_split_and_sunday_deadline(self):
        st = self.engine(boss_pool_micro=100)
        # ISO week 2026-W53 is Mon 28 Dec 2026 – Sun 3 Jan 2027.
        friday = ts_at(2027, 1, 1)
        st.designate_boss("boss-job", week="2026-W53", pool_micro=100, ts=friday)
        settled = st.on_job_complete("boss-job", {"mac": 2, "ps5": 1}, friday)
        self.assertTrue(settled["settled"])
        self.assertEqual(sum(settled["awards"].values()), 100)
        self.assertEqual(settled["awards"]["mac"], 67)
        badges = [b for d in st.status(ts=friday)["devices"] for b in d["badges"]]
        self.assertEqual(len(badges), 2)

        st2 = self.engine()
        monday_after = ts_at(2027, 1, 4)
        st2.designate_boss("late-boss", week="2026-W53", pool_micro=100, ts=ts_at(2026, 12, 28))
        missed = st2.on_job_complete("late-boss", {"mac": 1}, monday_after)
        self.assertFalse(missed["settled"])
        self.assertTrue(missed["missed_deadline"])

    def test_persist_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "streak.json"
            st = ComputeStreak(
                config=StreakConfig(jackpot_secret=SECRET, jackpot_odds=0),
                path=path,
                persist=True,
            )
            st.on_verified("mac", "j", "s", 1000, ts_at(2026, 12, 28), ["mac"])
            loaded = ComputeStreak(
                config=StreakConfig(jackpot_secret=SECRET, jackpot_odds=0),
                path=path,
                persist=True,
            )
            report = loaded.status(ts=ts_at(2026, 12, 28), host_id="mac")
            self.assertEqual(report["devices"][0]["streak_days"], 1)
            raw = json.loads(path.read_text())
            self.assertIn("jackpot_secret_hex", raw)


class StreakMarketTests(unittest.TestCase):
    def test_unverified_and_leaseless_results_do_not_count(self):
        ex = make_exchange()
        ex.deposit("buyer", 20 * MICRO_PER_CREDIT)
        ex.register_host("honest", "h", "apple-metal", "Mac")
        ex.register_host("thief", "t", "nvidia-cuda", "GPU")
        job = ex.submit_job(
            buyer_account="buyer",
            op="gf_p_mac",
            shard_payloads=[{"params": {"p": 997, "scale": 3, "bias": 1}, "data": [4, 5, 6]}],
            payout_per_shard_micro=200_000,
            verification="exact",
        )
        lease = ex.lease_shard("honest", now=ts_at(2026, 12, 28))
        out = gf_out([4, 5, 6])
        stolen = ex.submit_result("thief", lease["shard_id"], out, kernel_ms=0.0, now=ts_at(2026, 12, 28) + 1)
        self.assertEqual(stolen["reason"], "not_leased")
        bad = ex.submit_result("honest", lease["shard_id"], out + 1, kernel_ms=0.0, now=ts_at(2026, 12, 28) + 2)
        self.assertFalse(bad["accepted"])
        self.assertEqual(ex.streak_status("honest", now=ts_at(2026, 12, 28) + 2)["devices"][0]["streak_days"], 0)
        self.assertEqual(ex.streak_status("thief", now=ts_at(2026, 12, 28) + 2)["devices"][0]["streak_days"], 0)
        # Re-lease after slash and settle honestly.
        lease2 = ex.lease_shard("honest", now=ts_at(2026, 12, 28) + 3)
        ok = ex.submit_result("honest", lease2["shard_id"], out, kernel_ms=0.0, now=ts_at(2026, 12, 28) + 4)
        self.assertTrue(ok["settled"])
        self.assertEqual(ex.streak_status("honest", now=ts_at(2026, 12, 28) + 4)["devices"][0]["streak_days"], 1)
        self.assertEqual(job.remaining_escrow_micro, 0)

    def test_market_payout_uses_streak_jackpot_and_combo(self):
        config = StreakConfig(jackpot_secret=SECRET, jackpot_odds=1, jackpot_mult=50)
        ex = ComputeShareExchange(fee_bps=0, lease_ttl_sec=10_000.0, streak_config=config)
        ex.deposit("buyer", 20 * MICRO_PER_CREDIT)
        ex.register_host("mac", "james", "apple-metal", "Mac Studio")
        now = ts_at(2026, 12, 28)
        _, lease, result = run_verified(ex, "mac", now, payout=1_000)
        self.assertTrue(result["streak"]["jackpot"])
        pre = apply_bps(1_000 * 50, 10_500)
        combo_total = apply_bps(pre, 15_000)
        self.assertEqual(result["paid_micro"], combo_total)
        self.assertEqual(ex.balance("james"), combo_total)
        self.assertEqual(result["streak"]["jackpot_digest"], jackpot_digest(SECRET, lease["job_id"], lease["shard_id"]))

    def test_boss_awards_mint_credits_and_badges(self):
        ex = make_exchange(boss_pool_micro=100)
        ex.deposit("buyer", 20 * MICRO_PER_CREDIT)
        ex.register_host("mac", "james", "apple-metal", "Mac")
        ex.register_host("ps5", "couch", "ps5-webgl", "PS5")
        now = ts_at(2026, 12, 30)
        job = ex.submit_job(
            buyer_account="buyer",
            op="gf_p_mac",
            shard_payloads=[
                {"params": {"p": 997, "scale": 3, "bias": 1}, "data": [1, 2, 3]},
                {"params": {"p": 997, "scale": 3, "bias": 1}, "data": [4, 5, 6]},
                {"params": {"p": 997, "scale": 3, "bias": 1}, "data": [7, 8, 9]},
            ],
            payout_per_shard_micro=1_000,
            verification="exact",
        )
        designated = ex.designate_boss(job.job_id, week="2026-W53", pool_micro=100, now=now)
        self.assertEqual(designated["job_id"], job.job_id)
        hosts_cycle = ["mac", "mac", "ps5"]
        last = None
        for i, host in enumerate(hosts_cycle):
            lease = ex.lease_shard(host, now=now + i)
            data = [[1, 2, 3], [4, 5, 6], [7, 8, 9]][i]
            last = ex.submit_result(host, lease["shard_id"], gf_out(data), kernel_ms=0.0, now=now + i + 0.1)
        self.assertTrue(last["boss"]["settled"])
        self.assertEqual(sum(last["boss"]["awards"].values()), 100)
        badges = ex.streak_status(now=now + 1)["devices"]
        kinds = [b["kind"] for d in badges for b in d["badges"]]
        self.assertEqual(kinds.count("weekly_boss"), 2)

    def test_offline_node_does_not_block_combo(self):
        ex = make_exchange()
        ex.deposit("buyer", 20 * MICRO_PER_CREDIT)
        mac = ex.register_host("mac", "james", "apple-metal", "Mac")
        ps5 = ex.register_host("ps5", "couch", "ps5-webgl", "PS5")
        mac.last_heartbeat_ts = ts_at(2026, 12, 28)
        ps5.last_heartbeat_ts = ts_at(2026, 12, 28)
        ps5.online = False
        now = ts_at(2026, 12, 28)
        _, _, result = run_verified(ex, "mac", now, payout=200_000)
        self.assertTrue(result["streak"]["combo_applied"])
        pre = apply_bps(200_000, 10_500)
        self.assertEqual(result["paid_micro"], apply_bps(pre, 15_000))


if __name__ == "__main__":
    unittest.main()
