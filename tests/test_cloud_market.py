import json
import sys
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for cand in (ROOT / "src", ROOT):
    if (cand / "ocompute").exists():
        sys.path.insert(0, str(cand))
        break

from ocompute.cloud_market import (
    ComputeShareExchange,
    ComputeShareHTTPServer,
    MICRO_PER_CREDIT,
)


class ComputeShareMarketTests(unittest.TestCase):
    def test_freivalds_escrow_settlement_and_rogue_gpu_slashing(self):
        ex = ComputeShareExchange(fee_bps=1000)  # 10% platform fee
        ex.deposit("buyer_alice", 10 * MICRO_PER_CREDIT)
        ex.register_host("rogue-rtx", "mallory_wallet", "nvidia-cuda", "Rogue RTX 4090", duty_cap=0.80)
        ex.register_host("studio-m3", "james_wallet", "apple-metal", "Mac Studio M3 Ultra", duty_cap=0.40)

        a = [[2.0, 1.0, 3.0], [0.0, -1.0, 4.0], [5.0, 2.0, -2.0]]
        b = [[1.0, 4.0, 0.0], [3.0, -2.0, 5.0], [-1.0, 2.0, 1.0]]
        true_c = [
            [sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)]
            for i in range(3)
        ]

        job = ex.submit_job(
            buyer_account="buyer_alice",
            op="matmul_f64",
            shard_payloads=[{"params": {"n": 3}, "data": {"A": a, "B": b}}],
            payout_per_shard_micro=1_000_000,
            verification="freivalds",
        )
        self.assertEqual(job.total_escrow_micro, 1_100_000)

        # 1. Rogue GPU leases shard and returns spoofed matrix -> Freivalds O(N^2) catches & slashes!
        lease1 = ex.lease_shard("rogue-rtx", now=100.0)
        self.assertIsNotNone(lease1)
        spoof_c = [[row[j] + (0.25 if i == 1 and j == 2 else 0.0) for j in range(3)] for i, row in enumerate(true_c)]
        res_bad = ex.submit_result("rogue-rtx", lease1["shard_id"], spoof_c, kernel_ms=0.0, now=100.1)
        self.assertFalse(res_bad["accepted"])
        self.assertEqual(res_bad["reason"], "freivalds_witness_failed")
        self.assertEqual(ex.balance("mallory_wallet"), 0)

        # 2. Honest Mac Studio M3 Ultra at 0.40 cool duty leases re-queued shard & settles atomically!
        lease2 = ex.lease_shard("studio-m3", now=101.0)
        self.assertEqual(lease2["shard_id"], lease1["shard_id"])
        res_ok = ex.submit_result("studio-m3", lease2["shard_id"], true_c, kernel_ms=10.0, now=101.01)
        self.assertTrue(res_ok["settled"])
        self.assertGreaterEqual(res_ok["paid_micro"], 1_000_000)
        self.assertEqual(ex.balance("james_wallet"), res_ok["paid_micro"])
        self.assertEqual(ex.balance(ex.PLATFORM_ACCOUNT), 100_000)
        # Thermal duty cooldown enforced: 10ms work @ 0.40 duty => 15ms rest window
        self.assertIsNone(ex.lease_shard("studio-m3", now=101.015))
        self.assertEqual(ex.summary()["verified_shards"], 1)

    def test_cross_vendor_hetero_quorum_blocks_same_vendor_collusion(self):
        ex = ComputeShareExchange(fee_bps=1000)
        ex.deposit("buyer_zk", 5 * MICRO_PER_CREDIT)
        ex.register_host("mac-1", "h1", "apple-metal", "Mac 1")
        ex.register_host("mac-2", "h2", "apple-metal", "Mac 2")
        ex.register_host("l4-1", "h3", "nvidia-cuda", "Colab L4")

        job = ex.submit_job(
            buyer_account="buyer_zk",
            op="gf_p_mac",
            shard_payloads=[{"params": {"p": 65521, "scale": 17, "bias": 5}, "data": [10, 20, 30]}],
            payout_per_shard_micro=500_000,
            verification="hetero_quorum",
        )
        ans = sum(((x * 17 + 5) % 65521) for x in [10, 20, 30]) % 65521

        l1 = ex.lease_shard("mac-1", now=10.0)
        r1 = ex.submit_result("mac-1", l1["shard_id"], ans, kernel_ms=0.0, now=10.1)
        self.assertEqual(r1["status"], "awaiting_second_vendor")

        # Same hardware vendor ("apple-metal") cannot act as second quorum witness!
        self.assertIsNone(ex.lease_shard("mac-2", now=11.0))

        # Independent NVIDIA CUDA vendor completes quorum and settles both honest hosts!
        l2 = ex.lease_shard("l4-1", now=11.0)
        self.assertEqual(l2["shard_id"], l1["shard_id"])
        r2 = ex.submit_result("l4-1", l2["shard_id"], ans, kernel_ms=0.0, now=11.1)
        self.assertTrue(r2["settled"])
        self.assertGreaterEqual(ex.balance("h1"), 500_000)
        self.assertGreaterEqual(ex.balance("h3"), 500_000)
        self.assertEqual(ex.balance(ex.PLATFORM_ACCOUNT), 100_000)

    def test_http_clearinghouse_end_to_end(self):
        srv = ComputeShareHTTPServer(ComputeShareExchange())
        base = srv.start()
        try:
            def post(path, body):
                req = urllib.request.Request(
                    base + path,
                    data=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as r:
                    return json.loads(r.read().decode())

            post("/v1/ledger/deposit", {"account": "buyer1", "amount_micro": 2_000_000})
            post("/v1/hosts/register", {"host_id": "air-m1", "owner_account": "host_bob", "vendor": "webgpu", "duty_cap": 0.4})
            job = post(
                "/v1/jobs/submit",
                {
                    "buyer_account": "buyer1",
                    "op": "gf_p_mac",
                    "shards": [{"params": {"p": 997, "scale": 3, "bias": 1}, "data": [4, 5, 6]}],
                    "payout_per_shard_micro": 200_000,
                    "verification": "exact",
                },
            )
            lease = post("/v1/shards/lease", {"host_id": "air-m1"})["lease"]
            out = sum(((x * 3 + 1) % 997) for x in [4, 5, 6]) % 997
            settled = post("/v1/shards/submit", {"host_id": "air-m1", "shard_id": lease["shard_id"], "result": out, "kernel_ms": 0.0})
            self.assertTrue(settled["settled"])
            with urllib.request.urlopen(base + "/v1/market/summary", timeout=5) as r:
                summ = json.loads(r.read().decode())
            self.assertEqual(summ["verified_shards"], 1)
            self.assertEqual(summ["platform_revenue_micro"], 20_000)
            with urllib.request.urlopen(base + "/v1/streak", timeout=5) as r:
                streak = json.loads(r.read().decode())
            self.assertTrue(streak["enabled"])
            self.assertEqual(streak["devices"][0]["host_id"], "air-m1")
            self.assertGreaterEqual(streak["devices"][0]["streak_days"], 1)
        finally:
            srv.stop()



    def test_node_offline_heartbeat_alert_and_instant_shard_failover(self):
        ex = ComputeShareExchange(fee_bps=1000, lease_ttl_sec=300.0)
        seen_alerts = []
        ex.on_alert(seen_alerts.append)
        ex.deposit("buyer_ops", 5 * MICRO_PER_CREDIT)
        h_drop = ex.register_host("quest-3", "vr_wallet", "webgpu", "Meta Quest 3", duty_cap=0.4)
        h_drop.last_heartbeat_ts = 100.0
        h_backup = ex.register_host("studio-m3", "james_wallet", "apple-metal", "Mac Studio M3 Ultra", duty_cap=0.4)
        h_backup.last_heartbeat_ts = 130.0

        job = ex.submit_job(
            buyer_account="buyer_ops",
            op="gf_p_mac",
            shard_payloads=[{"params": {"p": 997, "scale": 5, "bias": 2}, "data": [7, 8, 9]}],
            payout_per_shard_micro=400_000,
            verification="exact",
        )
        lease1 = ex.lease_shard("quest-3", now=100.0)
        self.assertIsNotNone(lease1)

        # Quest 3 headset goes dark for 26s (>25s threshold, even before 300s lease TTL!)
        alerts = ex.check_heartbeats(offline_after_sec=25.0, now=126.5)
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]["event"], "NODE_OFFLINE")
        self.assertEqual(alerts[0]["host_id"], "quest-3")
        self.assertEqual(alerts[0]["requeued_shards"], [lease1["shard_id"]])
        self.assertEqual(len(seen_alerts), 1)

        # Backup Mac Studio immediately picks up the failed-over shard without waiting 300s!
        lease2 = ex.lease_shard("studio-m3", now=127.0)
        self.assertEqual(lease2["shard_id"], lease1["shard_id"])

    def test_result_without_a_live_lease_is_refused(self):
        ex = ComputeShareExchange(fee_bps=1000)
        ex.deposit("buyer", 5 * MICRO_PER_CREDIT)
        ex.register_host("honest", "h", "apple-metal", "Mac")
        ex.register_host("thief", "t", "nvidia-cuda", "GPU")
        job = ex.submit_job(
            buyer_account="buyer",
            op="gf_p_mac",
            shard_payloads=[{"params": {"p": 997, "scale": 3, "bias": 1}, "data": [4, 5, 6]}],
            payout_per_shard_micro=200_000,
            verification="exact",
        )
        lease = ex.lease_shard("honest", now=1.0)
        out = sum(((x * 3 + 1) % 997) for x in [4, 5, 6]) % 997
        stolen = ex.submit_result("thief", lease["shard_id"], out, kernel_ms=0.0, now=1.1)
        self.assertFalse(stolen["accepted"])
        self.assertEqual(stolen["reason"], "not_leased")
        self.assertEqual(ex.balance("t"), 0)
        self.assertEqual(ex.shards[lease["shard_id"]].status, "LEASED")
        stolen_status = ex.streak_status("thief", now=1.1)
        self.assertEqual(stolen_status["devices"][0]["streak_days"], 0)
        settled = ex.submit_result("honest", lease["shard_id"], out, kernel_ms=0.0, now=1.2)
        self.assertTrue(settled["settled"])
        self.assertGreaterEqual(settled["paid_micro"], 200_000)
        self.assertEqual(ex.balance("h"), settled["paid_micro"])
        self.assertEqual(job.remaining_escrow_micro, 0)
        honest_status = ex.streak_status("honest", now=1.2)
        self.assertEqual(honest_status["devices"][0]["streak_days"], 1)


if __name__ == "__main__":
    unittest.main()
