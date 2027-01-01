"""oCompute Share — Peer-to-Peer Verified Compute-Sharing Clearinghouse.

"Rideshare / Turo for Idle Silicon":
- Idle hosts (Apple Silicon Macs, gaming GPUs, WebGPU browsers, FPGAs) join outbound
  with a thermal `duty_cap` (e.g. 0.40 = 40% cool mode) so home machines stay quiet.
- Buyers escrow integer micro-credits (`1_000_000` micro-credits = `$1.00`) for
  sharded compute jobs (`matmul_f64`, `gf_p_mac`, `lut4_stream`).
- Zero-trust payout verification (`oCompute Witness`):
  1. `freivalds`: O(N^2) randomized Freivalds check `A * (B * r) == C * r` over
     3 independent {-1, +1}^N vectors verifies O(N^3) GPU matmul in <1% compute.
  2. `canary`: Secret pre-solved trap shards mixed into batches catch lazy hosts.
  3. `hetero_quorum`: Requires matching digests across 2 distinct hardware vendors
     (e.g. `apple-metal` + `nvidia-cuda`) before releasing escrow.
- Double-entry conservation invariant holds after every operation:
  `sum(accounts.values()) + sum(active_escrow) == total_deposited`.
"""

from __future__ import annotations

import dataclasses
import hashlib
import http.server
import json
import math
import secrets
import socketserver
import threading
import time
from typing import Any

from .streak import ComputeStreak, StreakConfig, default_streak_path


MICRO_PER_CREDIT = 1_000_000  # 1 credit == 1,000,000 micro-credits (exact int math)


def _canonical_digest(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def freivalds_verify_matmul(
    a: list[list[float]],
    b: list[list[float]],
    c: list[list[float]],
    trials: int = 3,
    rel_tol: float = 1e-5,
    abs_tol: float = 1e-6,
) -> bool:
    """Verify `A @ B == C` in O(trials * N^2) floating-point ops instead of O(N^3)."""
    n = len(a)
    if n == 0 or len(b) == 0 or len(c) != n:
        return False
    k_dim = len(b)
    m = len(b[0])
    if any(len(row) != k_dim for row in a) or any(len(row) != m for row in b) or any(len(row) != m for row in c):
        return False

    rng = secrets.SystemRandom()
    for _ in range(max(1, trials)):
        r = [1.0 if rng.getrandbits(1) else -1.0 for _ in range(m)]
        # br = B @ r  (k_dim)
        br = [sum(b[j][col] * r[col] for col in range(m)) for j in range(k_dim)]
        # abr = A @ br (n)
        abr = [sum(a[row][j] * br[j] for j in range(k_dim)) for row in range(n)]
        # cr = C @ r   (n)
        cr = [sum(c[row][col] * r[col] for col in range(m)) for row in range(n)]
        for x, y in zip(abr, cr):
            if not math.isclose(x, y, rel_tol=rel_tol, abs_tol=abs_tol):
                return False
    return True


def _eval_gf_p_mac(params: dict[str, Any], data: list[int]) -> int:
    mod = int(params["p"])
    scale = int(params["scale"])
    bias = int(params["bias"])
    return sum(((int(x) * scale + bias) % mod) for x in data) % mod


@dataclasses.dataclass
class HostNode:
    host_id: str
    owner_account: str
    vendor: str  # e.g. "apple-metal", "nvidia-cuda", "webgpu-browser", "lattice-fpga"
    device_label: str
    duty_cap: float = 0.40
    reputation: float = 1.0
    verified_shards: int = 0
    slashed_shards: int = 0
    earned_micro: int = 0
    next_eligible_ts: float = 0.0
    last_heartbeat_ts: float = dataclasses.field(default_factory=time.time)
    online: bool = True


@dataclasses.dataclass
class MarketShard:
    shard_id: str
    job_id: str
    index: int
    op: str
    params: dict[str, Any]
    data: Any
    payout_micro: int
    fee_micro: int
    verification: str  # "freivalds" | "exact" | "hetero_quorum"
    is_canary: bool = False
    expected_canary_out: Any = None
    status: str = "PENDING"  # PENDING | LEASED | QUORUM_WAIT | VERIFIED
    leased_by: str | None = None
    lease_expires_at: float = 0.0
    quorum_votes: dict[str, tuple[str, str, Any]] = dataclasses.field(default_factory=dict)
    # vendor -> (host_id, digest, result)
    result: Any = None
    verified_by_hosts: list[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class MarketJob:
    job_id: str
    buyer_account: str
    op: str
    verification: str
    total_escrow_micro: int
    remaining_escrow_micro: int
    shard_ids: list[str]
    created_at: float = dataclasses.field(default_factory=time.time)


class ComputeShareExchange:
    """Thread-safe escrow ledger, thermal-aware host scheduler, and witness verifier."""

    PLATFORM_ACCOUNT = "thoughtscape_treasury"

    def __init__(
        self,
        fee_bps: int = 1000,
        lease_ttl_sec: float = 30.0,
        streak: ComputeStreak | bool | None = True,
        streak_config: StreakConfig | None = None,
        streak_path: str | None = None,
        streak_persist: bool = False,
    ) -> None:
        if not (0 <= fee_bps <= 5000):
            raise ValueError("fee_bps must be in [0, 5000]")
        self.fee_bps = fee_bps
        self.lease_ttl_sec = lease_ttl_sec
        self._lock = threading.RLock()
        self.accounts: dict[str, int] = {self.PLATFORM_ACCOUNT: 0}
        self.total_deposited_micro: int = 0
        self.hosts: dict[str, HostNode] = {}
        self.jobs: dict[str, MarketJob] = {}
        self.shards: dict[str, MarketShard] = {}
        self.alerts: list[dict[str, Any]] = []
        self._alert_callbacks: list[Any] = []
        if streak is False or streak is None:
            self.streak: ComputeStreak | None = None
        elif streak is True:
            self.streak = ComputeStreak(
                config=streak_config,
                path=streak_path,
                persist=streak_persist or streak_path is not None,
            )
        else:
            self.streak = streak

    # ------------------------------------------------------------------
    # Double-Entry Ledger & Invariant Audit
    # ------------------------------------------------------------------
    def deposit(self, account_id: str, amount_micro: int) -> int:
        if amount_micro <= 0:
            raise ValueError("amount_micro must be positive")
        with self._lock:
            self.accounts[account_id] = self.accounts.get(account_id, 0) + int(amount_micro)
            self.total_deposited_micro += int(amount_micro)
            self._assert_conservation_unlocked()
            return self.accounts[account_id]

    def balance(self, account_id: str) -> int:
        with self._lock:
            return self.accounts.get(account_id, 0)

    def _assert_conservation_unlocked(self) -> None:
        acct_sum = sum(self.accounts.values())
        escrow_sum = sum(j.remaining_escrow_micro for j in self.jobs.values())
        if acct_sum + escrow_sum != self.total_deposited_micro:
            raise AssertionError(
                f"Ledger conservation violated: accounts={acct_sum} + escrow={escrow_sum} != deposited={self.total_deposited_micro}"
            )

    # ------------------------------------------------------------------
    # Host Registration (Idle Macs / GPUs / Browsers with Cool Duty Cap)
    # ------------------------------------------------------------------
    def register_host(
        self,
        host_id: str,
        owner_account: str,
        vendor: str,
        device_label: str,
        duty_cap: float = 0.40,
    ) -> HostNode:
        duty = max(0.05, min(1.0, float(duty_cap)))
        with self._lock:
            self.accounts.setdefault(owner_account, 0)
            node = HostNode(
                host_id=host_id,
                owner_account=owner_account,
                vendor=vendor.strip().lower(),
                device_label=device_label,
                duty_cap=duty,
            )
            self.hosts[host_id] = node
            return node

    # ------------------------------------------------------------------
    # Buyer Job Submission + Escrow Lock + Optional Canary Trap Injection
    # ------------------------------------------------------------------
    def submit_job(
        self,
        buyer_account: str,
        op: str,
        shard_payloads: list[dict[str, Any]],
        payout_per_shard_micro: int,
        verification: str = "freivalds",
        inject_canary: bool = False,
    ) -> MarketJob:
        if not shard_payloads:
            raise ValueError("shard_payloads must not be empty")
        if payout_per_shard_micro <= 0:
            raise ValueError("payout_per_shard_micro must be positive")
        if verification not in ("freivalds", "exact", "hetero_quorum"):
            raise ValueError(f"Unsupported verification mode: {verification}")

        with self._lock:
            payloads = list(shard_payloads)
            canary_index: int | None = None
            canary_expected: Any = None
            if inject_canary and op == "gf_p_mac":
                c_params = {"p": 1_000_003, "scale": 37, "bias": 19}
                c_data = [11, 23, 47, 89, 131]
                canary_expected = _eval_gf_p_mac(c_params, c_data)
                canary_index = len(payloads)
                payloads.append({"params": c_params, "data": c_data})

            replicas = 2 if verification == "hetero_quorum" else 1
            fee_per_shard = (payout_per_shard_micro * replicas * self.fee_bps) // 10_000
            unit_escrow = payout_per_shard_micro * replicas + fee_per_shard
            total_escrow = unit_escrow * len(payloads)

            bal = self.accounts.get(buyer_account, 0)
            if bal < total_escrow:
                raise ValueError(f"Insufficient balance: have {bal}, need {total_escrow}")

            self.accounts[buyer_account] = bal - total_escrow
            jid = "job-" + secrets.token_hex(4)
            sids: list[str] = []
            for idx, item in enumerate(payloads):
                sid = f"{jid}-s{idx:03d}"
                is_can = canary_index is not None and idx == canary_index
                self.shards[sid] = MarketShard(
                    shard_id=sid,
                    job_id=jid,
                    index=idx,
                    op=op,
                    params=dict(item.get("params") or {}),
                    data=item.get("data"),
                    payout_micro=payout_per_shard_micro,
                    fee_micro=fee_per_shard,
                    verification=verification,
                    is_canary=is_can,
                    expected_canary_out=canary_expected if is_can else None,
                )
                sids.append(sid)

            job = MarketJob(
                job_id=jid,
                buyer_account=buyer_account,
                op=op,
                verification=verification,
                total_escrow_micro=total_escrow,
                remaining_escrow_micro=total_escrow,
                shard_ids=sids,
            )
            self.jobs[jid] = job
            self._assert_conservation_unlocked()
            return job

    # ------------------------------------------------------------------
    # Outbound Host Lease (Zero Open Router Ports + Thermal Duty Pacing)
    # ------------------------------------------------------------------
    def lease_shard(self, host_id: str, now: float | None = None) -> dict[str, Any] | None:
        ts = time.time() if now is None else now
        with self._lock:
            host = self.hosts.get(host_id)
            if host is None or host.reputation < 0.25:
                return None
            host.last_heartbeat_ts = ts
            host.online = True
            if ts < host.next_eligible_ts:
                return None

            self._sweep_expired_leases_unlocked(ts)

            for shard in self.shards.values():
                if shard.status == "VERIFIED":
                    continue
                if shard.verification == "hetero_quorum":
                    # Must come from a hardware vendor not yet represented in quorum_votes
                    if host.vendor in shard.quorum_votes:
                        continue
                    if shard.leased_by is not None and shard.leased_by != host_id and shard.lease_expires_at > ts:
                        continue
                else:
                    if shard.status != "PENDING":
                        continue

                shard.status = "LEASED" if shard.verification != "hetero_quorum" else "QUORUM_WAIT"
                shard.leased_by = host_id
                shard.lease_expires_at = ts + self.lease_ttl_sec
                return {
                    "shard_id": shard.shard_id,
                    "job_id": shard.job_id,
                    "op": shard.op,
                    "params": shard.params,
                    "data": shard.data,
                    "payout_micro": shard.payout_micro,
                    "duty_cap": host.duty_cap,
                }
            return None

    def _sweep_expired_leases_unlocked(self, ts: float) -> None:
        for s in self.shards.values():
            if s.status in ("LEASED", "QUORUM_WAIT") and s.leased_by and s.lease_expires_at <= ts:
                s.leased_by = None
                if s.status == "LEASED":
                    s.status = "PENDING"

    # ------------------------------------------------------------------
    # Witness Verification & Instant Atomic Micro-Credit Settlement
    # ------------------------------------------------------------------
    def submit_result(
        self,
        host_id: str,
        shard_id: str,
        result: Any,
        kernel_ms: float = 5.0,
        now: float | None = None,
    ) -> dict[str, Any]:
        ts = time.time() if now is None else now
        with self._lock:
            host = self.hosts.get(host_id)
            shard = self.shards.get(shard_id)
            if host is None or shard is None:
                raise KeyError("Unknown host_id or shard_id")
            if shard.status == "VERIFIED":
                return {"accepted": False, "reason": "already_verified"}
            if shard.leased_by != host_id or shard.lease_expires_at <= ts or shard.status not in ("LEASED", "QUORUM_WAIT"):
                return {"accepted": False, "settled": False, "reason": "not_leased"}

            job = self.jobs[shard.job_id]

            # Enforce thermal duty cooldown: if duty_cap=0.40 and kernel took 6ms, rest 9ms.
            work_s = max(0.0, float(kernel_ms) / 1000.0)
            rest_s = work_s * ((1.0 - host.duty_cap) / host.duty_cap) if host.duty_cap < 1.0 else 0.0
            host.next_eligible_ts = ts + rest_s

            # 1) Canary trap check
            if shard.is_canary and result != shard.expected_canary_out:
                return self._slash_host_unlocked(host, shard, "canary_mismatch")

            # 2) Mode-specific mathematical / cryptographic verification
            if shard.verification == "freivalds":
                a = shard.data["A"]
                b = shard.data["B"]
                if not isinstance(result, list) or not freivalds_verify_matmul(a, b, result, trials=3):
                    return self._slash_host_unlocked(host, shard, "freivalds_witness_failed")
                return self._settle_single_unlocked(job, shard, host, result, ts)

            if shard.verification == "exact":
                expected = _eval_gf_p_mac(shard.params, shard.data)
                if int(result) != expected:
                    return self._slash_host_unlocked(host, shard, "exact_witness_failed")
                return self._settle_single_unlocked(job, shard, host, result, ts)

            # 3) Cross-vendor heterogeneous quorum (e.g. Apple Metal + NVIDIA CUDA)
            if host.vendor in shard.quorum_votes:
                return {"accepted": False, "reason": "duplicate_vendor"}
            dig = _canonical_digest(result)
            shard.quorum_votes[host.vendor] = (host.host_id, dig, result)
            shard.leased_by = None
            if len(shard.quorum_votes) < 2:
                return {"accepted": True, "settled": False, "status": "awaiting_second_vendor"}

            votes = list(shard.quorum_votes.values())
            if votes[0][1] != votes[1][1]:
                # Quorum disagreement -> reset votes and flag without releasing escrow
                shard.quorum_votes.clear()
                shard.status = "PENDING"
                return {"accepted": False, "settled": False, "reason": "hetero_quorum_disagreement"}

            h1 = self.hosts[votes[0][0]]
            h2 = self.hosts[votes[1][0]]
            return self._settle_quorum_unlocked(job, shard, h1, h2, result, ts)

    def _slash_host_unlocked(self, host: HostNode, shard: MarketShard, reason: str) -> dict[str, Any]:
        host.slashed_shards += 1
        host.reputation = max(0.0, round(host.reputation - 0.4, 4))
        shard.leased_by = None
        shard.status = "PENDING"
        self._assert_conservation_unlocked()
        return {"accepted": False, "settled": False, "reason": reason, "host_reputation": host.reputation}

    def _settle_single_unlocked(
        self, job: MarketJob, shard: MarketShard, host: HostNode, result: Any, ts: float
    ) -> dict[str, Any]:
        total_debit = shard.payout_micro + shard.fee_micro
        job.remaining_escrow_micro -= total_debit
        self.accounts[host.owner_account] += shard.payout_micro
        self.accounts[self.PLATFORM_ACCOUNT] += shard.fee_micro
        host.earned_micro += shard.payout_micro
        host.verified_shards += 1
        shard.status = "VERIFIED"
        shard.leased_by = None
        shard.result = result
        shard.verified_by_hosts = [host.host_id]
        streak_info = self._apply_streak_unlocked(job, shard, [host], ts)
        boss_info = self._maybe_settle_boss_unlocked(job, ts)
        self._assert_conservation_unlocked()
        out = {
            "accepted": True,
            "settled": True,
            "paid_micro": shard.payout_micro,
            "platform_fee_micro": shard.fee_micro,
        }
        if streak_info:
            host_pay = streak_info["hosts"][host.host_id]
            out["paid_micro"] = host_pay["credited_micro"]
            out["streak"] = host_pay
        if boss_info:
            out["boss"] = boss_info
        return out

    def _settle_quorum_unlocked(
        self, job: MarketJob, shard: MarketShard, h1: HostNode, h2: HostNode, result: Any, ts: float
    ) -> dict[str, Any]:
        total_debit = (shard.payout_micro * 2) + shard.fee_micro
        job.remaining_escrow_micro -= total_debit
        for h in (h1, h2):
            self.accounts[h.owner_account] += shard.payout_micro
            h.earned_micro += shard.payout_micro
            h.verified_shards += 1
        self.accounts[self.PLATFORM_ACCOUNT] += shard.fee_micro
        shard.status = "VERIFIED"
        shard.leased_by = None
        shard.result = result
        shard.verified_by_hosts = [h1.host_id, h2.host_id]
        streak_info = self._apply_streak_unlocked(job, shard, [h1, h2], ts)
        boss_info = self._maybe_settle_boss_unlocked(job, ts)
        self._assert_conservation_unlocked()
        out = {
            "accepted": True,
            "settled": True,
            "paid_micro_each": shard.payout_micro,
            "platform_fee_micro": shard.fee_micro,
            "quorum_hosts": [h1.host_id, h2.host_id],
        }
        if streak_info:
            out["paid_micro_each"] = streak_info["hosts"][h1.host_id]["credited_micro"]
            out["streak"] = streak_info["hosts"]
        if boss_info:
            out["boss"] = boss_info
        return out

    def _active_host_ids_unlocked(self) -> list[str]:
        return [h.host_id for h in self.hosts.values() if h.online]

    def _mint_bonus_unlocked(self, host: HostNode, amount_micro: int) -> None:
        if amount_micro <= 0:
            return
        self.accounts[host.owner_account] = self.accounts.get(host.owner_account, 0) + int(amount_micro)
        host.earned_micro += int(amount_micro)
        self.total_deposited_micro += int(amount_micro)

    def _apply_streak_unlocked(
        self, job: MarketJob, shard: MarketShard, hosts: list[HostNode], ts: float
    ) -> dict[str, Any] | None:
        if self.streak is None:
            return None
        active = self._active_host_ids_unlocked()
        per_host: dict[str, Any] = {}
        retro_credited: set[tuple[str, str]] = set()
        for host in hosts:
            payout = self.streak.on_verified(
                host.host_id,
                job.job_id,
                shard.shard_id,
                shard.payout_micro,
                ts,
                active,
            )
            extra = payout.paid_micro - shard.payout_micro
            self._mint_bonus_unlocked(host, extra)
            credited = payout.paid_micro
            for item in payout.retroactive:
                key = (item["host_id"], item["day"])
                if key in retro_credited:
                    continue
                retro_credited.add(key)
                other = self.hosts.get(item["host_id"])
                if other is None:
                    continue
                self._mint_bonus_unlocked(other, int(item["extra_micro"]))
                if other.host_id == host.host_id:
                    credited += int(item["extra_micro"])
            info = payout.to_dict()
            info["credited_micro"] = credited
            per_host[host.host_id] = info
        return {"hosts": per_host}

    def _maybe_settle_boss_unlocked(self, job: MarketJob, ts: float) -> dict[str, Any] | None:
        if self.streak is None:
            return None
        if any(self.shards[sid].status != "VERIFIED" for sid in job.shard_ids):
            return None
        contributions: dict[str, int] = {}
        for sid in job.shard_ids:
            for hid in self.shards[sid].verified_by_hosts:
                contributions[hid] = contributions.get(hid, 0) + 1
        result = self.streak.on_job_complete(job.job_id, contributions, ts)
        if not result or not result.get("settled"):
            return result
        for hid, amount in dict(result.get("awards") or {}).items():
            host = self.hosts.get(hid)
            if host is not None:
                self._mint_bonus_unlocked(host, int(amount))
        return result

    def streak_status(self, host_id: str | None = None, now: float | None = None) -> dict[str, Any]:
        if self.streak is None:
            return {"enabled": False, "devices": []}
        ts = time.time() if now is None else now
        report = self.streak.status(ts=ts, host_id=host_id)
        report["enabled"] = True
        return report

    def designate_boss(
        self,
        job_id: str,
        week: str | None = None,
        pool_micro: int | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        if self.streak is None:
            raise ValueError("streak system is disabled")
        if job_id not in self.jobs:
            raise KeyError("Unknown job_id")
        ts = time.time() if now is None else now
        with self._lock:
            boss = self.streak.designate_boss(job_id, week=week, pool_micro=pool_micro, ts=ts)
            # If the job is already fully verified, settle immediately.
            job = self.jobs[job_id]
            settled = self._maybe_settle_boss_unlocked(job, ts)
            self._assert_conservation_unlocked()
            out = boss.to_dict()
            if settled:
                out["settlement"] = settled
            return out


    def on_alert(self, callback: Any) -> None:
        with self._lock:
            self._alert_callbacks.append(callback)

    def record_heartbeat(self, host_id: str, now: float | None = None) -> dict[str, Any]:
        ts = time.time() if now is None else now
        with self._lock:
            h = self.hosts[host_id]
            was_offline = not h.online
            h.last_heartbeat_ts = ts
            h.online = True
            if was_offline:
                evt = {"event": "NODE_RECOVERED", "host_id": h.host_id, "label": h.device_label, "ts": ts}
                self.alerts.append(evt)
                for cb in list(self._alert_callbacks):
                    cb(evt)
            return {"host_id": h.host_id, "online": True, "ts": ts}

    def check_heartbeats(self, offline_after_sec: float = 25.0, now: float | None = None) -> list[dict[str, Any]]:
        """Detect silent/dropped compute nodes, emit NODE_OFFLINE alerts, and immediately fail over leased shards."""
        ts = time.time() if now is None else now
        fired: list[dict[str, Any]] = []
        with self._lock:
            for h in self.hosts.values():
                if h.online and (ts - h.last_heartbeat_ts) > offline_after_sec:
                    h.online = False
                    requeued: list[str] = []
                    for s in self.shards.values():
                        if s.leased_by == h.host_id and s.status in ("LEASED", "QUORUM_WAIT"):
                            s.leased_by = None
                            if s.status == "LEASED":
                                s.status = "PENDING"
                            requeued.append(s.shard_id)
                    evt = {
                        "event": "NODE_OFFLINE",
                        "host_id": h.host_id,
                        "label": h.device_label,
                        "vendor": h.vendor,
                        "silence_sec": round(ts - h.last_heartbeat_ts, 2),
                        "requeued_shards": requeued,
                        "ts": ts,
                    }
                    self.alerts.append(evt)
                    fired.append(evt)
                    for cb in list(self._alert_callbacks):
                        cb(evt)
        return fired

    def summary(self) -> dict[str, Any]:
        with self._lock:
            self._assert_conservation_unlocked()
            return {
                "total_deposited_micro": self.total_deposited_micro,
                "platform_revenue_micro": self.accounts[self.PLATFORM_ACCOUNT],
                "active_escrow_micro": sum(j.remaining_escrow_micro for j in self.jobs.values()),
                "hosts_online": len(self.hosts),
                "verified_shards": sum(1 for s in self.shards.values() if s.status == "VERIFIED"),
                "pending_shards": sum(1 for s in self.shards.values() if s.status != "VERIFIED"),
            }


class ComputeShareHTTPServer:
    """Zero-dependency HTTP JSON API wrapping ComputeShareExchange."""

    def __init__(self, exchange: ComputeShareExchange | None = None, host: str = "127.0.0.1", port: int = 0) -> None:
        self.exchange = exchange or ComputeShareExchange(
            streak_config=StreakConfig.from_env(),
            streak_path=str(default_streak_path()),
            streak_persist=True,
        )
        self.host = host
        self._requested_port = port
        self._httpd: socketserver.ThreadingMixIn | Any = None
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    def start(self) -> str:
        ex = self.exchange

        class _ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _reply(self, code: int, obj: dict[str, Any]) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _body(self) -> dict[str, Any]:
                n = int(self.headers.get("Content-Length") or "0")
                return json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}

            def do_GET(self) -> None:
                if self.path == "/v1/market/summary":
                    self._reply(200, ex.summary())
                elif self.path == "/v1/streak" or self.path.startswith("/v1/streak?"):
                    self._reply(200, ex.streak_status())
                elif self.path.startswith("/v1/streak/"):
                    host = self.path.split("/v1/streak/", 1)[1]
                    self._reply(200, ex.streak_status(host_id=host))
                elif self.path.startswith("/v1/ledger/"):
                    acct = self.path.split("/v1/ledger/", 1)[1]
                    self._reply(200, {"account": acct, "balance_micro": ex.balance(acct)})
                else:
                    self._reply(404, {"error": "not_found"})

            def do_POST(self) -> None:
                try:
                    b = self._body()
                    if self.path == "/v1/ledger/deposit":
                        bal = ex.deposit(b["account"], int(b["amount_micro"]))
                        self._reply(200, {"account": b["account"], "balance_micro": bal})
                    elif self.path == "/v1/hosts/register":
                        h = ex.register_host(
                            b["host_id"],
                            b["owner_account"],
                            b["vendor"],
                            b.get("device_label", b["host_id"]),
                            float(b.get("duty_cap", 0.40)),
                        )
                        self._reply(200, {"host_id": h.host_id, "duty_cap": h.duty_cap})
                    elif self.path == "/v1/jobs/submit":
                        job = ex.submit_job(
                            b["buyer_account"],
                            b["op"],
                            b["shards"],
                            int(b["payout_per_shard_micro"]),
                            b.get("verification", "freivalds"),
                            bool(b.get("inject_canary", False)),
                        )
                        self._reply(200, {"job_id": job.job_id, "shards": job.shard_ids, "escrow_micro": job.total_escrow_micro})
                    elif self.path == "/v1/shards/lease":
                        lease = ex.lease_shard(b["host_id"])
                        self._reply(200, {"lease": lease})
                    elif self.path == "/v1/shards/submit":
                        out = ex.submit_result(
                            b["host_id"],
                            b["shard_id"],
                            b["result"],
                            float(b.get("kernel_ms", 5.0)),
                        )
                        self._reply(200, out)
                    elif self.path == "/v1/streak/boss":
                        boss = ex.designate_boss(
                            b["job_id"],
                            week=b.get("week"),
                            pool_micro=int(b["pool_micro"]) if "pool_micro" in b else None,
                        )
                        self._reply(200, boss)
                    else:
                        self._reply(404, {"error": "not_found"})
                except Exception as exc:
                    self._reply(400, {"error": str(exc)})

        self._httpd = _ThreadedServer((self.host, self._requested_port), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return f"http://{self.host}:{self.port}"

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
