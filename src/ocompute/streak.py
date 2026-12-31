"""Compute Streak — daily gamification for verified, leased worker jobs.

A device's streak grows on each calendar day it completes at least one leased
and verified job. Unverified or lease-less results never count. Missed days
halve the streak (floor) once per missed day. Payouts use integer micro-credits
and basis-point multipliers so there is no float drift.

Jackpots are decided after verification from HMAC-SHA256(server_secret, job_id:shard_id),
so a worker cannot pick a winning id and a test can replay the same roll.

Fleet combo: if every registered *online* node finishes at least one verified
job on the same calendar day, that day's payouts are multiplied by 3/2. Combo
stacks multiplicatively with the streak multiplier (and with a jackpot).

Weekly boss: one designated job per ISO week. If every shard is verified by
Sunday 23:59:59.999999 in the configured timezone, a bonus pool is split by
verified contribution share and each contributor gets a badge.

Streak bonuses are platform-issued credits. Buyer escrow still pays the base
shard payout and fee; extra multiplier, jackpot, combo, and boss credits are
minted so the double-entry conservation invariant continues to hold.

    python -m ocompute.streak status
    python -m ocompute.streak status --host studio-m3
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import secrets
import threading
from dataclasses import dataclass, field
from datetime import date, datetime, time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

MICRO_PER_CREDIT = 1_000_000
BPS_DEN = 10_000  # 10_000 bps == 1.0x


def default_streak_path() -> Path:
    env = os.environ.get("OCOMPUTE_STREAK_PATH")
    if env:
        return Path(env)
    return Path.home() / ".config" / "ocompute" / "streak.json"


def apply_bps(amount_micro: int, multiplier_bps: int) -> int:
    """Floor(`amount * multiplier_bps / 10_000`). All payout math goes through here."""
    if amount_micro < 0 or multiplier_bps < 0:
        raise ValueError("amount_micro and multiplier_bps must be non-negative")
    return (int(amount_micro) * int(multiplier_bps)) // BPS_DEN


def split_pool(pool_micro: int, shares: dict[str, int]) -> dict[str, int]:
    """Split `pool_micro` by integer shares using the largest-remainder method.

    Remainders that tie go to the lexicographically smaller host id, so a replay
    pays the same nodes the same amounts.
    """
    if pool_micro < 0:
        raise ValueError("pool_micro must be non-negative")
    total = sum(int(v) for v in shares.values())
    if pool_micro == 0 or total <= 0:
        return {host: 0 for host in shares}
    floors: dict[str, int] = {}
    remainders: list[tuple[int, str]] = []
    paid = 0
    for host, share in shares.items():
        n = int(share)
        raw = pool_micro * n
        floor = raw // total
        floors[host] = floor
        paid += floor
        remainders.append((raw % total, host))
    leftover = pool_micro - paid
    remainders.sort(key=lambda item: (-item[0], item[1]))
    for i in range(leftover):
        floors[remainders[i][1]] += 1
    return floors


def jackpot_digest(secret: bytes, job_id: str, shard_id: str) -> str:
    msg = f"{job_id}:{shard_id}".encode("utf-8")
    return hmac.new(secret, msg, hashlib.sha256).hexdigest()


def is_jackpot(secret: bytes, job_id: str, shard_id: str, odds: int) -> bool:
    """True when the auditable roll lands in 1/`odds`. `odds <= 0` disables jackpots."""
    if odds <= 0:
        return False
    digest = jackpot_digest(secret, job_id, shard_id)
    return int(digest[:16], 16) % int(odds) == 0


def calendar_day(ts: float, tz_name: str) -> date:
    return datetime.fromtimestamp(ts, tz=ZoneInfo(tz_name)).date()


def iso_week_id(day: date) -> str:
    year, week, _ = day.isocalendar()
    return f"{year}-W{week:02d}"


def parse_iso_week(week: str) -> tuple[int, int]:
    year_s, week_s = week.split("-W", 1)
    year, week_n = int(year_s), int(week_s)
    date.fromisocalendar(year, week_n, 1)  # validates
    return year, week_n


def sunday_end(week: str, tz_name: str) -> datetime:
    year, week_n = parse_iso_week(week)
    sunday = date.fromisocalendar(year, week_n, 7)
    tz = ZoneInfo(tz_name)
    return datetime.combine(sunday, time(23, 59, 59, 999999), tzinfo=tz)


@dataclass
class StreakConfig:
    timezone: str = "America/Edmonton"
    step_bps: int = 500  # +0.05x per streak day
    cap_bps: int = 20_000  # 2.0x
    jackpot_odds: int = 200  # 1/200; 0 disables
    jackpot_mult: int = 50
    combo_num: int = 3
    combo_den: int = 2
    boss_pool_micro: int = 50 * MICRO_PER_CREDIT
    jackpot_secret: bytes | None = None

    def __post_init__(self) -> None:
        ZoneInfo(self.timezone)  # validate early
        if self.step_bps < 0 or self.cap_bps < BPS_DEN:
            raise ValueError("step_bps must be >= 0 and cap_bps must be >= 10000")
        if self.jackpot_odds < 0 or self.jackpot_mult < 1:
            raise ValueError("jackpot_odds must be >= 0 and jackpot_mult must be >= 1")
        if self.combo_num < 1 or self.combo_den < 1:
            raise ValueError("combo ratio must be positive")
        if self.boss_pool_micro < 0:
            raise ValueError("boss_pool_micro must be non-negative")
        if isinstance(self.jackpot_secret, str):
            self.jackpot_secret = self.jackpot_secret.encode("utf-8")

    @classmethod
    def from_env(cls) -> StreakConfig:
        secret = os.environ.get("OCOMPUTE_JACKPOT_SECRET")
        return cls(
            timezone=os.environ.get("OCOMPUTE_STREAK_TZ", "America/Edmonton"),
            step_bps=int(os.environ.get("OCOMPUTE_STREAK_STEP_BPS", "500")),
            cap_bps=int(os.environ.get("OCOMPUTE_STREAK_CAP_BPS", "20000")),
            jackpot_odds=int(os.environ.get("OCOMPUTE_JACKPOT_ODDS", "200")),
            jackpot_mult=int(os.environ.get("OCOMPUTE_JACKPOT_MULT", "50")),
            combo_num=int(os.environ.get("OCOMPUTE_COMBO_NUM", "3")),
            combo_den=int(os.environ.get("OCOMPUTE_COMBO_DEN", "2")),
            boss_pool_micro=int(os.environ.get("OCOMPUTE_BOSS_POOL_MICRO", str(50 * MICRO_PER_CREDIT))),
            jackpot_secret=secret.encode("utf-8") if secret else None,
        )

    def multiplier_bps(self, streak_days: int) -> int:
        days = max(0, int(streak_days))
        return min(self.cap_bps, BPS_DEN + days * self.step_bps)

    def combo_bps(self) -> int:
        return (BPS_DEN * self.combo_num) // self.combo_den


@dataclass
class DayLedger:
    verified: int = 0
    pre_combo_micro: int = 0
    paid_micro: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "verified": self.verified,
            "pre_combo_micro": self.pre_combo_micro,
            "paid_micro": self.paid_micro,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> DayLedger:
        return cls(
            verified=int(raw.get("verified", 0)),
            pre_combo_micro=int(raw.get("pre_combo_micro", 0)),
            paid_micro=int(raw.get("paid_micro", 0)),
        )


@dataclass
class DeviceStreak:
    host_id: str
    streak_days: int = 0
    last_active_day: str | None = None
    jackpots_won: int = 0
    badges: list[dict[str, Any]] = field(default_factory=list)
    days: dict[str, DayLedger] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "host_id": self.host_id,
            "streak_days": self.streak_days,
            "last_active_day": self.last_active_day,
            "jackpots_won": self.jackpots_won,
            "badges": list(self.badges),
            "days": {k: v.to_dict() for k, v in self.days.items()},
        }

    @classmethod
    def from_dict(cls, host_id: str, raw: dict[str, Any]) -> DeviceStreak:
        days = {k: DayLedger.from_dict(v) for k, v in dict(raw.get("days") or {}).items()}
        return cls(
            host_id=host_id,
            streak_days=int(raw.get("streak_days", 0)),
            last_active_day=raw.get("last_active_day"),
            jackpots_won=int(raw.get("jackpots_won", 0)),
            badges=list(raw.get("badges") or []),
            days=days,
        )


@dataclass
class BossWeek:
    week: str
    job_id: str
    pool_micro: int
    settled: bool = False
    missed_deadline: bool = False
    awards: dict[str, int] = field(default_factory=dict)
    badges: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "week": self.week,
            "job_id": self.job_id,
            "pool_micro": self.pool_micro,
            "settled": self.settled,
            "missed_deadline": self.missed_deadline,
            "awards": dict(self.awards),
            "badges": list(self.badges),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> BossWeek:
        return cls(
            week=str(raw["week"]),
            job_id=str(raw["job_id"]),
            pool_micro=int(raw["pool_micro"]),
            settled=bool(raw.get("settled", False)),
            missed_deadline=bool(raw.get("missed_deadline", False)),
            awards={str(k): int(v) for k, v in dict(raw.get("awards") or {}).items()},
            badges=list(raw.get("badges") or []),
        )


@dataclass
class VerifiedPayout:
    host_id: str
    base_micro: int
    paid_micro: int
    bonus_micro: int
    streak_days: int
    multiplier_bps: int
    jackpot: bool
    jackpot_digest: str
    combo_applied: bool
    day: str
    retroactive: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "host_id": self.host_id,
            "base_micro": self.base_micro,
            "paid_micro": self.paid_micro,
            "bonus_micro": self.bonus_micro,
            "streak_days": self.streak_days,
            "multiplier_bps": self.multiplier_bps,
            "jackpot": self.jackpot,
            "jackpot_digest": self.jackpot_digest,
            "combo_applied": self.combo_applied,
            "day": self.day,
            "retroactive": list(self.retroactive),
        }


class ComputeStreak:
    """Persisted per-device streak ledger, jackpot oracle, combo, and weekly boss."""

    def __init__(
        self,
        config: StreakConfig | None = None,
        path: str | Path | None = None,
        persist: bool = False,
    ) -> None:
        self.config = config or StreakConfig()
        self.path = Path(path) if path is not None else (default_streak_path() if persist else None)
        self._lock = threading.RLock()
        self.devices: dict[str, DeviceStreak] = {}
        self.combo_days: set[str] = set()
        self.bosses: dict[str, BossWeek] = {}
        self.jackpot_log: list[dict[str, Any]] = []
        secret = self.config.jackpot_secret
        self._secret = secret if secret else secrets.token_bytes(32)
        if self.path is not None and self.path.exists():
            self._load_unlocked()
        elif secret is None and self.path is not None:
            self._save_unlocked()

    @property
    def secret(self) -> bytes:
        return self._secret

    def _today(self, ts: float) -> date:
        return calendar_day(ts, self.config.timezone)

    def _device(self, host_id: str) -> DeviceStreak:
        node = self.devices.get(host_id)
        if node is None:
            node = DeviceStreak(host_id=host_id)
            self.devices[host_id] = node
        return node

    def effective_streak(self, host_id: str, ts: float) -> int:
        """Streak after missed-day halvings, without counting today as a miss."""
        with self._lock:
            return self._effective_unlocked(self._device(host_id), self._today(ts))

    def _effective_unlocked(self, device: DeviceStreak, today: date) -> int:
        if not device.last_active_day:
            return 0
        last = date.fromisoformat(device.last_active_day)
        gap = (today - last).days
        missed = max(0, gap - 1)
        streak = int(device.streak_days)
        for _ in range(missed):
            streak //= 2
        return streak

    def _apply_misses_unlocked(self, device: DeviceStreak, today: date) -> None:
        device.streak_days = self._effective_unlocked(device, today)

    def multiplier_bps_for(self, streak_days: int) -> int:
        return self.config.multiplier_bps(streak_days)

    def status(self, ts: float | None = None, host_id: str | None = None) -> dict[str, Any]:
        import time as time_mod

        now = time_mod.time() if ts is None else ts
        today = self._today(now)
        day_s = today.isoformat()
        week = iso_week_id(today)
        with self._lock:
            hosts = [host_id] if host_id else sorted(self.devices)
            devices = []
            for hid in hosts:
                device = self.devices.get(hid) or DeviceStreak(host_id=hid)
                streak = self._effective_unlocked(device, today)
                day = device.days.get(day_s) or DayLedger()
                devices.append(
                    {
                        "host_id": hid,
                        "streak_days": streak,
                        "multiplier_bps": self.config.multiplier_bps(streak),
                        "multiplier": f"{self.config.multiplier_bps(streak) / BPS_DEN:.2f}",
                        "last_active_day": device.last_active_day,
                        "jackpots_won": device.jackpots_won,
                        "verified_today": day.verified,
                        "paid_today_micro": day.paid_micro,
                        "badges": list(device.badges),
                    }
                )
            boss = self.bosses.get(week)
            return {
                "timezone": self.config.timezone,
                "day": day_s,
                "iso_week": week,
                "combo_today": day_s in self.combo_days,
                "combo_days": sorted(self.combo_days),
                "boss": None if boss is None else boss.to_dict(),
                "config": {
                    "step_bps": self.config.step_bps,
                    "cap_bps": self.config.cap_bps,
                    "jackpot_odds": self.config.jackpot_odds,
                    "jackpot_mult": self.config.jackpot_mult,
                    "combo_num": self.config.combo_num,
                    "combo_den": self.config.combo_den,
                    "boss_pool_micro": self.config.boss_pool_micro,
                },
                "devices": devices,
            }

    def designate_boss(
        self,
        job_id: str,
        week: str | None = None,
        pool_micro: int | None = None,
        ts: float | None = None,
    ) -> BossWeek:
        import time as time_mod

        now = time_mod.time() if ts is None else ts
        week_id = week or iso_week_id(self._today(now))
        parse_iso_week(week_id)
        pool = self.config.boss_pool_micro if pool_micro is None else int(pool_micro)
        if pool < 0:
            raise ValueError("pool_micro must be non-negative")
        with self._lock:
            existing = self.bosses.get(week_id)
            if existing is not None and existing.settled:
                raise ValueError(f"boss for {week_id} is already settled")
            boss = BossWeek(week=week_id, job_id=job_id, pool_micro=pool)
            self.bosses[week_id] = boss
            self._save_unlocked()
            return boss

    def on_verified(
        self,
        host_id: str,
        job_id: str,
        shard_id: str,
        base_micro: int,
        ts: float,
        active_host_ids: list[str],
    ) -> VerifiedPayout:
        """Record one leased, verified job and return the integer payout for this host."""
        if base_micro <= 0:
            raise ValueError("base_micro must be positive")
        today = self._today(ts)
        day_s = today.isoformat()
        with self._lock:
            device = self._device(host_id)
            self._apply_misses_unlocked(device, today)
            if device.last_active_day != day_s:
                device.streak_days += 1
                device.last_active_day = day_s

            digest = jackpot_digest(self._secret, job_id, shard_id)
            jackpot = is_jackpot(self._secret, job_id, shard_id, self.config.jackpot_odds)
            stacked = int(base_micro) * (self.config.jackpot_mult if jackpot else 1)
            mult_bps = self.config.multiplier_bps(device.streak_days)
            pre_combo = apply_bps(stacked, mult_bps)
            combo_already = day_s in self.combo_days
            # Combo already won today: pay 1.5x on this job immediately.
            # Combo not yet won: pay the pre-combo amount; a later completion may top the day up.
            paid = apply_bps(pre_combo, self.config.combo_bps()) if combo_already else pre_combo

            day = device.days.setdefault(day_s, DayLedger())
            day.verified += 1
            day.pre_combo_micro += pre_combo
            day.paid_micro += paid
            if jackpot:
                device.jackpots_won += 1
            self.jackpot_log.append(
                {
                    "host_id": host_id,
                    "job_id": job_id,
                    "shard_id": shard_id,
                    "digest": digest,
                    "jackpot": jackpot,
                    "day": day_s,
                }
            )

            retroactive: list[dict[str, Any]] = []
            combo_applied = combo_already
            if not combo_already and self._combo_ready_unlocked(day_s, active_host_ids):
                # Last active node just finished: raise every node's day total to 1.5x.
                # `paid` stays the pre-combo amount for this job; the combo delta for
                # this host (including this job) is in `retroactive`.
                self.combo_days.add(day_s)
                combo_applied = True
                retroactive = self._apply_combo_unlocked(day_s)

            self._save_unlocked()
            bonus = paid - int(base_micro)
            for item in retroactive:
                if item["host_id"] == host_id:
                    bonus += int(item["extra_micro"])
            return VerifiedPayout(
                host_id=host_id,
                base_micro=int(base_micro),
                paid_micro=paid,
                bonus_micro=bonus,
                streak_days=device.streak_days,
                multiplier_bps=mult_bps,
                jackpot=jackpot,
                jackpot_digest=digest,
                combo_applied=combo_applied,
                day=day_s,
                retroactive=retroactive,
            )

    def _combo_ready_unlocked(self, day_s: str, active_host_ids: list[str]) -> bool:
        active = [h for h in active_host_ids if h]
        if not active:
            return False
        for hid in active:
            device = self.devices.get(hid)
            if device is None:
                return False
            day = device.days.get(day_s)
            if day is None or day.verified < 1:
                return False
        return True

    def _apply_combo_unlocked(self, day_s: str) -> list[dict[str, Any]]:
        extras: list[dict[str, Any]] = []
        combo_bps = self.config.combo_bps()
        for device in self.devices.values():
            day = device.days.get(day_s)
            if day is None or day.pre_combo_micro <= 0:
                continue
            target = apply_bps(day.pre_combo_micro, combo_bps)
            extra = target - day.paid_micro
            if extra > 0:
                extras.append({"host_id": device.host_id, "extra_micro": extra, "day": day_s})
                day.paid_micro = target
            elif extra < 0:
                day.paid_micro = target
        return extras

    def on_job_complete(
        self,
        job_id: str,
        contributions: dict[str, int],
        ts: float,
    ) -> dict[str, Any] | None:
        """If `job_id` is this week's boss and Sunday EOD has not passed, split the pool."""
        today = self._today(ts)
        with self._lock:
            boss = None
            for candidate in self.bosses.values():
                if candidate.job_id == job_id:
                    boss = candidate
                    break
            if boss is None or boss.settled:
                return None
            deadline = sunday_end(boss.week, self.config.timezone)
            now_local = datetime.fromtimestamp(ts, tz=ZoneInfo(self.config.timezone))
            if now_local > deadline:
                boss.missed_deadline = True
                self._save_unlocked()
                return {
                    "week": boss.week,
                    "job_id": job_id,
                    "settled": False,
                    "missed_deadline": True,
                    "awards": {},
                }
            awards = split_pool(boss.pool_micro, {h: int(n) for h, n in contributions.items() if int(n) > 0})
            boss.awards = awards
            boss.settled = True
            badges = []
            for host, amount in awards.items():
                badge = {
                    "kind": "weekly_boss",
                    "week": boss.week,
                    "job_id": job_id,
                    "share_micro": amount,
                    "contribution": int(contributions.get(host, 0)),
                    "day": today.isoformat(),
                }
                badges.append(badge)
                self._device(host).badges.append(badge)
            boss.badges = badges
            self._save_unlocked()
            return {
                "week": boss.week,
                "job_id": job_id,
                "settled": True,
                "missed_deadline": False,
                "pool_micro": boss.pool_micro,
                "awards": awards,
                "badges": badges,
            }

    def _load_unlocked(self) -> None:
        assert self.path is not None
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        secret_hex = raw.get("jackpot_secret_hex")
        if secret_hex and self.config.jackpot_secret is None:
            self._secret = bytes.fromhex(secret_hex)
        self.devices = {
            hid: DeviceStreak.from_dict(hid, node) for hid, node in dict(raw.get("devices") or {}).items()
        }
        self.combo_days = set(raw.get("combo_days") or [])
        self.bosses = {w: BossWeek.from_dict(b) for w, b in dict(raw.get("bosses") or {}).items()}
        self.jackpot_log = list(raw.get("jackpot_log") or [])
        tz = raw.get("timezone")
        if tz:
            self.config.timezone = str(tz)

    def _save_unlocked(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "timezone": self.config.timezone,
            "jackpot_secret_hex": self._secret.hex(),
            "devices": {hid: node.to_dict() for hid, node in self.devices.items()},
            "combo_days": sorted(self.combo_days),
            "bosses": {w: b.to_dict() for w, b in self.bosses.items()},
            "jackpot_log": list(self.jackpot_log[-500:]),
        }
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(self.path)

    def save(self) -> None:
        with self._lock:
            self._save_unlocked()


def _cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ocompute.streak", description="Show Compute Streak status.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("status", help="per-device streak, multiplier, jackpots, combo and boss")
    st.add_argument("--host", default=None, help="limit the report to one host id")
    st.add_argument("--path", default=None, help="streak JSON path (default: OCOMPUTE_STREAK_PATH or ~/.config/ocompute/streak.json)")
    st.add_argument("--json", action="store_true", help="print raw JSON")
    args = parser.parse_args(argv)

    path = Path(args.path) if args.path else default_streak_path()
    engine = ComputeStreak(config=StreakConfig.from_env(), path=path, persist=True)
    report = engine.status(host_id=args.host)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    print(f"Compute Streak  day={report['day']}  tz={report['timezone']}  week={report['iso_week']}")
    print(f"  fleet combo today: {'yes' if report['combo_today'] else 'no'}")
    boss = report["boss"]
    if boss is None:
        print("  weekly boss: none designated")
    else:
        state = "settled" if boss["settled"] else ("missed deadline" if boss["missed_deadline"] else "open")
        print(f"  weekly boss: {boss['job_id']}  pool={boss['pool_micro']}  {state}")
    if not report["devices"]:
        print("  no devices recorded yet")
        return 0
    for d in report["devices"]:
        print(
            f"  {d['host_id']}: streak={d['streak_days']}  multiplier={d['multiplier']}x"
            f"  last_active={d['last_active_day']}  jackpots={d['jackpots_won']}"
            f"  verified_today={d['verified_today']}  badges={len(d['badges'])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
