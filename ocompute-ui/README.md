# ocompute-ui

Live fleet dashboard for [ocompute](https://github.com/tjamescouch/ocompute). This package draws the page. It does not schedule work, compile kernels, or import ocompute.

It reads one HTTP interface on a running coordinator:

| Path | Body |
|---|---|
| `GET /state` | one JSON snapshot |
| `GET /events` | the same snapshots as Server-Sent Events |
| `GET /schema` | field names of a snapshot |

A snapshot has `job`, `job_state`, `tiles`, `done`, `grid`, `nodes`, `order`, `progress`, `recent`, `compiles`, `now`, `colors` and `trust`. Each node has `name`, `backend`, `status`, `why`, `tiles`, `leases`, `busy`, `jobs_per_s`, `witness_pass`, `witness_fail`, `witness_rate`, `spark`, `color` and `compiling`. `recent` carries `job_submitted`, `tile_dispatched`, `compile_start`, `compile_end`, `tile_done` and `witness_verdict`. `compiles` keeps the latest compile events after `recent` has moved on.

The page draws those events on a canvas: a job arrives, tiles fly out to each node lane, a compile is marked JIT, tiles return, and each Witness verdict is marked pass or fail.

## Run

Start a coordinator that serves the observation interface, then this dashboard:

```sh
python3 -m ocompute.demo --dashboard
```

That command starts the coordinator, serves observation on port 7422, and starts this UI on port 7421. Open `http://127.0.0.1:7421/`.

Or run the two processes yourself:

```sh
python3 -m ocompute.demo --observe --observe-port 7422
python3 -m ocompute_ui --observe http://127.0.0.1:7422 --port 7421
```

`--nodes host:port,...` on the demo adds listening workers. On each other machine: `python3 -m ocompute.worker --listen 0.0.0.0:7420`. `--simulate 3` starts local TCP workers when no other machine is at hand.

## Install

```sh
pip install -e .
```

Python 3.10 or later. No third-party packages.

## Test

```sh
pip install -e ".[test]" && python -m pytest
```

The tests start a stub observation server. They do not import ocompute.

## License

[MIT](./LICENSE) © 2027 James Couch
