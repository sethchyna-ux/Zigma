# Zigma Project Memory

Last updated: 2026-11-13

## Repository

- Active implementation worktree: `/Volumes/laptopcard/Zigma-look-over-zigma-paceholders-b261673f`
- Branch: `kepler/look-over-zigma-paceholders`
- Latest committed implementation includes the Zircon UI bundle and dataset-size unit fix.
- The user's main-drive checkout is `/Users/yocan/Zigma`; it contains user-local changes and must not be overwritten wholesale.

## Distributed training topology

- Mac coordinator: Apple M4, WGPU/Metal.
- Arch worker: NVIDIA GTX 1070, WGPU/Vulkan, node ID `validated-gtx1070`.
- Arch worker listens on `0.0.0.0:50052`.
- Direct Ethernet interfaces:
  - Mac `en4`: `169.254.164.34/16` (also `10.77.0.1/30` when configured).
  - Arch `eno1`: currently `169.254.115.47/16`.
- Current worker endpoint: `http://169.254.115.47:50052`.
- Verify the route is on `en4` and TCP succeeds before training:

```sh
route -n get 169.254.115.47
nc -vz -G 3 169.254.115.47 50052
```

- A stale macOS ARP entry previously mapped the worker IP to the Mac's own MAC. Repair with the worker's current MAC when necessary:

```sh
sudo arp -d 169.254.115.47
sudo arp -s 169.254.115.47 4e:99:a3:e5:9b:e1
```

- If the worker IP or interface changes, inspect on Arch with `ip -4 addr show dev eno1` and `ss -ltnp 'sport = :50052'`.

For persistent configuration, use the Mac network service for `en4` (discover
the service name with `networksetup -listallhardwareports`) and set it to
`10.77.0.1 / 255.255.255.252`. On Arch, disable DHCP/link-local management on
`eno1` and configure `10.77.0.2/30` with NetworkManager or systemd-networkd.
Do not rely on `169.254.*` for a multi-hour training run.

## Active long training run

- Persistent tmux session: `zigma-50m-final-20261113-153137`
- Attach:

```sh
tmux attach -t zigma-50m-final-20261113-153137
```

- Model: 50.6M parameters, `seq-len 128`, batch size 8, WGPU distributed pipeline.
- Dataset: `/Users/yocan/Zigma/data/master_train.txt` (28,218,713 bytes; 28.22 MB / 26.91 MiB; byte-level streaming).
- Resume source: step-8,500 checkpoint from the prior interrupted run.
- Target: step 10,000.
- Checkpoint interval: every 500 steps; retain latest 3.
- Output directory: `/Users/yocan/Zigma/checkpoints/remote-50m-resume-final-20261113-153137`
- Log: `/Users/yocan/Zigma/checkpoints/remote-50m-resume-final-20261113-153137.log`
- Large JSON checkpoints are slow to load/write; allow several minutes for deserialization.

## Prior checkpoints and recovery

- Safe prior checkpoint: `/Users/yocan/Zigma/checkpoints/remote-50m-master-10k-resume500-20261113-013419/step_00008500/checkpoint.json`
- Earlier run stopped around step 8,550 after the direct link failed; checkpoints through step 8,500 are valid.
- If the active session stops, resume from the newest complete `checkpoint.json` with `--resume`, the same dataset, model dimensions, and `--checkpoint-interval 500`.

## Performance expectations

- 50M split run currently averages roughly 6,000 ms per individual step and about 20–21 tokens/sec.
- CLI telemetry is printed every 50 steps, but the reported milliseconds are for the individual step shown.
- Ethernet RPC contributes roughly 1 second per step; this is expected for the current synchronous layer split.
- After the run completes, compare `--micro-batches 2` and `4` to amortize synchronization, while keeping worker VRAM under the updated 7.5 GiB ceiling (leave driver/desktop headroom).

## GUI

- Clickable macOS bundle: `Zircon.app` in the active worktree.
- Finder/Terminal launcher: `Zircon.command`.
- The GUI is a native `eframe`/`egui` surface with background bridge tasks; backend training remains usable independently from the GUI.

## Important commands

Start the Arch worker:

```sh
cd /home/chyna/zigma-validation.70tiN3
cargo run -p zigma-node -- --worker --listen 0.0.0.0:50052 --node-id validated-gtx1070
```

Run a real-data distributed training job from the Mac:

```sh
cargo run -p zigma-cli -- \
  --train --training-backend wgpu --model-size 50m --vocab-size 256 \
  --seq-len 128 --batch-size 8 --steps 10000 \
  --checkpoint-interval 500 --keep-checkpoints 3 \
  --checkpoint-dir /Users/yocan/Zigma/checkpoints/remote-50m-run \
  --data /Users/yocan/Zigma/data/master_train.txt \
  --arch-worker http://169.254.115.47:50052
```

Test a completed checkpoint with deterministic generation:

```sh
cargo run -p zigma-cli -- \
  --generate --model-size 50m --vocab-size 256 --seq-len 128 \
  --checkpoint /path/to/checkpoint.json --prompt 'do you have' \
  --max-new-tokens 32 --temperature 0 --top-k 0 --top-p 1.0
```

## Validation status

- Workspace formatting, strict Clippy, workspace tests, and secret scanning passed after the architecture/UI implementation.
- Remote micro and 50M distributed smoke tests passed.
- Real-data micro training passed using `master_train.txt`.
- A 50M checkpoint loaded successfully for Apple Metal generation and produced recognizable early text.
