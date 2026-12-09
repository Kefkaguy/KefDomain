# Managed sequential model handoff

The first grounded action experiment is verified locally. Run `run-ix_glgaq` reused `bench-001` triad evidence: Qwen independently proposed a seat width of 7.2, Blender measured 7.199999809265137, the five protected objects retained their geometry summaries, and the original artifacts remained unchanged. The unresolved supporting-leg negative control was rejected before inference or modeling.

The next experiment runs fresh perception and grounding, exits the Molmo subprocess, starts an owned local llama-server, waits for its /health readiness, then runs Qwen interpretation and the grounded editor. It shuts down only the server process that it started. It refuses to run when an existing listener occupies port 8080. The user must stop any preexisting Qwen server before this experiment. It logs stages, durations, model command, and the final verification in a new task directory. The parent process does not import the GPU model libraries. The first test uses an already calibrated inspection; initial scene creation and view selection are separate.

The server command uses the contributor's previously working llama.cpp flags, with a user-supplied Hugging Face model specification. The model cache must be present for cached loading; network access may be required by llama.cpp. The runner is not a general model scheduler and does not support concurrent GPU inference. Hard termination of the runner itself may bypass normal cleanup; check running processes in that case.

Example (PowerShell):

```powershell
$env:HF_HOME = "$HOME\AIModels\huggingface"
$env:LLAMA_CACHE = "$HOME\AIModels\llama"
.\.venv\Scripts\python.exe scripts/run_grounded_task.py --inspection outputs/generic_inspections/run-amjwxz1i --view positive_y --target "backrest panel" --goal "Increase the backrest local Y dimension by exactly 20 percent. Preserve all other attributes and objects." --expect-axis y --expect-factor 1.2 --output outputs/managed_tasks/bench-002 --blender "$blender" --server-model "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M" --trust-remote-code
```

Expected on the known fixture: local Y thickness 0.25 → 0.30; all other dimensions, location, rotation, material specification and protected geometry summaries unchanged. A missing or ambiguous perception must block the edit; success is not guaranteed. The generated views use newly computed framing. Geometry checks do not prove structural safety, exact mesh identity, collision clearance or semantic accuracy.

Runtime verification of managed process startup/cleanup, lint and unit tests remains pending.

Health endpoint reference: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
