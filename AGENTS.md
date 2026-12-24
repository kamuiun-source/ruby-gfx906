# Ruby fork development

- Keep fork-specific kernels and runtime flag parsing in separate files. Keep changes to existing paths limited to the hooks needed to select the new implementation or fall back to the existing one.
- Reuse existing build options and environment variables when they already control the requested behavior. Add a flag only for a distinct setting. Document whether it is evaluated at build time or at startup, its default, and any dependency on an existing option.
- On the shared local-llm Docker host, use `--rm` for one-off builds and benchmarks and save logs and launch settings on the host. Reuse stable service names. Keep at most one previous container for rollback when needed. Confirm existing cleanup targets with the user before removal and avoid global prune. Update the sibling `local-llm/docs/docker-inventory.md` when persistent containers change.
- On this host use the running Ruby image for both build and execution, including Muse. Set G9_IMAGE in scripts/local.env to the pinned Ruby image used for execution, leave G9_BUILD_IMAGE unset, and run scripts/build.sh against the common build/ as the host user. Do not create a per-model build image.
- Before benchmarking, check prior logs and reports. Reuse measurements (especially the OFF baseline) when the model, hardware, workload, and runtime settings are close enough that differences are unlikely to affect the conclusion. Cite the source and note any differences. Measure only missing metrics or materially changed conditions unless the user requests a fresh run. Explain any necessary repeat before starting it.
- For parallel work, use temporary worktrees. Have agents leave their changes uncommitted and transfer the complete changes, including new files, to the shared integration branch. Build once in its common build/ directory. After verifying that all intended changes are present and the build succeeds, remove the temporary worktrees and their disposable branches. Preserve unrelated or unintegrated work. Make the requested commit on the shared branch.

## Project ownership and handoff

- Ruby owns the inference engine and the KV cache lifecycle, including preparation, storage, loading, compatibility checks, validation and updates. Provide general API or CLI operations that accept profile data and prepared input from clients. Keep application prompts, image analysis and OpenCode session logic out of Ruby.
- [Studio](../ai-content-studio/AGENTS.md) owns folder image analysis, saving results, Ref2VA sequence prompts and graph construction, Ruby and ComfyUI clients, job tracking and the UI. [local-llm](../local-llm/AGENTS.md) owns experiments, shared prompt and workflow originals, OpenCode skills and plugins, and ComfyUI custom nodes.
- Keep runtime code in its owning project. Use documented API, CLI or data formats across projects. Avoid importing sibling source, assuming a fixed checkout layout or requiring another application just to start. External profiles are optional. Preserve normal inference when no cache profile is supplied.
- If a cross-project dependency is technically unavoidable or removing it would require duplicate maintenance, report it to the user and consult them before committing to a design. Explain what depends on what, why, the impact on standalone use and updates, the alternatives and your recommendation. If discovered mid-task, pause the affected change until the user responds. Continue independent work.
- Do not maintain parallel copies of code, configuration, prompts or workflows to achieve standalone operation. Bundled artifacts must be reproducible from one authoritative source. Apply edits only to that source.
- During handoff, document inputs, outputs, dependencies and update procedures. Verify standalone use without sibling checkouts, then check the integration. Switch callers before retiring old entry points. Avoid duplicate maintained implementations.

## Design decisions

1. Prioritize the user's stated goals and design constraints. Do not invent requirements for speculative future features or compatibility.
2. Before implementation, trace inputs to outputs. Identify the source of truth, who reads and writes each item, and when updates occur.
3. Among options that meet the requirements, favor existing mechanisms and shared originals. Minimize components to maintain and processing steps, and keep setup easy to reproduce.
4. If explicit constraints conflict or the design intent must change, explain the conflict, impact, options and recommendation. Consult the user before changing the affected part.
5. After implementation, test behavior and compare the actual data sources, execution paths, storage and reuse boundaries with the original intent. Check for unintended processing or maintenance work. Report discrepancies and anything unverified.
