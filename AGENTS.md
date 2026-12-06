# Ruby fork development

- Keep fork-specific kernels and runtime flag parsing in separate files. Keep changes to existing paths limited to the hooks needed to select the new implementation or fall back to the existing one.
- Reuse existing build options and environment variables when they already control the requested behavior. Add a flag only for a distinct setting. Document whether it is evaluated at build time or at startup, its default, and any dependency on an existing option.
