# CLI reference

Use the built-in help for the authoritative command list:

```bash
ursa --help
```

For subcommand-specific help:

```bash
ursa mcp-server --help
ursa exec --help
ursa rag-ingest --help
ursa rag-query --help
ursa self --help
```

## Common top-level commands

URSA configs can be
[layered with environment variables and CLI flags][configuration-files-cli-flags-and-environment-variables].

```bash
ursa --config config.yaml
ursa --print-config
ursa --config config.yaml --name my-agent --group default
ursa --config config.yaml --use-web
```

## Main subcommands

Current URSA installations include subcommands for:

- running the MCP server,
- managing groups,
- managing persistent agents,
- sharing/importing agents,
- managing persistent RAG collections,
- inspecting and managing the URSA installation,
- non-interactive execution.

Use `ursa --help` to confirm the exact set in your installed version.

## Self management

Installation status is available for every installation method:

```bash
ursa self status
```

It reports the URSA version, the installation's repository, applied patches,
and the running Python version and executable. Repository information comes
from the uv receipt or installed package metadata; local Git checkouts report
their origin. If the source is not recorded, it reports `unknown`.
For uv tool installations, it also reports the selected URSA extras and any
additional packages installed in the tool environment. The `Patches` line
follows `Additional packages` and lists filenames supplied to `self modify --patch`
in application order, or `none`. Patch names remain available after the original
files are removed and through later updates or changes to extras.

Run the complete health check with:

```bash
ursa self doctor
ursa self doctor --json
```

When URSA was installed with `uv tool install`, it can update itself while
preserving the installation recipe:

```bash
ursa self update
```

Use `modify` to change the recipe. Options can add extras or additional
packages, select an exact release or Git ref, install from another Git
repository, apply patches, and clear existing extras, additional packages, and
patches:

```bash
ursa self modify --extra dashboard
ursa self modify --with some-package
ursa self modify --version 1.2.3
ursa self modify --ref main
ursa self modify --git-repo https://github.com/your-org/ursa.git --ref my-branch
ursa self modify --git-repo ../ursa --patch first.patch second.patch
ursa self modify --patch fix.patch
ursa self modify --patch *.patch
ursa self modify --ref main --patch first.patch --patch second.patch
ursa self modify --clean
ursa self modify --clean --extra fm
```

`--git-repo` accepts a Git URL (including SSH) or a local repository path.
Repository locations, including scp-style SSH locations, are passed to Git
without rewriting their remote paths. Git creates the checkout and uv installs
from it; `self update` fetches into the same unpatched checkout at its selected ref.
It uses `uv tool upgrade` to preserve uv's saved resolver and build options,
including private indexes and `find-links`.
Without `--ref`, it selects that repository's default branch. With no repository
override, Git operations use the installation's existing Git source, or URSA's
upstream repository if it has none.

`--patch` accepts ordinary diffs and `git format-patch` output, including a series
in one file. Git's `mailsplit` and `mailinfo` commands read mailbox messages and
their patch payloads, which are applied individually in order with `git apply`.
Cover letters are skipped, but their base metadata is still used.
Files are applied in the order supplied; glob patterns such as
`*.patch` expand in filename order (including quoted patterns). To select the
base automatically, include `base-commit` metadata with
[`git format-patch --base=<commit>`](https://git-scm.com/docs/git-format-patch#_base_tree_information).
Otherwise, if the first patch is format-patch output, URSA tries its commit's
parent when that commit is available in the repository. When neither is available
(as with a plain diff), it uses the existing Git ref or the repository's default branch.
`--ref` always overrides automatic selection. `--version` cannot be combined
with `--git-repo` or `--patch`.

Patches require Git and are applied to a separate checkout. URSA starts the
installation only after every patch applies successfully. The patched checkout
is retained in an `ursa-sources` directory beside the uv tool directory.
Only the active managed checkout is retained. Changing sources or patches stages
a replacement, then removes superseded managed checkouts after installation
succeeds. A failed installation discards the replacement or restores the previous
revision when updating in place. Switching to a registry release removes the
managed checkout after that installation succeeds.
Later `self update` and changes to extras or additional packages reuse that
local source, retaining the patches. `--clean` clears existing extras,
additional packages, and patches. Unless another source or patch set is selected,
it reinstalls the same Git base revision without patches.
Options supplied alongside `--clean` are then applied, so
`--clean --patch new.patch` installs only the new patch set. To select a
different unpatched source, use `--version`, `--ref`, or `--git-repo`.

Run `ursa self modify --help` for the complete option list. For pip, Conda,
and other installations, use the same package manager that installed URSA;
`self update` and `self modify` will reject installations not managed by uv.

## Python callback API

::: ursa.cli.callbacks.HITLLogEventHandler
    options:
      show_root_heading: true
      show_source: true
