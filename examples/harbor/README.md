# Run URSA with Harbor

This example connects URSA's `ExecutionAgent` to
[Harbor](https://www.harborframework.com/docs/core-concepts) and includes
GPAW, Parthenon, and PyTorch installation tasks.

## Run a task

From this directory, install Python 3.12+, [uv](https://docs.astral.sh/uv/),
and Docker for Harbor's default environment. Set a provider credential, then:

```bash
export OPENAI_API_KEY=...
uv run harbor run \
  --path benchmark/tasks/install-pytorch \
  --agent ursa.integrations.harbor:UrsaHarborAgent \
  --agent-kwarg config="$PWD/ursa.yaml" \
  --model openai/openai:gpt-5.4-nano
```

A successful task reports reward `1`; inspect results with `uv run harbor view
jobs`. Use `--path benchmark/tasks` to run all included tasks.

To continue a completed trial locally, run:

```bash
uv run harbor trial handoff jobs/<job>/<trial>
```

Handoff imports the trial checkpoint into its recorded, existing URSA group and
opens the TUI; the task container's files are not copied into the workspace.

### Add a task

Start with Harbor's generator, then follow its task tutorial and reference for
the generated instruction, environment, task, and verifier files:

```bash
uv run harbor task init --tasks-dir benchmark/tasks my-org/my-task
```

The official [task tutorial](https://www.harborframework.com/docs/tasks/task-tutorial),
[format reference](https://www.harborframework.com/docs/tasks), and
[publishing guide](https://www.harborframework.com/docs/tasks/publishing) cover
authoring and sharing tasks.

### Configure URSA

Harbor models use `<inference-provider>/<model-provider>:<model-name>`, such
as `ollama/ollama:gemma4:latest`. The inference provider must exist in
`ursa.yaml`; its `model_provider` allows omitting the model-provider prefix.
`--model` replaces the configured model, and Harbor
`[[environment.mcp_servers]]` entries are attached automatically. See the
[MCP task tutorial](https://www.harborframework.com/docs/tutorials/mcp-server-task).

### Advanced installation

The adapter installs Python and URSA with `uv` inside each task container.
`ursa_install_spec` must be a [PEP 508 requirement](https://peps.python.org/pep-0508/)
for `ursa-ai`. It defaults to the host checkout or installed version.

| Source | `ursa_install_spec` example |
| --- | --- |
| Package version | `ursa-ai==0.17.3` |
| Git revision | `ursa-ai @ git+https://github.com/lanl/ursa.git@main` |
| Local checkout | `ursa-ai @ file:///absolute/path/to/ursa` |
| Local wheel | `ursa-ai @ file:///absolute/path/to/ursa_ai-0.17.3-py3-none-any.whl` |
| Local sdist | `ursa-ai @ file:///absolute/path/to/ursa_ai-0.17.3.tar.gz` |

Quote the whole kwarg, including the package name and `@` for URL references;
bare paths and bare Git URLs are not requirements. Use `Path(...).resolve().as_uri()`
to create a file URL with spaces or platform-specific paths encoded correctly.
Local sources are uploaded before installation; checkouts exclude Git-ignored
and common secret files. An implicit host checkout is built into a wheel first.

```bash
uv run harbor run \
  --path benchmark/tasks/install-pytorch \
  --agent ursa.integrations.harbor:UrsaHarborAgent \
  --agent-kwarg config="$PWD/ursa.yaml" \
  --model openai/openai:gpt-5.4-nano \
  --agent-kwarg 'ursa_install_spec=ursa-ai @ file:///absolute/path/to/ursa' \
  --agent-kwarg ursa_extras=image \
  --agent-kwarg 'extra_packages=["numpy", "scipy"]'
```

Requirement extras and environment markers are preserved; the `harbor` extra
is always added. `ursa_extras` adds extras, and `extra_packages` installs
additional requirements alongside URSA.

The agent's native `config` is the complete URSA configuration before Harbor's
model and MCP layer are applied.
Secret and keyring references resolve on the host; only generated environment
references reach the runner, never host config or keyring files. Trial output
includes `agent/ursa.log`, lifecycle records in `agent/ursa.jsonl` (including
chat token usage), and `agent/ursa_result.out`.

## Singularity environment

Use this environment for direct runs:

```bash
--env ursa.integrations.harbor.singularity:DockerfileSingularityEnvironment
```

It builds `environment/Dockerfile` with Buildah, Podman, or Docker and converts
it to a SIF; no Apptainer definition is needed. Compute nodes need `apptainer`
or `singularity` plus one builder (Docker also needs a running daemon and
socket access). SIFs cache by build context in `$XDG_CACHE_HOME/ursa/harbor/sif`
or `~/.cache/ursa/harbor/sif`; concurrent builds share a lock. Set
`URSA_HARBOR_SIF_CACHE`, pass the environment constructor's
`singularity_image_cache_dir`, or use `prebuild --image-cache-dir` to choose a
shared cache.

`singularity_fakeroot` defaults to `None`: fakeroot is enabled with Apptainer
and disabled with Singularity. Passing
`--environment-kwarg singularity_fakeroot=true` or
`--environment-kwarg singularity_fakeroot=false` overrides this choice.
Apptainer is preferred when both runtimes are installed. A failed build or task
command that reports requiring root under Singularity warns that switching to
Apptainer may help.

With Apptainer fakeroot, writable overlays are created by
`apptainer overlay create --fakeroot --sparse` so their ownership matches the
container's user namespace. Overlay size follows `[environment].storage_mb`
(default 1024 MiB); Apptainer requires at least 64 MiB. Singularity and runs
without fakeroot retain the host-created ext3 overlay.
In single-UID fakeroot namespaces, APT runs as root and installs required
dependencies without optional recommendations, whose service accounts may
require unavailable UIDs. Explicit `apt-get --install-recommends` overrides this.
Runtime overlays and work directories honor `APPTAINER_TMPDIR` (with
`SINGULARITY_TMPDIR` as a fallback), or `SINGULARITY_TMPDIR` for Singularity,
before the system temporary directory. Point these at node-local storage on
HPC systems; download archives can still use a shared `TMPDIR`.

Set `APPTAINER_CONFIGDIR` and `APPTAINER_CACHEDIR` to keep instance metadata,
logs, and downloads off your home quota (use the `SINGULARITY_` equivalents for
Singularity). Set `XDG_CACHE_HOME` for URSA's other caches and
`URSA_HARBOR_PROXY_TMPDIR` for private proxy sockets, which otherwise use `/tmp`.
Create these directories before launching jobs. Keep the proxy directory path
short enough that its `ursa-net-XXXXXXXX/host.sock` suffix fits the platform's
Unix socket path limit.

Validate tasks against URSA's Singularity constraints, or warm the SIF cache,
without running an agent:

```bash
uv run -m ursa.integrations.harbor validate benchmark/tasks
uv run -m ursa.integrations.harbor prebuild benchmark/tasks
```

Prebuild includes separate verifier environments and every Compose service:
Dockerfile builds are built, and `image:` references are fetched as local SIFs.
Runs reuse these files from the same cache without contacting the registry.
Use `prebuild --force` to rebuild Dockerfiles and refresh fetched images.

### Staging downloads and package mirrors

When a cluster cannot reach a download site, stage exact build inputs on a
connected machine using a JSON manifest:

```json
{
  "version": 1,
  "files": [{
    "path": "docs/manual.pdf",
    "url": "https://example.org/manual.pdf",
    "sha256": "<64-character SHA-256 of the expected file>"
  }]
}
```

```bash
uv run -m ursa.integrations.harbor prefetch downloads.json --directory downloads
# Transfer downloads/ to the cluster, then verify without network access:
uv run -m ursa.integrations.harbor prefetch downloads.json --directory downloads --offline
```

`--mirror https://mirror.example/build-inputs/` or `--mirror /shared/downloads`
uses the manifest's relative paths at that mirror. Existing matching files are
reused; partial or mismatched downloads never replace an existing file. Copy
staged inputs into each task's build context and use Dockerfile `COPY` instructions
instead of downloading them. Prebuild does not rewrite arbitrary Dockerfiles.

Agent installations inside Apptainer/Singularity inherit explicit host package
source settings: `UV_DEFAULT_INDEX`, `UV_INDEX`, `UV_INDEX_URL`,
`UV_EXTRA_INDEX_URL`, `UV_FIND_LINKS`, `UV_NO_INDEX`, `UV_OFFLINE`,
`UV_PYTHON_INSTALL_MIRROR`, `PIP_INDEX_URL`, `PIP_EXTRA_INDEX_URL`,
`PIP_FIND_LINKS`, `PIP_NO_INDEX`, `NPM_CONFIG_REGISTRY` (or its lowercase form),
and `JULIA_PKG_SERVER`. `UV_CONCURRENT_DOWNLOADS`, `UV_HTTP_TIMEOUT`, and
`UV_HTTP_RETRIES` also propagate, so installations can tolerate a slower proxy.
For example, serve a wheelhouse over HTTP and set
`UV_FIND_LINKS=https://mirror.example/wheels/` and `UV_NO_INDEX=1`. Include all
transitive dependencies and wheels for the container's Python/platform. Local
paths must also be mounted at the same container path. Python interpreter,
OS-package, and native agent downloads need their own sources or cached install
layers; a wheelhouse alone does not cover them. Dockerfile package sources must
be configured in the Dockerfile itself.

Explicit per-command environment settings override these host defaults.
Package source settings participate in the agent install layer cache key; use
the same settings during prebuild and runs.

### Agent install layers

Prebuild can cache the complete installation, including system packages and
installed binaries, in a read-only overlay:

```bash
export URSA_HARBOR_AGENT_CACHE="/shared/$USER/ursa-agent-layers"
uv run -m ursa.integrations.harbor prebuild benchmark/tasks \
  --agent goose --agent claude-code --agent codex
```

Each installer runs in a fresh environment based on the task's main SIF, without
trial mounts, model credentials, inference, or verification. Only a successfully
installed, stopped overlay is published. Concurrent prebuilds share a lock.
Build overlays have at least 4 GiB of sparse capacity for temporary installer
files; this does not change the trial's writable storage setting.
Layers are keyed by the base image contents, agent/version, Harbor/runtime
version, fakeroot setting, host user/home, and working directory. Use the same
per-user cache on the prebuild and compute nodes.

Select a layer when starting the environment and use URSA's installed-agent
adapter so Harbor skips installation:

```bash
harbor run --path benchmark/tasks/example \
  --agent ursa.integrations.harbor.installed_agents:Goose \
  --model provider/model \
  --env ursa.integrations.harbor.singularity:DockerfileSingularityEnvironment \
  --environment-kwarg singularity_agent=goose
```

| Prebuild / `singularity_agent` name | Harbor agent import path |
| --- | --- |
| `ursa` | `ursa.integrations.harbor:UrsaHarborAgent` |
| `goose` | `ursa.integrations.harbor.installed_agents:Goose` |
| `claude-code` | `ursa.integrations.harbor.installed_agents:ClaudeCode` |
| `codex` | `ursa.integrations.harbor.installed_agents:Codex` |

Each trial mounts a private sparse copy of the cached installation read-only
beneath its own writable overlay; its writable Harbor directories are seeded
from that combined image. Filesystems that support reflinks share the copy's
unchanged blocks. The private copy also isolates filesystem mount metadata.
Trial changes never update the cached layer. An absent or mismatched layer fails
with instructions to prebuild it. The adapters retain normal Harbor installation
when no layer is selected. The original Harbor `goose` agent unconditionally
reinstalls, so use the adapter to benefit from the cached installation.
Separate verifier environments retain their own images without the agent layer.

For URSA, prebuild with `--agent ursa`, then add
`--environment-kwarg singularity_agent=ursa` to your usual URSA Harbor run.
The existing `UrsaHarborAgent` handles reuse directly. Its default install source
is the current checkout or installed package. Each trial still prepares its own
native configuration, model settings, and secret references; these are not cached.

To customize the URSA installation, pass `--agent-kwarg` to prebuild (with one
`--agent`). Supported options are `ursa_install_spec` (a PEP 508 requirement),
`ursa_extras`, and `extra_packages`. Match those options in both the runtime
agent kwargs and the environment's `singularity_agent_kwargs` JSON object:

```bash
uv run -m ursa.integrations.harbor prebuild benchmark/tasks --agent ursa \
  --agent-kwarg 'ursa_install_spec=ursa-ai==0.17.3'

harbor run --path benchmark/tasks/example \
  --agent ursa.integrations.harbor:UrsaHarborAgent \
  --model provider/model \
  --agent-kwarg 'ursa_install_spec=ursa-ai==0.17.3' \
  --env ursa.integrations.harbor.singularity:DockerfileSingularityEnvironment \
  --environment-kwarg singularity_agent=ursa \
  --environment-kwarg 'singularity_agent_kwargs={"ursa_install_spec":"ursa-ai==0.17.3"}'
```

URSA layers also track the package requirement, extras, additional packages,
Python/uv versions, and local source contents. Source changes require a new
prebuild. Use `--force` to refresh an unpinned remote requirement.

Use `--agent NAME@VERSION` during prebuild and
`--environment-kwarg singularity_agent=NAME@VERSION` with
`--agent-kwarg version=VERSION` during the run. Version strings are forwarded to
Harbor's installer unchanged. For URSA, select versions through
`ursa_install_spec` instead. `--agent-install-timeout-sec` adjusts the
1800-second limit per installer. Prebuild honors the task's setup network policy;
run it where installation is allowed, then reuse the layer for offline setup.
Match any runtime fakeroot override with prebuild's `--fakeroot` or
`--no-fakeroot`.

The default cache is `$XDG_CACHE_HOME/ursa/harbor/agents` or
`~/.cache/ursa/harbor/agents`. Override it with `URSA_HARBOR_AGENT_CACHE`,
prebuild's `--agent-cache-dir`, or the environment's
`singularity_agent_cache_dir`. `prebuild --force` rebuilds both images and the
selected install layers. Omit `--agent` to build only images. Cached layers
persist independently of artifact retention; clear them only when no trials or
prebuilds are running.

Dockerfile builds try available builders in order: Buildah, Podman, then Docker.
Set `URSA_HARBOR_BUILDER=buildah`, `podman`, or `docker` to use only that builder;
a path to an executable with one of those names is also accepted. An unavailable
or failing selected builder produces an error without falling back. Unset or
empty restores automatic selection. Valid cached images are reused regardless
of the builder setting.

### Compose and networking

`environment/docker-compose.yaml` starts sidecars through
[`singularity-compose`](https://singularityhub.github.io/singularity-compose/).
The `main` service may use an image or a Dockerfile build; verifier overlays
are resolved relative to their overlay file. The adapter supports images,
Dockerfile builds, list `depends_on`, commands, bind mounts, TCP ports,
replicas, environment, `env_file`, and per-service artifacts. Unsupported
Compose features fail before launch; consult Harbor's
[multi-container guide](https://docs.harborframework.com/core-concepts/tasks/multi-container)
and the [`singularity-compose` specification](https://github.com/singularityhub/singularity-compose/blob/master/docs/spec/spec-2.0.md).
Apptainer and SingularityCE work without a system-wide `singularity` alias;
the host runtime needs fakeroot CNI networking.

The adapter supports Harbor `public`, `no-network`, and HTTP/HTTPS `allowlist`
policies. The `[environment]` policy is the setup baseline; omitted agent and
verifier phase policies inherit it:

```toml
[environment]
network_mode = "public"

[agent]
network_mode = "allowlist"
allowed_hosts = ["api.openai.com", "*.python.org"]

[verifier]
network_mode = "no-network"
```

Before each phase it restarts the same SIF with the requested policy, preserving
its writable overlay and Harbor binds. Keep the overlay enabled:
`singularity_overlay=false` disables phase changes. Restricted policies are
unavailable for Compose projects with sidecars.

### Allowlisted networking and model access

An `allowlist` policy automatically starts a host-side proxy and a loopback
bridge inside the container. This also applies when Harbor adds a known LLM
endpoint to a restricted agent policy, including `no-network`. No separate proxy
flag or process is needed. Model credentials stay as configured.
When resolving URSA profiles with a configured embedding endpoint, `resolve_run`
allows both chat and embedding hosts, including endpoints inherited from named
inference providers. Its CLI arguments preserve these allowances.

```text
agent -> container loopback HTTP proxy -> bind-mounted Unix socket
      -> host-side allowlist -> upstream HTTP/HTTPS service
```

The container runs with `--net --network none`. The integration sets uppercase
and lowercase `HTTP_PROXY`, `HTTPS_PROXY`, and `ALL_PROXY`. `NO_PROXY` keeps
localhost requests inside the container, so agents can test local services.
Clients must honor these settings. Direct external network access remains
unavailable. Phase changes stop the bridge and
close existing proxy connections before applying the next policy; model access
added for the agent does not carry into an offline verifier phase.

For model APIs on the host's loopback interface, the URSA adapter and the Goose,
Claude Code, and Codex adapters listed above automatically create dedicated
forwards and substitute their ports in the runtime model URLs. Use those
adapters even without an install cache when connecting to host-local models.
These registered model forwards connect directly to the container host, even
when other traffic uses an upstream SOCKS proxy.
The forwards preserve API paths, TLS certificate verification, and streaming;
unrelated container-local services continue to work. Each phase gets fresh
forwards under its current allowlist.

Rules follow Harbor's host-based policy: exact DNS names, `*.example.com`
(subdomains, excluding the apex), and IPv4/IPv6 addresses are supported, on all
ports. CIDR ranges are rejected. Unlisted destinations receive HTTP 403 before
DNS lookup; redirected requests are checked separately. The proxy preserves
streaming responses and upstream errors. HTTPS uses CONNECT with client-side
certificate verification; rules control TCP destinations, not HTTP paths, TLS
SNI, or other services sharing an allowed destination.

For an unprivileged Apptainer runner, pass `--ek singularity_fakeroot=false`.
Restricted phases then use `--userns`, without sudo, setuid/setgid helpers,
subordinate UID/GID ranges, or CNI configuration. The host must permit
unprivileged user/network namespaces. The task image needs Python 3.8+ for the
stdlib bridge; a cached URSA installation's interpreter is also supported.
For images without Python, `URSA_HARBOR_PROXY_PYTHON_PREFIX` can name a
relocatable host Python installation containing `bin/python3`. Its prefix is
mounted read-only at `/run/ursa-proxy/python` as a bridge fallback. The runtime
must be compatible with the image's architecture and system libraries; a
uv-managed Python works with compatible glibc-based images.
The proxy socket lives in a private directory and is removed on cleanup.

To route the host-side proxy through SOCKS5, set this on the host:

```bash
export URSA_HARBOR_UPSTREAM_PROXY=socks5h://127.0.0.1:1080
```

Alternatively, pass `--ek singularity_upstream_proxy=socks5h://127.0.0.1:1080`.
The explicit setting overrides the environment variable; an empty value disables
it. Both `socks5://` and `socks5h://` resolve destination names at the SOCKS server.
An explicit port is required. Optional username/password authentication uses
`socks5h://user:password@host:1080`, with URL-encoded ASCII credentials
(1–255 bytes each).

With SOCKS configured, both `public` and `allowlist` phases use the socket proxy,
including agent installation. Public phases permit any destination; allowlist
phases check each destination before connecting. Both run in an isolated network
namespace, so clients must use the HTTP proxy or a dedicated model forward;
arbitrary direct TCP/UDP access is unavailable. A `no-network` phase stays offline
unless Harbor adds an LLM exception. Public phases without SOCKS retain direct
network access. Compose sidecars are not supported with SOCKS configured.

The same SOCKS setting covers all HTTP/HTTPS prebuild stages: task and verifier
image pulls, Dockerfile builds, agent installation, and URSA's host-side `uv`
download and wheel build. For example:

```bash
export URSA_HARBOR_BUILDER=buildah
export URSA_HARBOR_UPSTREAM_PROXY=socks5h://127.0.0.1:1080
uv run python -m ursa.integrations.harbor prebuild ./tasks --agent ursa
```

Builds use a temporary authenticated HTTP proxy bound to host loopback. Buildah
and Podman `RUN` steps use host networking to reach it; Podman is forced into
local mode. Proxy environment variables are passed only to build subprocesses,
with `NO_PROXY=localhost,127.0.0.1,::1` so local services stay local, and the
listener is removed on completion or failure. Before starting a build or runtime
proxy, URSA waits up to 120 seconds for the SOCKS listener to accept a
connection. Set `URSA_HARBOR_PROXY_WAIT_TIMEOUT` to change this deadline in
seconds; expiration fails startup before exposing an unusable proxy.
SOCKS authentication and destination connections retain their 10-second timeout.
These build settings route proxy-aware HTTP/HTTPS clients; they do not enforce
the runtime sandbox's network isolation or allowlist. Image preparation can
download dependencies even when the eventual verifier runs offline.

Proxied Dockerfile builds require Buildah or local Podman. Automatic selection
excludes Docker when SOCKS is configured, and explicitly selecting Docker fails:
its daemon performs image pulls and cannot inherit URSA's temporary proxy.

SOCKS configuration and credentials stay on the host. HTTP requests, HTTPS
tunnels, and dedicated model forwards all use SOCKS, with no direct fallback on
failure. Loopback destinations therefore refer to the SOCKS server's host.
The `harbor` extra supplies the host-side SOCKS dependencies. Connection setup,
including SOCKS negotiation, has a 10-second deadline; streaming responses can
continue beyond it.

Set `[environment].workdir` when a Dockerfile has a variable or inherited
non-root `WORKDIR`, or when Compose uses an image for its `main` service; the
adapter rejects unresolved workdirs before launch.

To verify the integrated lifecycle with an existing Python-enabled SIF, run:

```bash
setpriv --no-new-privs uv run python tests/integrations/harbor_socket_proxy_smoke.py \
  --image /path/to/agent.sif
```

The smoke test checks privilege isolation, JSON and streaming model responses,
HTTP and certificate-verified HTTPS, local services, denied hosts, phase changes,
and cleanup with stalled clients.
It uses local test servers and requires no model credentials.
With `URSA_HARBOR_UPSTREAM_PROXY` set to a local SOCKS5 server, it also checks
public-phase proxying before switching to restricted phases.

## Configure other agents

For other Harbor agents, `ursa.integrations.harbor.config` exports `AgentConfig`, `ModelConfig`,
`load_agent_config`, `load_provider_config`, and `resolve_run`. It resolves one invocation;
callers control scheduling and output locations.

```yaml
# agent.yaml
harbor_agent: codex
kwargs: {}
setup_timeout_multiplier: 1.2
```

```yaml
# provider.yaml
base_url: https://inference.example/v1
api_key: {env: LAB_API_KEY}
model_provider: openai
```

```python
import os
import subprocess
from pathlib import Path

from ursa.integrations.harbor.config import (
    ModelConfig, load_agent_config, load_provider_config, resolve_run,
)

resolved = resolve_run(
    Path("benchmark/tasks/install-pytorch"),
    load_agent_config(Path("agent.yaml")),
    ModelConfig(provider="lab", name="model-name"),
    load_provider_config(Path("provider.yaml"), "lab"),
    reasoning="high",
)
# These are inspectable without resolving the credential.
print(resolved.agent.model_dump())
subprocess.run(
    ["harbor", "run", *resolved.cli_args(), "--jobs-dir", "jobs"],
    env={**os.environ, **resolved.environment()},
    check=True,
)
```

Resolution does not launch a process or read the selected credential. The
environment is materialized separately at launch. The provider uses URSA's
existing `api_key` secret/reference schema, including keyring references.
`api_key_env` in the agent config chooses the host variable handed to Harbor's
`--api-key-name` (default `URSA_HARBOR_API_KEY`). Harbor owns projection to the
harness. Provider credential values do not enter CLI arguments or generated
native configuration. Use secret references for any additional native secrets
and avoid literal credentials in `env` or arbitrary agent kwargs.

Endpoints use `--base-url`; there is no `base_url_env` setting. A `base_url=`
argument to `resolve_run` overrides the provider URL, for example for a local
timing relay. `api_format` selects Harbor's `--api-format`. OpenCode can use
`openai_chat_completions` with a custom endpoint without an URL environment
variable or custom provider overlay.

Optional agent fields:

- `provider_kwargs` maps provider aliases to shallow overrides of `kwargs`.
- `native_config` accepts an inline mapping or a YAML/JSON/TOML file, relative
  to the agent file. Harbor receives a mapping and owns native serialization.
  A harness must declare native-config support.
- `reasoning_kwarg` selects a harness-specific option such as OpenCode's
  `variant`. Otherwise Harbor's `reasoning_effort` capability is required.
  URSA receives reasoning through `llm_model.reasoning_effort`.
- `model_template` supports `{provider}`, `{model_provider}`, and `{model}`.
  The default is `{model_provider}/{model}` for native harnesses and
  `{provider}/{model}` for URSA. Use `{model}` for a bare model selector.
- `env` contains Harbor environment settings/references.

The resolver checks Harbor options and capabilities, resolves only the selected
provider into URSA's native layer, and preserves caller inputs. Model names are
not restricted to filesystem slugs. Runtime availability and API connectivity
are still checked by Harbor at execution time.

## Artifact retention

```yaml
# retention.yaml
retention:
  version: 1
  collections: [trial]
  default_action: archive
  archive:
    format: tar.xz
    path: retained-artifacts.tar.xz
    remove_originals: true
    compression_level: 6
    threads: 2
    extreme: false
```

```bash
uv run harbor run --path benchmark/tasks/install-pytorch --agent oracle \
  --plugin ursa.integrations.harbor.retention:RetentionPlugin \
  --plugin-kwarg policy=retention.yaml
```

The plugin runs after job finalization and all trial/verifier consumers finish,
including failed trials. Cancelled, unfinalized jobs are untouched. It selects
all files in each trial directory (the parent of `artifacts`) when
`collections: [trial]` is selected. This includes agent logs and checkpoints,
configuration, lock files, results, artifact manifests, verifier logs and rewards,
and all multi-step outputs. Job-level files and retention metadata stay outside
the archive. Select `trial` on its own.

The default scope remains `collections: [artifacts]`; `[artifacts, verifier]`
also includes verifier payloads. These narrower scopes protect collection
manifests, rewards, and verifier test stdout/stderr, and leave other trial files
untouched.

Optional rules use gitignore-style globs relative to each selected root: the
trial directory for `[trial]`, or each payload directory for the narrower scopes.
For example, `agent/**` matches agent logs in trial scope. The first
match wins; unmatched files default to `keep`. `**/*.dat` includes root and nested
files; negative/comment patterns are rejected. Archives preserve full
job-relative trial/step paths to avoid collisions.

Archives are written temporarily, verified against the inventory and content
hashes, then published without overwriting existing files. Only then are selected
originals deleted. Cleanup prunes the directories emptied by those removals,
up to and including the collection root. Reapplying a policy also prunes
directories left by earlier versions. Allow space for both sources and the archive.

Retention uses system `tar -cJf` to create a PAX archive. Set `threads: 0` for
automatic thread selection or omit `threads` for the compressor's default.
`extreme: true` spends more compression time at the selected level (0–9).
If a supported tar is unavailable or selected files share an inode, Python's
`tarfile` writer uses one thread and honors the level and extreme preset.
BSD tar also uses this fallback for extreme mode.

Apply retention after payload writers have stopped. Only one apply per job can
run at a time. A second apply exits immediately. POSIX directory fsync protects
publication and journals.
With whole-trial retention and `remove_originals: true`, restore the trial before
using Harbor commands that need its result, configuration, or logs.

`retention.json` records the plan, file identities, sizes, hashes, deletions,
link warnings, duration, and status. Reapplying a completed policy verifies it;
interrupted compression restarts and interrupted cleanup resumes. Changed inputs,
including new trials, are rejected; whole-trial cleanup can resume even after
trial results have been removed. Different policies
and unrelated archives are rejected. Each job supports one policy/archive.
Harbor logs plugin errors without failing the job or changing
scores: require `status: complete` in `retention-status.json` to confirm retention.

### Preview, resume, and restore

```bash
uv run -m ursa.integrations.harbor artifacts plan \
  --run-dir jobs/example --policy retention.yaml
uv run -m ursa.integrations.harbor artifacts apply \
  --run-dir jobs/example --policy retention.yaml
uv run -m ursa.integrations.harbor artifacts restore \
  --manifest jobs/example/retention.json --destination restored-example
```

Preview inventories files and hashes archive-selected content without writing.
Apply requires finished job/trial results, resumes interrupted cleanup, and updates
`retention-status.json`. Historical jobs are only processed when explicitly selected.

Restore verifies the archive and extracts into a fresh directory, rejecting path
traversal and escaping symlinks. Links are archived without following targets;
warnings identify missing targets. Deleted files are unrecoverable, and kept
loose files must be retrieved from the original job.

For other adapters, `ursa.artifacts.retention` exposes
`plan_retention(root, policy, roots=..., protected=...)`, `apply_retention(plan)`,
`retain_artifacts(...)`, and `restore_artifacts(manifest, destination)`.

Remove `jobs/` when results are no longer needed. Remove SIF cache entries
only when no Harbor jobs use them.
