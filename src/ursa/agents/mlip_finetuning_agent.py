"""Autonomous foundation-MLIP fine-tuning agent.

This module implements a native URSA agent for generating DFT-labeled
structures, fine-tuning a foundation machine-learned interatomic potential, and
reporting validation/test quality.  The workflow follows the same graph-based
style as the execution and LAMMPS agents: each scientific stage is a small
checkpointable node, failures are routed through bounded repair nodes, and
progress is emitted through URSA events.

URSA compatibility
------------------
The agent uses the same integration contract as other native URSA agents:

* it subclasses ``ursa.agents.base.BaseAgent`` and declares its graph-state
  schema through ``state_type``;
* its node methods accept and return typed state mappings and receive
  LangChain's ``RunnableConfig``, so URSA can configure and invoke them in the
  same way as its other LangGraph-backed agents;
* it registers nodes and routes through the ``BaseAgent`` graph helpers, and
  reuses the checkpointer, storage, runtime context, and graph finalization
  supplied by that base class; and
* it accepts ``**kwargs`` and passes them to ``BaseAgent``, preserving URSA's
  standard constructor extension points.

The local JSON checkpoint adds domain-level restart support on top of URSA's
graph checkpointing.  Event-emitter calls are left commented below for URSA
versions that expose ``events(config)``; logging and ``workflow_log`` remain
portable across versions without requiring that optional API.
"""

from __future__ import annotations

import glob
import json
import logging
import math
import random
import re
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict

from langchain.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END

from ursa.agents.base import BaseAgent

LOGGER = logging.getLogger(__name__)
_SAFE_SLURM_VALUE = re.compile(r"^[A-Za-z0-9_.-]+$")
_SLURM_TIME = re.compile(r"^(?:\d+-)?\d{1,2}:\d{2}:\d{2}$")

DFTBackend = Literal["gpaw", "vasp", "qe", "orca"]
DFTExecutionMode = Literal["local", "allocated", "submit"]
MLIPBackend = Literal["mace"]
MDSamplingBackend = Literal["eam", "emt", "mace"]
SamplingMethod = Literal[
    "random_displacements",
    "elastic_strains",
    "npt_md",
    "nvt_md",
    "defects",
    "vacancies",
    "surfaces",
    "high_temperature_md",
    "normal_modes",
    "molecular_conformers",
]

PERIODIC_DFT_BACKENDS: frozenset[DFTBackend] = frozenset(
    {
        "gpaw",
        "vasp",
        "qe",
    }
)
MOLECULAR_DFT_BACKENDS: frozenset[DFTBackend] = frozenset({"orca"})

MACE_FOUNDATION_MODELS: frozenset[str] = frozenset(
    {
        "small",
        "medium",
        "large",
        "small-0b",
        "medium-0b",
        "small-0b2",
        "medium-0b2",
        "large-0b2",
        "medium-0b3",
        "medium-mpa-0",
        "small-omat-0",
        "medium-omat-0",
        "mace-matpes-pbe-0",
        "mace-matpes-r2scan-0",
        "mh-0",
        "mh-1",
        "mace-mp-0-small",
        "mace-mp-0-medium",
        "mace-mp-0-large",
        "mace-mp-0b-small",
        "mace-mp-0b-medium",
        "mace-mpa-0-medium",
        "mace-omat-0-small",
        "mace-omat-0-medium",
        "small_off",
        "medium_off",
        "large_off",
        "mace-off-small",
        "mace-off-medium",
        "mace-off-large",
        "mace_omol",
    }
)

MACE_FOUNDATION_MODEL_ALIASES: dict[str, str] = {
    "mace-mp-0-small": "small",
    "mace-mp-0-medium": "medium",
    "mace-mp-0-large": "large",
    "mace-mp-0b-small": "small-0b",
    "mace-mp-0b-medium": "medium-0b",
    "mace-mpa-0-medium": "medium-mpa-0",
    "mace-omat-0-small": "small-omat-0",
    "mace-omat-0-medium": "medium-omat-0",
    "mace-off-small": "small_off",
    "mace-off-medium": "medium_off",
    "mace-off-large": "large_off",
}

MAGNETIC_ELEMENTS: frozenset[str] = frozenset(
    {
        "Cr",
        "Mn",
        "Fe",
        "Co",
        "Ni",
    }
)

_VALENCE_ELECTRONS: dict[str, int] = {
    "H": 1,
    "He": 2,
    "Li": 1,
    "Be": 2,
    "B": 3,
    "C": 4,
    "N": 5,
    "O": 6,
    "F": 7,
    "Ne": 8,
    "Na": 1,
    "Mg": 2,
    "Al": 3,
    "Si": 4,
    "P": 5,
    "S": 6,
    "Cl": 7,
    "Ar": 8,
    "K": 1,
    "Ca": 2,
    "Sc": 3,
    "Ti": 4,
    "V": 5,
    "Cr": 6,
    "Mn": 7,
    "Fe": 8,
    "Co": 9,
    "Ni": 10,
    "Cu": 11,
    "Zn": 12,
    "Ga": 3,
    "Ge": 4,
    "As": 5,
    "Se": 6,
    "Br": 7,
    "Kr": 8,
    "Rb": 1,
    "Sr": 2,
    "Y": 3,
    "Zr": 4,
    "Nb": 5,
    "Mo": 6,
    "Tc": 7,
    "Ru": 8,
    "Rh": 9,
    "Pd": 10,
    "Ag": 11,
    "Cd": 12,
    "In": 3,
    "Sn": 4,
    "Sb": 5,
    "Te": 6,
    "I": 7,
    "Xe": 8,
    "Cs": 1,
    "Ba": 2,
    "La": 3,
    "Hf": 4,
    "Ta": 5,
    "W": 6,
    "Re": 7,
    "Os": 8,
    "Ir": 9,
    "Pt": 10,
    "Au": 11,
    "Hg": 12,
    "Tl": 3,
    "Pb": 4,
    "Bi": 5,
}


class MLIPFineTuningState(TypedDict, total=False):
    """Mutable graph state for :class:`MLIPFineTuningAgent`."""

    material_description: str
    elements: list[str]
    dft_engine: DFTBackend
    dft_executable: NotRequired[str]
    dft_execution_mode: DFTExecutionMode
    env_source_file: NotRequired[str]
    slurm_allocation_id: NotRequired[int]
    slurm_node_ids: NotRequired[list[str]]
    slurm_partition: NotRequired[str]
    slurm_account: NotRequired[str]
    slurm_time: NotRequired[str]
    slurm_nodes: int
    dft_processes_per_job: int
    slurm_placement: Literal["auto", "exclusive", "shared"]
    foundation_mlip: str
    mlip_backend: MLIPBackend
    n_target_structures: int
    target_energy_rmse_ev_per_atom: float
    target_force_rmse_ev_per_a: float
    max_active_learning_iterations: int

    is_periodic: bool
    workspace: str
    error: str
    warnings: list[str]
    workflow_log: list[dict[str, Any]]

    active_learning_iteration: int
    sampling_plan: dict[str, Any]
    candidate_structures: list[str]
    selected_structures: list[str]
    structure_metadata: list[dict[str, Any]]
    sampling_coverage: dict[str, Any]

    dft_input_dir: str
    dft_jobs: list[dict[str, Any]]
    dft_fix_attempts: int
    dft_failure_log: list[dict[str, Any]]
    slurm_poll_interval_seconds: int
    slurm_repair_guidance: str

    dataset_path: str
    dataset_summary: dict[str, Any]
    n_labeled: int
    train_path: str
    val_path: str
    test_path: str
    split_summary: dict[str, int]

    training_config_path: str
    training_run_dir: str
    training_returncode: int | None
    training_log_tail: str
    training_fix_attempts: int
    finetuned_model_path: str
    lammps_model_path: str

    evaluation_metrics: dict[str, Any]
    active_learning_decision: dict[str, Any]
    artifacts: dict[str, str]
    report_path: str


class MLIPFineTuningAgent(BaseAgent[MLIPFineTuningState]):
    """Autonomously fine-tune a foundation MLIP for a material.

    Parameters
    ----------
    llm
        Chat model used for scientific planning, backend input authoring, and
        failure repair.
    workspace
        Directory where structures, DFT jobs, datasets, model checkpoints, plots,
        and reports are written.
    dft_cmd_map
        Optional command overrides for DFT engines. GPAW defaults to
        ``gpaw -P <mpi_procs> python run_gpaw.py`` per job.
    mlip_backend
        Initial implementation supports MACE. The state and dispatch points are
        intentionally backend-based so future MLIPs can be added without changing
        the graph.
    """

    # BaseAgent reads this schema when constructing the same typed LangGraph
    # runtime used by the other URSA agents.
    state_type = MLIPFineTuningState

    def __init__(
        self,
        llm: BaseChatModel,
        workspace: str | Path = "./mlip_finetune_workspace",
        dft_cmd_map: Mapping[str, str] | None = None,
        mlip_backend: MLIPBackend = "mace",
        mpi_procs: int = 8,
        max_dft_fix_attempts: int = 3,
        max_training_fix_attempts: int = 3,
        max_active_learning_iterations: int = 1,
        max_structures_for_evaluation: int = 100,
        device: str = "cuda",
        md_sampling_backend: MDSamplingBackend = "mace",
        eam_potential_path: str | Path | None = None,
        random_seed: int = 0,
        dft_timeout_seconds: int = 6 * 60 * 60,
        slurm_poll_interval_seconds: int = 30,
        training_timeout_seconds: int = 24 * 60 * 60,
        **kwargs: Any,
    ) -> None:
        # Forward URSA-wide facilities (checkpointer, storage, callbacks, etc.)
        # instead of owning a separate agent runtime.
        super().__init__(llm, workspace=Path(workspace), **kwargs)
        self.workspace_path = Path(workspace)
        self.workspace_path.mkdir(parents=True, exist_ok=True)
        self.mlip_backend = mlip_backend
        self.mpi_procs = mpi_procs
        self.max_dft_fix_attempts = max_dft_fix_attempts
        self.max_training_fix_attempts = max_training_fix_attempts
        self.max_active_learning_iterations = max_active_learning_iterations
        self.max_structures_for_evaluation = max_structures_for_evaluation
        self.device = device
        if md_sampling_backend not in {"eam", "emt", "mace"}:
            raise ValueError(
                "md_sampling_backend must be 'eam', 'emt', or 'mace', got "
                f"{md_sampling_backend!r}"
            )
        self.md_sampling_backend = md_sampling_backend
        self.eam_potential_path = (
            Path(eam_potential_path).expanduser().resolve()
            if eam_potential_path is not None
            else None
        )
        if self.md_sampling_backend == "eam":
            if self.eam_potential_path is None:
                raise ValueError(
                    "EAM MD sampling requires an EAM potential file path; provide "
                    "eam_potential_path"
                )
            if not self.eam_potential_path.is_file():
                raise FileNotFoundError(
                    f"EAM potential file does not exist: {self.eam_potential_path}"
                )
        self.random = random.Random(random_seed)
        self.dft_timeout_seconds = dft_timeout_seconds
        self.slurm_poll_interval_seconds = max(1, slurm_poll_interval_seconds)
        self.training_timeout_seconds = training_timeout_seconds
        self.dft_cmd_map = dict(
            dft_cmd_map
            or {
                "gpaw": "gpaw",
                "vasp": "vasp_std",
                "qe": "pw.x",
                "orca": "orca",
            }
        )
        self.str_parser = StrOutputParser()
        self._build_chains()

    def _build_chains(self) -> None:
        self.request_chain = (
            ChatPromptTemplate.from_template(
                "Extract a computational materials request as strict JSON.\n"
                "User request or material description: {request}\n\n"
                "Return only JSON with this schema:\n"
                "{{\n"
                '  "material_description": "<string>",\n'
                '  "elements": ["<element symbols>"],\n'
                '  "is_periodic": <bool>,\n'
                '  "notes": "<brief inference rationale>"\n'
                "}}\n"
            )
            | self.llm
            | self.str_parser
        )

        self.plan_chain = (
            ChatPromptTemplate.from_template(
                "You are planning an autonomous DFT-labeled dataset for "
                "fine-tuning a foundation machine-learned interatomic "
                "potential.\n\n"
                "Material: {material_description}\n"
                "Elements: {elements}\n"
                "Periodic material: {is_periodic}\n"
                "DFT engine: {dft_engine}\n"
                "Foundation MLIP: {foundation_mlip}\n"
                "Target labeled structures: {n_target_structures}\n"
                "Active-learning iteration: {iteration}\n\n"
                "Choose a scientifically justified sampling strategy from "
                "random displacements, phonon/normal-mode sampling, MD, high-T "
                "MD, NPT/NVT, elastic strain sampling, defects (including "
                "vacancies), substitutions, "
                "surfaces, slabs, grain boundaries, liquid/amorphous snapshots, "
                "and active learning. Balance quality with DFT budget.\n\n"
                "Return only valid JSON:\n"
                "{{\n"
                '  "rationale": "<why these structures are needed>",\n'
                '  "material_class": "bulk|surface|molecule|cluster|alloy|other",\n'
                '  "methods": ["random_displacements", "elastic_strains", ...],\n'
                '  "bulk_phases": [{{"crystal": "fcc|bcc|hcp|rocksalt|...", '
                '"element": "<symbol>", "a0": <float>}}],\n'
                '  "composition_grid": [{{"<element>": <fraction>}}],\n'
                '  "supercell_size": [<int>, <int>, <int>],\n'
                '  "rattle_stdevs": [<float Angstrom>],\n'
                '  "n_rattles_per_seed": <int>,\n'
                '  "strain_magnitudes": [<float fractional>],\n'
                '  "strain_modes": ["hydrostatic", "uniaxial_x", '
                '"uniaxial_y", "uniaxial_z", "shear_xy", "shear_xz", '
                '"shear_yz"],\n'
                '  "surface_miller_indices": [[h,k,l]],\n'
                '  "include_vacancies": <bool>,\n'
                '  "include_interstitials": <bool>,\n'
                '  "reference_molecule": "<ASE molecule name or null>",\n'
                '  "n_molecules": <int, for nonperiodic molecular packs>,\n'
                '  "box_size_angstrom": <float or [x,y,z], for nonperiodic packs>,\n'
                '  "min_interatomic_distance_angstrom": <float, for packs>,\n'
                '  "md_temperatures_k": [<float>],\n'
                '  "md_snapshots_per_temperature": <int>,\n'
                '  "md_equilibration_steps": <int>,\n'
                '  "md_interval_steps": <int>,\n'
                '  "sampling_allocations": {{"reference": <int>, '
                '"random_displacements": <int>, "elastic_strains": <int>, '
                '"npt_md": <int>, "nvt_md": <int>}},\n'
                '  "relax_reference": <bool>,\n'
                '  "relax_fmax_ev_per_a": <float>,\n'
                '  "relax_max_steps": <int>,\n'
                '  "stopping_criteria": {{"energy_rmse": <float>, '
                '"force_rmse": <float>}}\n'
                "}}\n"
            )
            | self.llm
            | self.str_parser
        )

        self.sampling_plan_correction_chain = (
            ChatPromptTemplate.from_template(
                "Correct an invalid sampling plan for an autonomous DFT dataset.\n"
                "Validation error: {validation_error}\n"
                "Supported methods: {supported_methods}\n"
                "Remaining DFT budget: {remaining_budget}\n\n"
                "Invalid plan:\n{invalid_plan}\n\n"
                "Return only a corrected JSON object. Use only supported method "
                "names and only these sampling allocation keys: reference, "
                "random_displacements, elastic_strains, npt_md, nvt_md. The "
                "allocations must sum exactly to the remaining DFT budget, and "
                "must not allocate both npt_md and nvt_md. Preserve the scientific "
                "intent where possible."
            )
            | self.llm
            | self.str_parser
        )

        self.dft_input_chain = (
            ChatPromptTemplate.from_template(
                "Write robust single-point DFT input settings for MLIP labels.\n"
                "Engine: {dft_engine}\n"
                "Material: {material_description}\n"
                "Elements: {elements}\n"
                "Periodic: {is_periodic}\n"
                "Representative atom count: {natoms}\n\n"
                "Requirements: compute total energy, forces, and stress when "
                "available; use conservative SCF convergence; avoid geometry "
                "relaxation; include magnetic settings if needed.\n\n"
                "For GPAW return JSON with a Python settings dictionary under "
                "`settings` and keep it serializable. For VASP return INCAR and "
                "KPOINTS strings. For QE return pw.x input_data, "
                "pseudopotentials, pseudo_dir, and kpts. For ORCA return a "
                "template containing __COORDS__ inside the xyz block.\n\n"
                "Return only JSON:\n"
                "{{\n"
                '  "settings": {{}},\n'
                '  "incar": "<optional>",\n'
                '  "kpoints": "<optional>",\n'
                '  "input_template": "<optional>",\n'
                '  "pseudopotentials": {{}},\n'
                '  "pseudo_dir": "<optional>",\n'
                '  "kpts": [<int>, <int>, <int>],\n'
                '  "rationale": "<one sentence>"\n'
                "}}\n"
            )
            | self.llm
            | self.str_parser
        )

        self.dft_repair_chain = (
            ChatPromptTemplate.from_template(
                "A DFT label job failed during autonomous MLIP fine-tuning.\n"
                "Engine: {dft_engine}\n"
                "Material: {material_description}\n"
                "Attempt history:\n{history}\n\n"
                "Diagnose the likely failure, avoid repeating previous failed "
                "settings, and return corrected settings in the same schema as "
                "the original input authoring step. Common fixes include looser "
                "mixing, more SCF steps, smaller smearing, safer eigensolver, "
                "reduced k-points, larger electronic temperature, or rejecting "
                "bad geometry.\n\n"
                "Return only JSON:\n"
                "{{\n"
                '  "diagnosis": "<one sentence>",\n'
                '  "settings": {{}},\n'
                '  "incar": "<optional>",\n'
                '  "kpoints": "<optional>",\n'
                '  "input_template": "<optional>",\n'
                '  "pseudopotentials": {{}},\n'
                '  "pseudo_dir": "<optional>",\n'
                '  "kpts": [<int>, <int>, <int>],\n'
                '  "discard_failed_geometry": <bool>\n'
                "}}\n"
            )
            | self.llm
            | self.str_parser
        )

        self.slurm_script_chain = (
            ChatPromptTemplate.from_template(
                "Author a robust Slurm launcher for one autonomous DFT label job.\n"
                "Execution mode: {execution_mode}\n"
                "DFT engine: {dft_engine}\n"
                "Partition: {partition}\n"
                "Account: {account}\n"
                "Allocation ID: {allocation_id}\n"
                "Allocated node: {node_id}\n"
                "Nodes per job: {nodes}\n"
                "Processes per job: {processes}\n"
                "Wall time: {wall_time}\n"
                "Exclusive placement: {exclusive}\n"
                "Environment source file: {env_source_file}\n"
                "Previous scheduler repair guidance: {repair_guidance}\n\n"
                "Return a complete executable script. Preserve the literal token "
                "__DFT_COMMAND__ exactly once; the agent replaces it with the quoted "
                "DFT command. The script may use bash, srun, and Python wrappers. "
                "In submit mode include the supplied #SBATCH resources and write "
                "scheduler logs to slurm-%j.stdout.log and slurm-%j.stderr.log. In "
                "allocated mode launch against the supplied allocation and node. Do "
                "not change user-supplied partition, account, allocation, node, time, "
                "or resource counts. If an environment source file is supplied, "
                "source it before launching DFT. Do not invent cluster-specific "
                "paths.\n\n"
                "Return only JSON:\n"
                "{{\n"
                '  "script": "<complete launcher containing __DFT_COMMAND__>",\n'
                '  "rationale": "<brief placement and resource rationale>"\n'
                "}}\n"
            )
            | self.llm
            | self.str_parser
        )

        self.slurm_repair_chain = (
            ChatPromptTemplate.from_template(
                "A Slurm-managed DFT calculation failed. Diagnose the scheduler "
                "failure separately from electronic-structure failures.\n\n"
                "Current resources:\n{resources}\n\n"
                "Failed scripts and scheduler history:\n{history}\n\n"
                "For TIMEOUT, consider wall time; for OUT_OF_MEMORY, consider "
                "process placement or nodes; for NODE_FAIL/PREEMPTED, normally "
                "resubmit without changing DFT settings; for submission errors, "
                "correct invalid scheduler choices. Do not change partition or "
                "account because those are user-authorized cluster choices.\n\n"
                "Return only JSON:\n"
                "{{\n"
                '  "diagnosis": "<scheduler diagnosis>",\n'
                '  "guidance": "<instructions for the next script-authoring pass>",\n'
                '  "slurm_updates": {{"time": "<optional [days-]HH:MM:SS>", '
                '"nodes": <optional positive int>, "processes_per_job": '
                "<optional positive int>}},\n"
                '  "resubmit": <bool>\n'
                "}}\n"
            )
            | self.llm
            | self.str_parser
        )

        self.slurm_script_correction_chain = (
            ChatPromptTemplate.from_template(
                "Correct the malformed Slurm-script JSON below.\n"
                "Execution mode: {execution_mode}\n"
                "Required allocation ID: {allocation_id}\n"
                "Required node: {node_id}\n"
                "Required partition: {partition}\n"
                "Required account: {account}\n"
                "Required nodes: {nodes}\n"
                "Required processes: {processes}\n"
                "Required wall time: {wall_time}\n\n"
                "Malformed response:\n{malformed_response}\n\n"
                "Return only a JSON object with `script` and `rationale`. The complete "
                "script must contain the literal text __DFT_COMMAND__ exactly once. "
                "Do not replace, quote, split, escape, or repeat that token. Python "
                "wrappers are allowed. Preserve all supplied Slurm resources.\n"
            )
            | self.llm
            | self.str_parser
        )

        self.training_config_chain = (
            ChatPromptTemplate.from_template(
                "Write a MACE fine-tuning YAML config for an autonomous MLIP "
                "workflow.\n\n"
                "Foundation model: {foundation_mlip}\n"
                "Material: {material_description}\n"
                "Periodic: {is_periodic}\n"
                "Elements: {elements}\n"
                "Train extxyz: {train_path}\n"
                "Validation extxyz: {val_path}\n"
                "Train structures: {n_train}\n"
                "Device: {device}\n\n"
                "Use fine-tuning, early stopping, checkpointing, validation, "
                "energy_key=energy, forces_key=forces, stress_key=stress when "
                "present, and conservative learning rates. Use the foundation "
                "model value exactly as provided above; do not expand shorthand "
                "names into mace-mp-0-* aliases. Return only JSON:\n"
                "{{\n"
                '  "config_yaml": "<complete YAML for mace_run_train>",\n'
                '  "rationale": "<brief hyperparameter rationale>"\n'
                "}}\n"
            )
            | self.llm
            | self.str_parser
        )

        self.training_repair_chain = (
            ChatPromptTemplate.from_template(
                "A MACE fine-tuning job failed.\n"
                "Current config:\n{config_yaml}\n\n"
                "Log tail:\n{log_tail}\n\n"
                "Repair the config. Common fixes: lower batch_size, switch "
                "default_dtype to float32, fix dataset keys, lower lr, reduce "
                "max_num_neighbors, continue from checkpoint, or increase "
                "patience. Return only JSON:\n"
                "{{\n"
                '  "diagnosis": "<one sentence>",\n'
                '  "config_yaml": "<corrected YAML>"\n'
                "}}\n"
            )
            | self.llm
            | self.str_parser
        )

        self.active_learning_chain = (
            ChatPromptTemplate.from_template(
                "Decide whether a foundation-MLIP fine-tuning workflow should "
                "run another active-learning iteration.\n\n"
                "Material: {material_description}\n"
                "Target structures: {n_target_structures}\n"
                "Labeled structures: {n_labeled}\n"
                "Iteration: {iteration}\n"
                "Max iterations: {max_iterations}\n"
                "Metrics: {metrics}\n\n"
                "Stop if target RMSE is reached, validation/test loss has "
                "plateaued, or the sampling budget is exhausted. Otherwise "
                "request more structures and specify what is missing.\n\n"
                "Return only JSON:\n"
                "{{\n"
                '  "continue": <bool>,\n'
                '  "reason": "<brief reason>",\n'
                '  "additional_structures": <int>,\n'
                '  "sampling_adjustment": "<what to sample next>"\n'
                "}}\n"
            )
            | self.llm
            | self.str_parser
        )

        self.report_chain = (
            ChatPromptTemplate.from_template(
                "Write a publication-quality LaTeX report for an autonomous "
                "foundation-MLIP fine-tuning workflow. Include sections: "
                "Introduction, Workflow, Dataset Statistics, Results, "
                "Discussion, and Appendix. Keep it compilable and concise.\n\n"
                "Run summary JSON:\n{summary_json}\n\n"
                "Return only LaTeX source, starting with \\documentclass."
            )
            | self.llm
            | self.str_parser
        )

    @staticmethod
    def _safe_json_loads(text: str) -> dict[str, Any]:
        """Parse a JSON object from an LLM response."""
        text = text.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
        return json.loads(text.strip())

    @staticmethod
    def _optional_imports() -> tuple[Any, Any, Any, Any, Any, Any, Any]:
        try:
            import numpy as np
            from ase import Atoms
            from ase.build import bulk, molecule, surface
            from ase.io import read as ase_read
            from ase.io import write as ase_write
        except ImportError as exc:  # pragma: no cover - depends on optional deps
            raise ImportError(
                "MLIPFineTuningAgent requires ASE and NumPy for structure "
                "generation and dataset handling. Install URSA with the "
                "scientific stack used by your workflow."
            ) from exc
        return np, Atoms, bulk, molecule, surface, ase_read, ase_write

    def _stage_dir(self, name: str) -> Path:
        path = self.workspace_path / name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _record(
        self,
        state: MLIPFineTuningState,
        message: str,
        *,
        stage: str,
        config: RunnableConfig,
        **metadata: Any,
    ) -> list[dict[str, Any]]:
        LOGGER.info("%s", message)
        # Enable this on URSA releases that provide the optional event adapter.
        # RunnableConfig is already threaded through every node for this API.
        # self.events(config).emit(message, stage=stage, **metadata)
        entry = {"stage": stage, "message": message, **metadata}
        return [*state.get("workflow_log", []), entry]

    def _checkpoint_state(
        self,
        state: MLIPFineTuningState,
        stage: str,
        config: RunnableConfig,
    ) -> None:
        checkpoint_path = self.workspace_path / "workflow_state.json"
        payload = {
            "stage": stage,
            "state": self._jsonable_state(state),
        }
        checkpoint_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        # self.events(config).emit(
        #    "Workflow checkpoint written",
        #    stage="checkpoint",
        #    path=str(checkpoint_path),
        #    checkpoint_stage=stage,
        #    checkpoint_state=self._jsonable_state(state),

    def _invoke(self, input: Mapping[str, Any], **config: Any) -> MLIPFineTuningState:
        # A fresh run stays on BaseAgent's standard invocation path.  Only a
        # validated domain checkpoint needs the custom resume entry point.
        resume = self._load_resume_state(input)
        if resume is None:
            return super()._invoke(input, **config)

        checkpoint_stage, resumed_state, next_node = resume
        if next_node is None:
            return resumed_state

        run_config = self.build_config(**config)
        workflow_log = [
            *resumed_state.get("workflow_log", []),
            {
                "stage": "resume",
                "message": "Resuming from workflow checkpoint",
                "checkpoint_stage": checkpoint_stage,
                "next_node": next_node,
            },
        ]
        graph = self._compiled_graph_from_entry(next_node)
        return graph.invoke(
            {**resumed_state, "workflow_log": workflow_log},
            config=run_config,
            context=self.context,
        )

    def _load_resume_state(
        self,
        inputs: Mapping[str, Any],
    ) -> tuple[str, MLIPFineTuningState, str | None] | None:
        if not self._config_bool(inputs.get("resume_from_checkpoint"), True):
            return None
        if self._config_bool(inputs.get("force_restart"), False):
            return None

        checkpoint_path = self.workspace_path / "workflow_state.json"
        if not checkpoint_path.exists():
            return None

        try:
            payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

        checkpoint_stage = str(payload.get("stage") or "")
        state = payload.get("state")
        if not checkpoint_stage or not isinstance(state, dict):
            return None
        if not self._checkpoint_matches_inputs(state, inputs):
            return None

        next_node = self._next_node_after_checkpoint(checkpoint_stage, state)
        if next_node == "restart":
            return None
        return checkpoint_stage, state, next_node

    def _checkpoint_matches_inputs(
        self,
        state: Mapping[str, Any],
        inputs: Mapping[str, Any],
    ) -> bool:
        comparable_keys = (
            "material_description",
            "dft_engine",
            "dft_executable",
            "is_periodic",
            "dft_execution_mode",
            "env_source_file",
            "slurm_allocation_id",
            "slurm_node_ids",
            "slurm_partition",
            "slurm_account",
            "slurm_time",
            "slurm_nodes",
            "dft_processes_per_job",
            "slurm_placement",
            "slurm_poll_interval_seconds",
        )
        for key in comparable_keys:
            if key not in inputs or inputs.get(key) is None:
                continue
            if state.get(key) != inputs.get(key):
                return False

        if inputs.get("elements") is not None:
            try:
                state_elements = sorted(str(el) for el in state.get("elements", []))
                input_elements = sorted(str(el) for el in inputs.get("elements", []))
            except TypeError:
                return False
            if state_elements != input_elements:
                return False

        if inputs.get("foundation_mlip") is not None:
            input_foundation, _ = self._normalize_mace_foundation_model(
                inputs["foundation_mlip"]
            )
            if state.get("foundation_mlip") != input_foundation:
                return False

        return True

    def _next_node_after_checkpoint(
        self,
        stage: str,
        state: Mapping[str, Any],
    ) -> str | None:
        static_next = {
            "validate": "_plan_sampling",
            "plan_sampling": "_generate_structures",
            "generate_structures": "_select_structures",
            "write_dft_inputs": "_configure_dft_execution",
            "repair_dft": "_configure_dft_execution",
            "repair_slurm": "_configure_dft_execution",
            "split_dataset": "_prepare_and_run_training",
            "export_model": "_evaluate_model",
            "evaluate": "_decide_active_learning",
            "advance_active_learning": "_plan_sampling",
        }
        if stage in static_next:
            return static_next[stage]
        if stage in {"report", "fatal_report"}:
            return None
        if stage == "select_structures":
            route = self._route_after_selection(state)
            return "_write_dft_inputs" if route == "continue" else "_write_report"
        if stage == "configure_dft_execution":
            return (
                "_submit_dft_jobs"
                if state.get("dft_execution_mode") == "submit"
                else "_run_dft"
            )
        if stage == "submit_dft":
            return "_monitor_dft_jobs"
        if stage in {"run_dft", "monitor_dft"}:
            route = self._route_dft(state)
            return {
                "success": "_build_dataset",
                "repair": "_repair_dft",
                "repair_slurm": "_repair_slurm",
                "continue_with_successes": "_build_dataset",
            }.get(route, "restart")
        if stage == "build_dataset":
            route = self._route_dataset(state)
            return "_split_dataset" if route == "enough" else "_write_report"
        if stage in {"train_mlip", "repair_training"}:
            route = self._route_training(state)
            return {
                "success": "_export_model",
                "repair": "_repair_training",
                "failed": "_write_report",
            }.get(route, "restart")
        if stage == "active_learning":
            route = self._route_active_learning(state)
            return (
                "_advance_active_learning" if route == "continue" else "_write_report"
            )
        return "restart"

    def _compiled_graph_from_entry(self, entry_node: str) -> Any:
        previous_entry = getattr(self, "_graph_entry_point", None)
        self._graph_entry_point = entry_node
        try:
            graph = self.build_graph()
        finally:
            if previous_entry is None:
                delattr(self, "_graph_entry_point")
            else:
                self._graph_entry_point = previous_entry
        # Reuse URSA-owned persistence and finalization so resumed graphs have
        # the same runtime behavior as graphs compiled by BaseAgent.
        compiled = graph.compile(
            checkpointer=self.checkpointer,
            store=self.storage,
        ).with_config({"recursion_limit": 50000})
        return self._finalize_graph(compiled)

    def _jsonable_state(self, state: Mapping[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in state.items():
            try:
                json.dumps(value)
                out[key] = value
            except TypeError:
                out[key] = str(value)
        return out

    @staticmethod
    def _normalize_mace_foundation_model(
        foundation_mlip: str | Path,
    ) -> tuple[str, bool]:
        value = str(foundation_mlip).strip()
        normalized = MACE_FOUNDATION_MODEL_ALIASES.get(value, value)
        path = Path(normalized).expanduser()
        if path.exists():
            normalized = str(path.resolve())
        return normalized, normalized != value

    @staticmethod
    def _is_supported_mace_foundation_model(foundation_mlip: str) -> bool:
        if foundation_mlip in MACE_FOUNDATION_MODELS:
            return True
        return Path(foundation_mlip).expanduser().exists()

    def _sanitize_mace_training_config(
        self,
        config_yaml: str,
        foundation_mlip: str,
        state: Mapping[str, Any] | None = None,
    ) -> str:
        normalized_default, _ = self._normalize_mace_foundation_model(foundation_mlip)
        state = state or {}

        try:
            import yaml
        except ImportError:
            return self._sanitize_mace_training_config_text(
                config_yaml,
                normalized_default,
                state,
            )

        try:
            payload = yaml.safe_load(config_yaml) or {}
        except yaml.YAMLError:
            return self._sanitize_mace_training_config_text(
                config_yaml,
                normalized_default,
                state,
            )

        if not isinstance(payload, dict):
            return self._sanitize_mace_training_config_text(
                config_yaml,
                normalized_default,
                state,
            )

        config_foundation = payload.get("foundation_model")
        normalized_config, _ = self._normalize_mace_foundation_model(
            str(config_foundation or normalized_default)
        )
        foundation_model = (
            normalized_config
            if self._is_supported_mace_foundation_model(normalized_config)
            else normalized_default
        )

        train_file = self._absolute_config_path(
            state.get("train_path") or payload.get("train_file")
        )
        valid_file = self._absolute_config_path(
            state.get("val_path")
            or payload.get("valid_file")
            or payload.get("val_file")
        )

        sanitized: dict[str, Any] = {
            "name": self._mace_run_name(payload, state),
            "seed": self._config_int(payload.get("seed"), 123),
            "work_dir": ".",
            "log_dir": "logs",
            "model_dir": "models",
            "checkpoints_dir": "checkpoints",
            "results_dir": "results",
            "downloads_dir": "downloads",
            "model": "MACE",
            "foundation_model": foundation_model,
            "foundation_model_kwargs": "{}",
            "multiheads_finetuning": False,
            "device": self._config_choice(
                payload.get("device") or self.device,
                {"cpu", "cuda", "mps", "xpu"},
                "cpu",
            ),
            "default_dtype": self._config_choice(
                payload.get("default_dtype"),
                {"float32", "float64"},
                "float32",
            ),
            "train_file": train_file,
            "valid_file": valid_file,
            "energy_key": str(payload.get("energy_key") or "energy"),
            "forces_key": str(payload.get("forces_key") or "forces"),
            "compute_forces": self._config_bool(payload.get("compute_forces"), True),
            "compute_stress": self._config_bool(
                payload.get("compute_stress"),
                bool(state.get("is_periodic", True)),
            )
            and bool(state.get("is_periodic", True)),
            "loss": self._config_choice(
                payload.get("loss"),
                {
                    "ef",
                    "weighted",
                    "forces_only",
                    "virials",
                    "stress",
                    "dipole",
                    "dipole_polar",
                    "huber",
                    "universal",
                    "energy_forces_dipole",
                    "l1l2energyforces",
                },
                "weighted",
            ),
            "energy_weight": self._config_float(payload.get("energy_weight"), 1.0),
            "forces_weight": self._config_float(payload.get("forces_weight"), 100.0),
            "optimizer": self._config_choice(
                payload.get("optimizer"),
                {"adam", "adamw", "schedulefree"},
                "adam",
            ),
            "scheduler": self._config_choice(
                payload.get("scheduler"),
                {"ReduceLROnPlateau", "ExponentialLR"},
                "ReduceLROnPlateau",
            ),
            "batch_size": self._config_int(payload.get("batch_size"), 1),
            "valid_batch_size": self._config_int(payload.get("valid_batch_size"), 1),
            "lr": self._config_float(payload.get("lr"), 1.0e-4),
            "max_num_epochs": self._config_int(payload.get("max_num_epochs"), 100),
            "patience": self._config_int(payload.get("patience"), 20),
            "E0s": str(payload.get("E0s") or "average"),
        }

        if not sanitized["valid_file"]:
            sanitized.pop("valid_file")
            sanitized["valid_fraction"] = self._config_float(
                payload.get("valid_fraction"), 0.1
            )

        return self._strip_mace_atomic_numbers(
            yaml.safe_dump(sanitized, sort_keys=False)
        )

    @staticmethod
    def _absolute_config_path(value: Any) -> str:
        if not value:
            return ""
        return str(Path(str(value)).expanduser().resolve())

    @staticmethod
    def _config_scalar(value: Any, default: str) -> str:
        if value is None or isinstance(value, dict | list | tuple | set):
            return default
        return str(value)

    @staticmethod
    def _config_choice(
        value: Any,
        choices: set[str],
        default: str,
    ) -> str:
        scalar = MLIPFineTuningAgent._config_scalar(value, default)
        return scalar if scalar in choices else default

    @staticmethod
    def _config_int(value: Any, default: int) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _config_float(value: Any, default: float) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _config_bool(value: Any, default: bool) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in {"yes", "true", "t", "y", "1"}:
                return True
            if lowered in {"no", "false", "f", "n", "0"}:
                return False
        if value is None:
            return default
        return bool(value)

    @staticmethod
    def _mace_run_name(
        payload: Mapping[str, Any],
        state: Mapping[str, Any],
    ) -> str:
        name = MLIPFineTuningAgent._config_scalar(payload.get("name"), "")
        if not name:
            material = str(state.get("material_description") or "mlip")
            name = "ursa_" + re.sub(r"[^A-Za-z0-9_.-]+", "_", material).strip("_")
        return name[:80] or "ursa_mlip_finetune"

    @staticmethod
    def _strip_mace_atomic_numbers(config_yaml: str) -> str:
        """Drop atomic_numbers entries that MACE infers from extxyz inputs."""
        stripped_lines: list[str] = []
        skip_block_indent: int | None = None

        for line in config_yaml.splitlines():
            indent = len(line) - len(line.lstrip())
            stripped = line.strip()
            if skip_block_indent is not None:
                if stripped and indent <= skip_block_indent:
                    skip_block_indent = None
                else:
                    continue

            if re.match(r"^\s*atomic_numbers\s*:", line):
                if not line.split(":", 1)[1].strip():
                    skip_block_indent = indent
                continue

            stripped_lines.append(line)

        return "\n".join(stripped_lines).rstrip() + "\n"

    def _sanitize_mace_training_config_text(
        self,
        config_yaml: str,
        foundation_mlip: str,
        state: Mapping[str, Any] | None = None,
    ) -> str:
        state = state or {}
        if state.get("train_path"):
            train_file = self._absolute_config_path(state.get("train_path"))
            valid_file = self._absolute_config_path(state.get("val_path"))
            lines = [
                f"name: {self._mace_run_name({}, state)}",
                "seed: 123",
                "work_dir: .",
                "log_dir: logs",
                "model_dir: models",
                "checkpoints_dir: checkpoints",
                "results_dir: results",
                "downloads_dir: downloads",
                "model: MACE",
                f"foundation_model: {foundation_mlip}",
                "foundation_model_kwargs: '{}'",
                "multiheads_finetuning: false",
                f"device: {self._config_choice(self.device, {'cpu', 'cuda', 'mps', 'xpu'}, 'cpu')}",
                "default_dtype: float32",
                f"train_file: {train_file}",
                "energy_key: energy",
                "forces_key: forces",
                "compute_forces: true",
                f"compute_stress: {str(bool(state.get('is_periodic', True))).lower()}",
                "loss: weighted",
                "energy_weight: 1.0",
                "forces_weight: 100.0",
                "optimizer: adam",
                "scheduler: ReduceLROnPlateau",
                "batch_size: 1",
                "valid_batch_size: 1",
                "lr: 0.0001",
                "max_num_epochs: 100",
                "patience: 20",
                "E0s: average",
            ]
            if valid_file:
                lines.insert(10, f"valid_file: {valid_file}")
            else:
                lines.insert(10, "valid_fraction: 0.1")
            return self._strip_mace_atomic_numbers("\n".join(lines) + "\n")

        normalized_default, _ = self._normalize_mace_foundation_model(foundation_mlip)
        lines = config_yaml.splitlines()
        updated_lines: list[str] = []
        replaced = False

        for line in lines:
            if re.match(r"^\s*foundation_model\s*:", line):
                indent = line[: len(line) - len(line.lstrip())]
                raw_value = line.split(":", 1)[1].strip().strip("'\"")
                normalized_config, _ = self._normalize_mace_foundation_model(
                    raw_value or normalized_default
                )
                if not self._is_supported_mace_foundation_model(normalized_config):
                    normalized_config = normalized_default
                updated_lines.append(f"{indent}foundation_model: {normalized_config}")
                replaced = True
            else:
                updated_lines.append(line)

        if not replaced:
            updated_lines.append(f"foundation_model: {normalized_default}")

        return self._strip_mace_atomic_numbers("\n".join(updated_lines).rstrip() + "\n")

    def _normalize_inputs(self, inputs: Any) -> Mapping[str, Any]:
        normalized = dict(super()._normalize_inputs(inputs))
        if "messages" in normalized and "material_description" not in normalized:
            messages = normalized.get("messages") or []
            if messages:
                normalized["material_description"] = getattr(
                    messages[-1], "content", str(messages[-1])
                )
        return normalized

    def format_result(self, result: MLIPFineTuningState) -> str:
        artifacts = result.get("artifacts", {})
        report = result.get("report_path") or artifacts.get("report")
        model = result.get("finetuned_model_path")
        metrics = result.get("evaluation_metrics", {})
        return (
            f"MLIP fine-tuning workflow complete. Model: {model or 'not produced'}. "
            f"Report: {report or 'not produced'}. Metrics: {metrics}"
        )

    def _validate_and_initialize(
        self,
        state: MLIPFineTuningState,
        config: RunnableConfig,
    ) -> MLIPFineTuningState:
        warnings = list(state.get("warnings", []))
        material = state.get("material_description", "").strip()
        elements = list(state.get("elements", []))
        dft_engine = state.get("dft_engine", "gpaw")
        requested_foundation_mlip = state.get("foundation_mlip", "mace-mp-0-medium")
        foundation_mlip, foundation_was_normalized = (
            self._normalize_mace_foundation_model(requested_foundation_mlip)
        )
        if foundation_was_normalized:
            warnings.append(
                "Normalized MACE foundation model "
                f"{requested_foundation_mlip!r} to {foundation_mlip!r} for "
                "the installed mace_run_train CLI."
            )

        if "messages" in state and (not material or not elements):
            try:
                request = str(getattr(state["messages"][-1], "content", material))
                parsed = self._safe_json_loads(
                    self.request_chain.invoke({"request": request})
                )
                material = material or parsed.get("material_description", request)
                elements = elements or list(parsed.get("elements", []))
                state["is_periodic"] = bool(
                    state.get("is_periodic", parsed.get("is_periodic", True))
                )
            except (
                json.JSONDecodeError,
                KeyError,
                TypeError,
                ValueError,
            ) as exc:
                warnings.append(f"Request parsing failed: {exc}")

        if not material:
            return {
                **state,
                "error": "material_description is required",
                "warnings": warnings,
            }

        if not elements:
            elements = self._infer_elements(material)
            if not elements:
                return {
                    **state,
                    "material_description": material,
                    "error": "elements are required or must be inferable",
                    "warnings": warnings,
                }

        is_periodic = bool(
            state.get(
                "is_periodic",
                not any(word in material.lower() for word in ("molecule", "cluster")),
            )
        )
        if dft_engine in MOLECULAR_DFT_BACKENDS and is_periodic:
            return {
                **state,
                "material_description": material,
                "elements": elements,
                "dft_engine": dft_engine,
                "foundation_mlip": foundation_mlip,
                "is_periodic": is_periodic,
                "error": (
                    f"DFT engine {dft_engine!r} is molecular-only; use GPAW, "
                    "VASP, or QE for periodic materials."
                ),
                "warnings": warnings,
            }

        if dft_engine in PERIODIC_DFT_BACKENDS and not is_periodic:
            warnings.append(
                f"DFT engine {dft_engine!r} is configured as periodic; "
                "molecular calculations may need ORCA or explicit nonperiodic settings."
            )

        if self.mlip_backend != "mace":
            return {
                **state,
                "material_description": material,
                "elements": elements,
                "dft_engine": dft_engine,
                "foundation_mlip": foundation_mlip,
                "is_periodic": is_periodic,
                "error": f"Unsupported MLIP backend: {self.mlip_backend}",
                "warnings": warnings,
            }

        if not self._is_supported_mace_foundation_model(foundation_mlip):
            warnings.append(
                f"Foundation MLIP {foundation_mlip!r} is not a known MACE "
                "foundation model and does not exist as a local path."
            )

        initialized: MLIPFineTuningState = {
            **state,
            "material_description": material,
            "elements": elements,
            "dft_engine": dft_engine,
            "foundation_mlip": foundation_mlip,
            "mlip_backend": self.mlip_backend,
            "n_target_structures": int(state.get("n_target_structures", 50)),
            "target_energy_rmse_ev_per_atom": float(
                state.get("target_energy_rmse_ev_per_atom", 0.01)
            ),
            "target_force_rmse_ev_per_a": float(
                state.get("target_force_rmse_ev_per_a", 0.05)
            ),
            "max_active_learning_iterations": int(
                state.get(
                    "max_active_learning_iterations",
                    self.max_active_learning_iterations,
                )
            ),
            "is_periodic": is_periodic,
            "workspace": str(self.workspace_path),
            "active_learning_iteration": int(state.get("active_learning_iteration", 0)),
            "dft_fix_attempts": int(state.get("dft_fix_attempts", 0)),
            "training_fix_attempts": int(state.get("training_fix_attempts", 0)),
            "dft_failure_log": list(state.get("dft_failure_log", [])),
            "dft_execution_mode": state.get("dft_execution_mode", "local"),
            "env_source_file": str(state.get("env_source_file", "")).strip(),
            "dft_processes_per_job": int(
                state.get("dft_processes_per_job", self.mpi_procs)
            ),
            "slurm_placement": state.get("slurm_placement", "auto"),
            "slurm_nodes": int(state.get("slurm_nodes", 1)),
            "slurm_repair_guidance": str(state.get("slurm_repair_guidance", "")),
            "slurm_poll_interval_seconds": int(
                state.get(
                    "slurm_poll_interval_seconds", self.slurm_poll_interval_seconds
                )
            ),
            "warnings": warnings,
            "error": "",
        }
        initialized["workflow_log"] = self._record(
            initialized,
            "Fine-tuning request validated",
            stage="validate",
            config=config,
            dft_engine=dft_engine,
            is_periodic=is_periodic,
            elements=elements,
        )
        self._checkpoint_state(initialized, "validate", config)
        return initialized

    @staticmethod
    def _infer_elements(text: str) -> list[str]:
        try:
            from ase.data import chemical_symbols
        except ImportError:
            chemical_symbols = [
                "H",
                "He",
                "Li",
                "Be",
                "B",
                "C",
                "N",
                "O",
                "F",
                "Ne",
                "Na",
                "Mg",
                "Al",
                "Si",
                "P",
                "S",
                "Cl",
                "Ar",
                "K",
                "Ca",
                "Fe",
                "Ni",
                "Cu",
                "Zn",
                "Ag",
                "Au",
                "Pb",
            ]
        found: list[str] = []
        for symbol in chemical_symbols:
            if not symbol or symbol == "X":
                continue
            if re.search(rf"(?<![a-zA-Z]){re.escape(symbol)}(?![a-z])", text):
                found.append(symbol)
        return found

    def _route_validation(self, state: MLIPFineTuningState) -> str:
        return "fatal" if state.get("error") else "ok"

    def _plan_sampling(
        self,
        state: MLIPFineTuningState,
        config: RunnableConfig,
    ) -> MLIPFineTuningState:
        raw = self.plan_chain.invoke(
            {
                "material_description": state["material_description"],
                "elements": state["elements"],
                "is_periodic": state["is_periodic"],
                "dft_engine": state["dft_engine"],
                "foundation_mlip": state["foundation_mlip"],
                "n_target_structures": state["n_target_structures"],
                "iteration": state.get("active_learning_iteration", 0),
            }
        )
        plan = self._safe_json_loads(raw)
        plan = self._augment_molecular_packing_plan(state, plan)
        plan = self._normalize_or_repair_sampling_plan(state, plan)
        updated = {
            **state,
            "sampling_plan": plan,
            "workflow_log": self._record(
                state,
                "Sampling strategy planned",
                stage="plan_sampling",
                config=config,
                methods=plan.get("methods", []),
                rationale=plan.get("rationale", ""),
            ),
        }
        self._checkpoint_state(updated, "plan_sampling", config)
        return updated

    def _normalize_or_repair_sampling_plan(
        self,
        state: MLIPFineTuningState,
        plan: dict[str, Any],
    ) -> dict[str, Any]:
        """Repair invalid LLM sampling proposals instead of aborting the graph."""
        supported = sorted(self._supported_sampling_methods())
        candidate = plan
        for _ in range(2):
            try:
                return self._normalize_sampling_plan(state, candidate)
            except (TypeError, ValueError) as exc:
                LOGGER.warning("Invalid sampling plan; requesting correction: %s", exc)
                try:
                    raw = self.sampling_plan_correction_chain.invoke(
                        {
                            "validation_error": str(exc),
                            "supported_methods": supported,
                            "remaining_budget": max(
                                0,
                                int(state["n_target_structures"])
                                - int(state.get("n_labeled", 0)),
                            ),
                            "invalid_plan": json.dumps(candidate, default=str),
                        }
                    )
                    candidate = self._augment_molecular_packing_plan(
                        state, self._safe_json_loads(raw)
                    )
                except (json.JSONDecodeError, TypeError, ValueError) as repair_exc:
                    LOGGER.warning("Sampling-plan correction failed: %s", repair_exc)
                    break

        LOGGER.warning(
            "Sampling-plan corrections remained invalid; using a safe executable plan"
        )
        fallback = dict(candidate)
        fallback["methods"] = ["random_displacements", "elastic_strains"]
        fallback.pop("sampling_allocations", None)
        fallback.setdefault("rattle_stdevs", [0.01, 0.03, 0.05])
        fallback.setdefault("n_rattles_per_seed", 1)
        return self._normalize_sampling_plan(state, fallback)

    @staticmethod
    def _supported_sampling_methods() -> frozenset[str]:
        return frozenset(
            {
                "random_displacements",
                "elastic_strains",
                "npt_md",
                "nvt_md",
                "high_temperature_md",
                "defects",
                "vacancies",
                "surfaces",
                "normal_modes",
                "molecular_conformers",
            }
        )

    def _normalize_sampling_plan(
        self,
        state: MLIPFineTuningState,
        plan: dict[str, Any],
    ) -> dict[str, Any]:
        """Turn the LLM's scientific proposal into an executable budget."""
        normalized = dict(plan)
        methods = list(dict.fromkeys(str(method) for method in plan.get("methods", [])))
        supported = self._supported_sampling_methods()
        unsupported = sorted(set(methods) - supported)
        if unsupported:
            raise ValueError(f"Unsupported sampling methods: {', '.join(unsupported)}")
        normalized["methods"] = methods
        normalized["include_vacancies"] = bool(
            plan.get("include_vacancies", False) or "vacancies" in methods
        )

        temperatures = [float(value) for value in plan.get("md_temperatures_k", [])]
        snapshots_per_temperature = max(
            1, int(plan.get("md_snapshots_per_temperature", 5))
        )
        normalized["md_temperatures_k"] = temperatures
        normalized["md_snapshots_per_temperature"] = snapshots_per_temperature
        normalized.setdefault("md_equilibration_steps", 100)
        normalized.setdefault("md_interval_steps", 20)
        normalized.setdefault("relax_reference", bool(state["is_periodic"]))
        normalized.setdefault("relax_fmax_ev_per_a", 0.03)
        normalized.setdefault("relax_max_steps", 100)
        normalized.setdefault(
            "strain_modes",
            ["hydrostatic", "uniaxial_x", "uniaxial_y", "uniaxial_z", "shear_xy"],
        )

        allocations = {
            str(key): max(0, int(value))
            for key, value in dict(plan.get("sampling_allocations") or {}).items()
        }
        if "high_temperature_md" in allocations:
            allocations["npt_md"] = allocations.get("npt_md", 0) + allocations.pop(
                "high_temperature_md"
            )
        allowed_allocations = {
            "reference",
            "random_displacements",
            "elastic_strains",
            "npt_md",
            "nvt_md",
        }
        unknown_allocations = sorted(set(allocations) - allowed_allocations)
        if unknown_allocations:
            raise ValueError(
                "Unsupported sampling allocation keys: "
                + ", ".join(unknown_allocations)
            )
        if allocations.get("npt_md", 0) and allocations.get("nvt_md", 0):
            raise ValueError("A sampling iteration cannot allocate both NPT and NVT MD")
        remaining_budget = max(
            0,
            int(state["n_target_structures"]) - int(state.get("n_labeled", 0)),
        )
        if not allocations:
            n_seeds = max(
                1,
                len(plan.get("bulk_phases") or [None])
                * len(plan.get("composition_grid") or [None]),
            )
            n_rattles = (
                n_seeds
                * len(plan.get("rattle_stdevs", []))
                * int(plan.get("n_rattles_per_seed", 0))
                if "random_displacements" in methods
                else 0
            )
            md_method = "npt_md" if "npt_md" in methods else "nvt_md"
            proposed_md = (
                len(temperatures) * snapshots_per_temperature
                if {"npt_md", "nvt_md", "high_temperature_md"} & set(methods)
                else 0
            )
            n_seeds = min(n_seeds, remaining_budget)
            n_rattles = min(n_rattles, max(0, remaining_budget - n_seeds))
            n_md = min(
                proposed_md,
                max(0, remaining_budget - n_seeds - n_rattles),
            )
            n_strains = max(0, remaining_budget - n_seeds - n_rattles - n_md)
            allocations = {
                "reference": n_seeds,
                "random_displacements": n_rattles,
                "elastic_strains": n_strains if "elastic_strains" in methods else 0,
                md_method: n_md,
            }
        allocated = sum(allocations.values())
        if allocated != remaining_budget:
            raise ValueError(
                "Sampling allocations must equal the remaining DFT budget: "
                f"allocated {allocated}, remaining budget {remaining_budget}"
            )
        normalized["sampling_allocations"] = allocations
        return normalized

    def _augment_molecular_packing_plan(
        self,
        state: MLIPFineTuningState,
        plan: dict[str, Any],
    ) -> dict[str, Any]:
        if state["is_periodic"]:
            return plan

        material = state["material_description"]
        lowered = material.lower()
        if "box" not in lowered and "molecules" not in lowered:
            return plan

        augmented = dict(plan)
        n_molecules = self._planned_molecule_count(state, augmented)
        if n_molecules > 1:
            augmented.setdefault("material_class", "cluster")
            augmented.setdefault(
                "reference_molecule", self._reference_molecule_name(state, augmented)
            )
            augmented.setdefault("n_molecules", n_molecules)
            augmented.setdefault("box_size_angstrom", None)
            augmented.setdefault("min_interatomic_distance_angstrom", 1.8)
            methods = list(augmented.get("methods") or [])
            if "molecular_conformers" not in methods:
                methods.append("molecular_conformers")
            if "random_displacements" not in methods:
                methods.append("random_displacements")
            augmented["methods"] = methods
        return augmented

    def _generate_structures(
        self,
        state: MLIPFineTuningState,
        config: RunnableConfig,
    ) -> MLIPFineTuningState:
        np, _, _, _, _, ase_read, ase_write = self._optional_imports()
        structures_dir = self._stage_dir("structures")
        iteration = state.get("active_learning_iteration", 0)
        plan = self._normalize_or_repair_sampling_plan(state, state["sampling_plan"])
        methods = set(plan.get("methods", []))
        allocations = dict(plan["sampling_allocations"])
        candidates: list[str] = []
        metadata: list[dict[str, Any]] = []
        start_idx = len(list(structures_dir.glob("*.extxyz")))

        seeds = (
            self._periodic_seed_structures(state, plan)
            if state["is_periodic"]
            else self._molecular_seed_structures(state, plan)
        )
        if plan.get("relax_reference"):
            seeds = self._relax_seed_structures(seeds, plan, state)

        def save_structure(atoms: Any, suffix: str, details: dict[str, Any]) -> None:
            path = structures_dir / (
                f"iter{iteration:02d}_struct{start_idx + len(candidates):05d}_{suffix}.extxyz"
            )
            ase_write(path, atoms)
            candidates.append(str(path))
            metadata.append(details)

        reference_target = allocations.get("reference", 0)
        for seed_index in range(reference_target):
            atoms = seeds[seed_index % len(seeds)]
            save_structure(atoms, "seed", {"kind": "seed", "seed_index": seed_index})

        rattle_target = allocations.get("random_displacements", 0)
        if "random_displacements" in methods and rattle_target:
            rattle_index = 0
            rattle_stdevs = [float(value) for value in plan.get("rattle_stdevs", [])]
            if not rattle_stdevs:
                raise ValueError("random_displacements requires rattle_stdevs")
            while rattle_index < rattle_target:
                atoms = seeds[rattle_index % len(seeds)]
                stdev = rattle_stdevs[rattle_index % len(rattle_stdevs)]
                rattled = atoms.copy()
                rattled.rattle(
                    stdev=stdev,
                    seed=self.random.randint(0, 2**31 - 1),
                )
                save_structure(
                    rattled,
                    f"rattle{stdev:.3f}",
                    {"kind": "rattle", "stdev": stdev},
                )
                rattle_index += 1

        strain_target = allocations.get("elastic_strains", 0)
        if state["is_periodic"] and "elastic_strains" in methods and strain_target:
            magnitudes = [float(value) for value in plan.get("strain_magnitudes", [])]
            modes = [str(value) for value in plan.get("strain_modes", [])]
            if not magnitudes or not modes:
                raise ValueError(
                    "elastic_strains requires strain_magnitudes and strain_modes"
                )
            for index in range(strain_target):
                atoms = seeds[index % len(seeds)]
                magnitude = magnitudes[index % len(magnitudes)]
                mode = modes[index % len(modes)]
                strained = self._apply_strain(atoms, magnitude, mode, np)
                save_structure(
                    strained,
                    f"strain_{mode}_{magnitude:+.3f}",
                    {"kind": "strain", "strain": magnitude, "mode": mode},
                )

        md_kind = "npt_md" if allocations.get("npt_md", 0) else "nvt_md"
        md_target = allocations.get(md_kind, 0)
        if md_target and {"npt_md", "nvt_md", "high_temperature_md"} & methods:
            snapshots = self._generate_md_snapshots(
                seeds,
                plan,
                state,
                md_kind,
                md_target,
            )
            for snapshot, temperature in snapshots:
                save_structure(
                    snapshot,
                    f"{md_kind}_{temperature:.0f}K",
                    {"kind": md_kind, "temperature_k": temperature},
                )

        if plan.get("include_vacancies") or "vacancies" in methods:
            for atoms in seeds:
                if len(atoms) <= 1:
                    continue
                vacancy = atoms.copy()
                del vacancy[self.random.randrange(len(vacancy))]
                save_structure(vacancy, "vacancy", {"kind": "vacancy"})

        expected = sum(allocations.values())
        generated_allocated = sum(
            1
            for item in metadata
            if item["kind"] in {"seed", "rattle", "strain", "npt_md", "nvt_md"}
        )
        rebalanced = generated_allocated != expected
        if generated_allocated < expected:
            shortfall = expected - generated_allocated
            LOGGER.warning(
                "Sampling generated %d of %d allocated structures; filling the "
                "shortfall with %d random displacements",
                generated_allocated,
                expected,
                shortfall,
            )
            fallback_stdevs = [
                float(value) for value in plan.get("rattle_stdevs", [0.01, 0.03])
            ] or [0.01, 0.03]
            for index in range(shortfall):
                rattled = seeds[index % len(seeds)].copy()
                stdev = fallback_stdevs[index % len(fallback_stdevs)]
                rattled.rattle(
                    stdev=stdev,
                    seed=self.random.randint(0, 2**31 - 1),
                )
                save_structure(
                    rattled,
                    f"budget_fill_rattle{stdev:.3f}",
                    {
                        "kind": "rattle",
                        "stdev": stdev,
                        "rebalanced_from_shortfall": True,
                    },
                )
            generated_allocated += shortfall
        elif generated_allocated > expected:
            LOGGER.warning(
                "Sampling generated %d allocated structures for a budget of %d; "
                "trimming the excess",
                generated_allocated,
                expected,
            )
            allocated_kinds = {"seed", "rattle", "strain", "npt_md", "nvt_md"}
            keep_indices: list[int] = []
            allocated_kept = 0
            for index, item in enumerate(metadata):
                if item["kind"] not in allocated_kinds or allocated_kept < expected:
                    keep_indices.append(index)
                    if item["kind"] in allocated_kinds:
                        allocated_kept += 1
            candidates = [candidates[index] for index in keep_indices]
            metadata = [metadata[index] for index in keep_indices]
            generated_allocated = expected
        coverage: dict[str, int] = {}
        coverage_names = {
            "seed": "reference",
            "rattle": "random_displacements",
            "strain": "elastic_strains",
        }
        for item in metadata:
            kind = coverage_names.get(str(item["kind"]), str(item["kind"]))
            coverage[kind] = coverage.get(kind, 0) + 1

        updated = {
            **state,
            "candidate_structures": candidates,
            "structure_metadata": metadata,
            "sampling_coverage": {
                "requested": allocations,
                "generated": coverage,
                "complete": generated_allocated == expected,
                "rebalanced": rebalanced,
            },
            "workflow_log": self._record(
                state,
                "Candidate structures generated",
                stage="generate_structures",
                config=config,
                count=len(candidates),
                coverage=coverage,
            ),
        }
        if candidates:
            # Verify the files are readable while optional imports are hot.
            ase_read(candidates[0])
        self._checkpoint_state(updated, "generate_structures", config)
        return updated

    @staticmethod
    def _apply_strain(atoms: Any, magnitude: float, mode: str, np: Any) -> Any:
        deformation = np.eye(3)
        if mode == "hydrostatic":
            deformation *= 1.0 + magnitude
        elif mode.startswith("uniaxial_") and mode[-1] in "xyz":
            deformation["xyz".index(mode[-1]), "xyz".index(mode[-1])] += magnitude
        elif mode.startswith("shear_") and len(mode) == 8:
            first, second = mode[-2:]
            if first not in "xyz" or second not in "xyz" or first == second:
                raise ValueError(f"Invalid strain mode: {mode}")
            i, j = "xyz".index(first), "xyz".index(second)
            deformation[i, j] += magnitude / 2.0
            deformation[j, i] += magnitude / 2.0
        else:
            raise ValueError(f"Invalid strain mode: {mode}")
        strained = atoms.copy()
        strained.set_cell(np.asarray(atoms.cell) @ deformation.T, scale_atoms=True)
        return strained

    def _foundation_calculator(self, state: Mapping[str, Any]) -> Any:
        try:
            from mace.calculators import MACECalculator, mace_mp
        except ImportError as exc:
            try:
                from ase.calculators.emt import EMT
            except ImportError:
                raise RuntimeError(
                    "Foundation-MLIP sampling requires importable mace-torch; "
                    "the ASE EMT fallback is also unavailable"
                ) from exc
            message = (
                "mace-torch is not importable by the agent interpreter; using ASE "
                "EMT as the sampling potential. This fallback is suitable only for "
                "elements supported by EMT."
            )
            LOGGER.warning(message)
            warnings = state.get("warnings")
            if isinstance(warnings, list) and message not in warnings:
                warnings.append(message)
            return EMT()

        foundation = str(state["foundation_mlip"])
        if Path(foundation).expanduser().exists():
            return MACECalculator(
                model_paths=foundation,
                device=self.device,
                default_dtype="float32",
            )
        return mace_mp(
            model=foundation,
            device=self.device,
            default_dtype="float32",
        )

    def _md_sampling_calculator(self, state: Mapping[str, Any]) -> Any:
        """Return the inexpensive force calculator used only for MD sampling."""
        if self.md_sampling_backend == "mace":
            return self._foundation_calculator(state)

        if self.md_sampling_backend == "eam":
            try:
                from ase.calculators.eam import EAM
            except ImportError as exc:
                raise RuntimeError(
                    "EAM MD sampling requires ASE's EAM calculator"
                ) from exc
            return EAM(potential=str(self.eam_potential_path))

        try:
            from ase.calculators.emt import EMT
        except ImportError as exc:
            raise RuntimeError("EMT MD sampling requires ASE's EMT calculator") from exc
        return EMT()

    def _relax_seed_structures(
        self,
        seeds: list[Any],
        plan: Mapping[str, Any],
        state: Mapping[str, Any],
    ) -> list[Any]:
        try:
            from ase.filters import FrechetCellFilter
            from ase.optimize import FIRE
        except ImportError as exc:
            raise RuntimeError("Reference relaxation requires ASE optimizers") from exc

        calculator = self._foundation_calculator(state)
        relaxed_seeds: list[Any] = []
        for seed in seeds:
            relaxed = seed.copy()
            relaxed.calc = calculator
            target = FrechetCellFilter(relaxed) if all(relaxed.pbc) else relaxed
            optimizer = FIRE(target, logfile=None)
            optimizer.run(
                fmax=float(plan.get("relax_fmax_ev_per_a", 0.03)),
                steps=max(1, int(plan.get("relax_max_steps", 100))),
            )
            relaxed.calc = None
            relaxed_seeds.append(relaxed)
        return relaxed_seeds

    def _generate_md_snapshots(
        self,
        seeds: list[Any],
        plan: Mapping[str, Any],
        state: Mapping[str, Any],
        ensemble: str,
        target: int,
    ) -> list[tuple[Any, float]]:
        """Run inexpensive sampling MD and return decorrelated configurations."""
        try:
            import numpy as np
            from ase import units
            from ase.md.langevin import Langevin
            from ase.md.nptberendsen import NPTBerendsen
            from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
        except ImportError as exc:
            raise RuntimeError(
                "Temperature sampling requires ASE MD in the agent environment"
            ) from exc

        calculator = self._md_sampling_calculator(state)

        temperatures = [float(value) for value in plan.get("md_temperatures_k", [])]
        if not temperatures:
            raise ValueError("MD sampling requires md_temperatures_k")
        equilibration = max(0, int(plan.get("md_equilibration_steps", 100)))
        interval = max(1, int(plan.get("md_interval_steps", 20)))
        snapshots: list[tuple[Any, float]] = []
        for temperature_index, temperature in enumerate(temperatures):
            atoms = seeds[temperature_index % len(seeds)].copy()
            atoms.calc = calculator
            MaxwellBoltzmannDistribution(
                atoms,
                temperature_K=temperature,
                rng=np.random.RandomState(self.random.randint(0, 2**31 - 1)),
            )
            if ensemble == "npt_md":
                dynamics = NPTBerendsen(
                    atoms,
                    timestep=1.0 * units.fs,
                    temperature_K=temperature,
                    taut=100.0 * units.fs,
                    pressure_au=0.0,
                    taup=1000.0 * units.fs,
                    compressibility_au=0.0075 / units.GPa,
                )
            else:
                dynamics = Langevin(
                    atoms,
                    timestep=1.0 * units.fs,
                    temperature_K=temperature,
                    friction=0.01 / units.fs,
                )
            dynamics.run(equilibration)
            per_temperature = min(
                int(plan.get("md_snapshots_per_temperature", 5)),
                target - len(snapshots),
            )
            for _ in range(per_temperature):
                dynamics.run(interval)
                snapshot = atoms.copy()
                snapshot.calc = None
                snapshots.append((snapshot, temperature))
            if len(snapshots) >= target:
                break
        if len(snapshots) != target:
            raise RuntimeError(f"MD generated {len(snapshots)} of {target} snapshots")
        return snapshots

    def _periodic_seed_structures(
        self,
        state: MLIPFineTuningState,
        plan: Mapping[str, Any],
    ) -> list[Any]:
        _, _, bulk, _, surface, _, _ = self._optional_imports()
        phases = plan.get("bulk_phases") or [
            {"crystal": "fcc", "element": state["elements"][0], "a0": 4.0}
        ]
        compositions = plan.get("composition_grid") or [
            {el: 1.0 / len(state["elements"]) for el in state["elements"]}
        ]
        supercell = tuple(int(x) for x in plan.get("supercell_size", [2, 2, 2]))
        seeds: list[Any] = []
        for phase in phases:
            crystal = phase.get("crystal", "fcc")
            element = phase.get("element") or state["elements"][0]
            a0 = float(phase.get("a0", 4.0))
            try:
                atoms = bulk(element, crystal, a=a0, cubic=True).repeat(supercell)
            except (TypeError, ValueError, RuntimeError):
                atoms = bulk(element, "fcc", a=a0, cubic=True).repeat(supercell)
            for composition in compositions:
                comp_atoms = atoms.copy()
                self._apply_composition(comp_atoms, composition)
                seeds.append(comp_atoms)
                for hkl in plan.get("surface_miller_indices", []):
                    if "surfaces" not in plan.get("methods", []):
                        continue
                    try:
                        slab = surface(comp_atoms, tuple(hkl), 3, vacuum=10.0)
                        seeds.append(slab)
                    except (TypeError, ValueError, RuntimeError) as exc:
                        LOGGER.warning("Surface generation failed for %s: %s", hkl, exc)
        return seeds

    def _molecular_seed_structures(
        self,
        state: MLIPFineTuningState,
        plan: Mapping[str, Any],
    ) -> list[Any]:
        np, Atoms, _, molecule, _, _, _ = self._optional_imports()
        reference = self._reference_molecule_name(state, plan)
        seeds: list[Any] = []
        try:
            base = molecule(str(reference))
        except (KeyError, TypeError, ValueError, RuntimeError):
            positions = [(1.5 * i, 0.0, 0.0) for i in range(len(state["elements"]))]
            base = Atoms("".join(state["elements"]), positions=positions)

        n_molecules = self._planned_molecule_count(state, plan)
        if n_molecules > 1:
            base = self._pack_molecules(base, n_molecules, plan, np)
            base.info["n_molecules"] = n_molecules
            base.info["reference_molecule"] = str(reference)

        seeds.append(base)
        base = seeds[0]
        for scale in (0.92, 0.96, 1.04, 1.08):
            stretched = base.copy()
            com = stretched.get_center_of_mass()
            stretched.set_positions((stretched.get_positions() - com) * scale + com)
            seeds.append(stretched)
        return seeds

    def _reference_molecule_name(
        self,
        state: MLIPFineTuningState,
        plan: Mapping[str, Any],
    ) -> str:
        reference = str(plan.get("reference_molecule") or "").strip()
        material = state["material_description"]
        text = f"{reference} {material}".lower()
        aliases = {
            "water": "H2O",
            "ammonia": "NH3",
            "methane": "CH4",
            "carbon dioxide": "CO2",
            "co2": "CO2",
            "nitrogen": "N2",
            "oxygen": "O2",
            "hydrogen": "H2",
        }
        for name, ase_name in aliases.items():
            if name in text:
                return ase_name
        formula = re.search(
            r"\b([A-Z][a-z]?\d*(?:[A-Z][a-z]?\d*){1,})\b",
            reference or material,
        )
        return formula.group(1) if formula else reference or material

    @staticmethod
    def _planned_molecule_count(
        state: MLIPFineTuningState,
        plan: Mapping[str, Any],
    ) -> int:
        for key in ("n_molecules", "num_molecules", "molecule_count"):
            try:
                value = int(plan.get(key, 0))
            except (TypeError, ValueError):
                value = 0
            if value > 0:
                return value

        match = re.search(
            r"\b(\d+)\s+(?:[A-Za-z0-9_()+-]+\s+)?molecules?\b",
            state["material_description"],
            flags=re.IGNORECASE,
        )
        return max(1, int(match.group(1))) if match else 1

    def _pack_molecules(
        self,
        molecule_atoms: Any,
        n_molecules: int,
        plan: Mapping[str, Any],
        np: Any,
    ) -> Any:
        _, Atoms, _, _, _, _, _ = self._optional_imports()
        base = molecule_atoms.copy()
        base_center = base.get_center_of_mass()
        base_positions = base.get_positions() - base_center
        base_symbols = base.get_chemical_symbols()
        min_distance = self._planned_min_interatomic_distance(plan)
        box_lengths = self._planned_box_lengths(plan, n_molecules, base_positions, np)

        for _ in range(4):
            packed = self._try_random_pack(
                Atoms,
                base_symbols,
                base_positions,
                n_molecules,
                box_lengths,
                min_distance,
                np,
            )
            if packed is not None:
                return packed
            box_lengths = box_lengths * 1.25

        return self._grid_pack(
            Atoms,
            base_symbols,
            base_positions,
            n_molecules,
            box_lengths,
            min_distance,
            np,
        )

    @staticmethod
    def _planned_min_interatomic_distance(plan: Mapping[str, Any]) -> float:
        for key in (
            "min_interatomic_distance_angstrom",
            "min_inter_molecular_distance",
            "min_distance_angstrom",
        ):
            try:
                value = float(plan.get(key, 0.0))
            except (TypeError, ValueError):
                value = 0.0
            if value > 0.0:
                return value
        return 1.8

    @staticmethod
    def _planned_box_lengths(
        plan: Mapping[str, Any],
        n_molecules: int,
        base_positions: Any,
        np: Any,
    ) -> Any:
        raw_box = plan.get("box_size_angstrom") or plan.get("box_size")
        if isinstance(raw_box, list | tuple) and len(raw_box) == 3:
            try:
                lengths = np.array([float(x) for x in raw_box], dtype=float)
                if np.all(lengths > 0.0):
                    return lengths
            except (TypeError, ValueError):
                pass
        try:
            scalar_box = float(raw_box)
        except (TypeError, ValueError):
            scalar_box = 0.0
        if scalar_box > 0.0:
            return np.array([scalar_box, scalar_box, scalar_box], dtype=float)

        radius = (
            float(np.linalg.norm(base_positions, axis=1).max())
            if len(base_positions)
            else 0.0
        )
        spacing = max(3.0, 2.0 * radius + 2.0)
        side = math.ceil(n_molecules ** (1.0 / 3.0)) * spacing + 2.0
        return np.array([side, side, side], dtype=float)

    def _try_random_pack(
        self,
        atoms_cls: Any,
        base_symbols: list[str],
        base_positions: Any,
        n_molecules: int,
        box_lengths: Any,
        min_distance: float,
        np: Any,
    ) -> Any | None:
        all_symbols: list[str] = []
        all_positions: list[Any] = []
        radius = (
            float(np.linalg.norm(base_positions, axis=1).max())
            if len(base_positions)
            else 0.0
        )
        margin = max(min_distance, radius + 0.5)
        high = np.maximum(box_lengths - margin, margin)

        for _ in range(n_molecules):
            accepted = False
            for _ in range(500):
                rotation = self._random_rotation_matrix(np)
                center = np.array(
                    [
                        self.random.uniform(float(margin), float(high[axis]))
                        if high[axis] > margin
                        else float(box_lengths[axis]) / 2.0
                        for axis in range(3)
                    ]
                )
                candidate = base_positions @ rotation.T + center
                if self._positions_clear(candidate, all_positions, min_distance, np):
                    all_symbols.extend(base_symbols)
                    all_positions.extend(candidate)
                    accepted = True
                    break
            if not accepted:
                return None

        return atoms_cls(
            all_symbols,
            positions=np.array(all_positions),
            cell=np.diag(box_lengths),
            pbc=False,
        )

    def _grid_pack(
        self,
        atoms_cls: Any,
        base_symbols: list[str],
        base_positions: Any,
        n_molecules: int,
        box_lengths: Any,
        min_distance: float,
        np: Any,
    ) -> Any:
        radius = (
            float(np.linalg.norm(base_positions, axis=1).max())
            if len(base_positions)
            else 0.0
        )
        spacing = max(min_distance + 2.0 * radius, 3.0)
        grid = math.ceil(n_molecules ** (1.0 / 3.0))
        side = max(float(box_lengths.max()), grid * spacing + 2.0 * min_distance)
        cell_lengths = np.array([side, side, side], dtype=float)
        all_symbols: list[str] = []
        all_positions: list[Any] = []

        count = 0
        for ix in range(grid):
            for iy in range(grid):
                for iz in range(grid):
                    if count >= n_molecules:
                        return atoms_cls(
                            all_symbols,
                            positions=np.array(all_positions),
                            cell=np.diag(cell_lengths),
                            pbc=False,
                        )
                    rotation = self._random_rotation_matrix(np)
                    center = np.array(
                        [
                            min_distance + spacing * ix,
                            min_distance + spacing * iy,
                            min_distance + spacing * iz,
                        ]
                    )
                    all_symbols.extend(base_symbols)
                    all_positions.extend(base_positions @ rotation.T + center)
                    count += 1

        return atoms_cls(
            all_symbols,
            positions=np.array(all_positions),
            cell=np.diag(cell_lengths),
            pbc=False,
        )

    @staticmethod
    def _positions_clear(
        candidate: Any,
        existing: list[Any],
        min_distance: float,
        np: Any,
    ) -> bool:
        if not existing:
            return True
        distances = np.linalg.norm(
            candidate[:, None, :] - np.array(existing)[None, :, :],
            axis=2,
        )
        return bool(np.all(distances >= min_distance))

    def _random_rotation_matrix(self, np: Any) -> Any:
        u1 = self.random.random()
        u2 = self.random.random()
        u3 = self.random.random()
        q1 = math.sqrt(1.0 - u1) * math.sin(2.0 * math.pi * u2)
        q2 = math.sqrt(1.0 - u1) * math.cos(2.0 * math.pi * u2)
        q3 = math.sqrt(u1) * math.sin(2.0 * math.pi * u3)
        q4 = math.sqrt(u1) * math.cos(2.0 * math.pi * u3)
        return np.array(
            [
                [
                    1.0 - 2.0 * (q3 * q3 + q4 * q4),
                    2.0 * (q2 * q3 - q1 * q4),
                    2.0 * (q2 * q4 + q1 * q3),
                ],
                [
                    2.0 * (q2 * q3 + q1 * q4),
                    1.0 - 2.0 * (q2 * q2 + q4 * q4),
                    2.0 * (q3 * q4 - q1 * q2),
                ],
                [
                    2.0 * (q2 * q4 - q1 * q3),
                    2.0 * (q3 * q4 + q1 * q2),
                    1.0 - 2.0 * (q2 * q2 + q3 * q3),
                ],
            ]
        )

    def _apply_composition(self, atoms: Any, composition: Mapping[str, float]) -> None:
        labels: list[str] = []
        total = len(atoms)
        items = list(composition.items())
        for element, fraction in items:
            labels.extend([element] * round(float(fraction) * total))
        while len(labels) < total:
            labels.append(items[0][0])
        self.random.shuffle(labels)
        atoms.set_chemical_symbols(labels[:total])

    def _select_structures(
        self,
        state: MLIPFineTuningState,
        config: RunnableConfig,
    ) -> MLIPFineTuningState:
        candidates = list(state.get("candidate_structures", []))
        n_target = int(state["n_target_structures"])
        already_labeled = int(state.get("n_labeled", 0))
        remaining_budget = max(0, n_target - already_labeled)
        if len(candidates) <= remaining_budget:
            selected = candidates
        else:
            buckets: dict[str, list[str]] = {}
            for path in candidates:
                name = Path(path).name
                kind = next(
                    (
                        key
                        for key in (
                            "seed",
                            "rattle",
                            "strain",
                            "vacancy",
                            "surface",
                        )
                        if key in name
                    ),
                    "misc",
                )
                buckets.setdefault(kind, []).append(path)
            selected = []
            keys = list(buckets)
            index = 0
            while len(selected) < remaining_budget and any(buckets.values()):
                key = keys[index % len(keys)]
                if buckets[key]:
                    selected.append(
                        buckets[key].pop(self.random.randrange(len(buckets[key])))
                    )
                index += 1
        updated = {
            **state,
            "selected_structures": selected,
            "workflow_log": self._record(
                state,
                "Structures selected for DFT",
                stage="select_structures",
                config=config,
                selected=len(selected),
                candidates=len(candidates),
            ),
        }
        self._checkpoint_state(updated, "select_structures", config)
        return updated

    def _route_after_selection(self, state: MLIPFineTuningState) -> str:
        return "no_budget" if not state.get("selected_structures") else "continue"

    @staticmethod
    def _route_dft_execution_configuration(state: MLIPFineTuningState) -> str:
        if state.get("error"):
            return "fatal"
        return "submit" if state.get("dft_execution_mode") == "submit" else "run"

    def _write_dft_inputs(
        self,
        state: MLIPFineTuningState,
        config: RunnableConfig,
    ) -> MLIPFineTuningState:
        _, _, _, _, _, ase_read, _ = self._optional_imports()
        dft_dir = self._stage_dir("dft")
        first = ase_read(state["selected_structures"][0])
        raw = self.dft_input_chain.invoke(
            {
                "dft_engine": state["dft_engine"],
                "material_description": state["material_description"],
                "elements": state["elements"],
                "is_periodic": state["is_periodic"],
                "natoms": len(first),
            }
        )
        settings = self._safe_json_loads(raw)
        jobs = self._materialize_dft_jobs(state, settings, dft_dir)
        updated = {
            **state,
            "dft_input_dir": str(dft_dir),
            "dft_jobs": jobs,
            "dft_fix_attempts": 0,
            "workflow_log": self._record(
                state,
                "DFT inputs written",
                stage="write_dft_inputs",
                config=config,
                count=len(jobs),
                dft_engine=state["dft_engine"],
            ),
        }
        self._checkpoint_state(updated, "write_dft_inputs", config)
        return updated

    def _materialize_dft_jobs(
        self,
        state: MLIPFineTuningState,
        settings: Mapping[str, Any],
        dft_dir: Path,
    ) -> list[dict[str, Any]]:
        if state["dft_engine"] == "gpaw":
            return self._write_gpaw_jobs(state, settings, dft_dir)
        if state["dft_engine"] == "vasp":
            return self._write_vasp_jobs(state, settings, dft_dir)
        if state["dft_engine"] == "qe":
            return self._write_qe_jobs(state, settings, dft_dir)
        return self._write_orca_jobs(state, settings, dft_dir)

    def _configure_dft_execution(
        self,
        state: MLIPFineTuningState,
        config: RunnableConfig,
    ) -> MLIPFineTuningState:
        """Validate user Slurm choices and author one launcher per DFT job."""
        mode = state.get("dft_execution_mode", "local")
        jobs = [dict(job) for job in state.get("dft_jobs", [])]
        processes = int(state.get("dft_processes_per_job", self.mpi_procs))
        placement = state.get("slurm_placement", "auto")
        error = ""

        if mode not in {"local", "allocated", "submit"}:
            error = f"Unsupported dft_execution_mode: {mode!r}"
        elif processes < 1:
            error = "dft_processes_per_job must be positive"
        elif placement not in {"auto", "exclusive", "shared"}:
            error = f"Unsupported slurm_placement: {placement!r}"

        node_ids = [str(node) for node in state.get("slurm_node_ids", [])]
        if not error and mode == "allocated":
            if not state.get("slurm_allocation_id") or not node_ids:
                error = (
                    "allocated DFT execution requires slurm_allocation_id and "
                    "slurm_node_ids"
                )
            elif len(node_ids) != len(set(node_ids)):
                error = "slurm_node_ids contains duplicates"
            elif any(not _SAFE_SLURM_VALUE.fullmatch(node) for node in node_ids):
                error = "slurm_node_ids contains an invalid node name"
        if not error and mode == "submit":
            if not state.get("slurm_partition") or not state.get("slurm_time"):
                error = "submit mode requires slurm_partition and slurm_time"
            elif int(state.get("slurm_nodes", 0)) < 1:
                error = "submit mode requires a positive number of nodes per job"
            elif not _SAFE_SLURM_VALUE.fullmatch(str(state["slurm_partition"])):
                error = "slurm_partition contains invalid characters"
            elif state.get("slurm_account") and not _SAFE_SLURM_VALUE.fullmatch(
                str(state["slurm_account"])
            ):
                error = "slurm_account contains invalid characters"
            elif not _SLURM_TIME.fullmatch(str(state["slurm_time"])):
                error = "slurm_time must use [days-]HH:MM:SS"

        if error:
            return {**state, "error": error}
        if mode == "local":
            updated = {
                **state,
                "dft_processes_per_job": processes,
                "workflow_log": self._record(
                    state,
                    "DFT execution configured for the local host",
                    stage="configure_dft_execution",
                    config=config,
                ),
            }
            self._checkpoint_state(updated, "configure_dft_execution", config)
            return updated

        n_nodes = len(node_ids) if mode == "allocated" else int(state["slurm_nodes"])
        exclusive = placement == "exclusive" or (
            placement == "auto" and (mode == "submit" or len(jobs) <= n_nodes)
        )
        for index, job in enumerate(jobs):
            if job.get("status") != "pending":
                continue
            node_id = node_ids[index % n_nodes] if mode == "allocated" else None
            if state["dft_engine"] == "orca":
                input_path = Path(job["input_path"])
                orca_input = input_path.read_text(encoding="utf-8")
                orca_input = re.sub(
                    r"(?is)(%pal\s+.*?\bnprocs\s+)\d+",
                    rf"\g<1>{processes}",
                    orca_input,
                    count=1,
                )
                input_path.write_text(orca_input, encoding="utf-8")
            script_path = Path(job["job_dir"]) / (
                "run_dft.sh" if mode == "allocated" else "run_dft.sbatch"
            )
            script_path.write_text(
                self._slurm_dft_script(
                    state,
                    job,
                    mode=mode,
                    processes=processes,
                    exclusive=exclusive,
                    node_id=node_id,
                ),
                encoding="utf-8",
            )
            script_path.chmod(0o750)
            job["slurm_script"] = str(script_path)
            job["slurm_node_id"] = node_id
            job["execution_mode"] = mode

        updated = {
            **state,
            "dft_jobs": jobs,
            "dft_processes_per_job": processes,
            "slurm_nodes": n_nodes,
            "workflow_log": self._record(
                state,
                "Parallel DFT execution configured",
                stage="configure_dft_execution",
                config=config,
                mode=mode,
                jobs=len(jobs),
                nodes=n_nodes,
                processes_per_job=processes,
                exclusive=exclusive,
            ),
        }
        self._checkpoint_state(updated, "configure_dft_execution", config)
        return updated

    def _slurm_dft_script(
        self,
        state: MLIPFineTuningState,
        job: Mapping[str, Any],
        *,
        mode: str,
        processes: int,
        exclusive: bool,
        node_id: str | None,
    ) -> str:
        engine = state["dft_engine"]
        executable = state.get("dft_executable") or self.dft_cmd_map[engine]
        input_name = Path(job["input_path"]).name
        output_name = Path(job["output_path"]).name
        if engine == "gpaw":
            engine_command = [executable, "python", input_name]
        elif engine == "qe":
            engine_command = [executable, "-in", input_name]
        elif engine == "orca":
            engine_command = [executable, input_name]
        else:
            engine_command = [executable]

        redirect_name = output_name if engine in {"qe", "orca"} else "dft.stdout.log"
        command_text = shlex.join(engine_command) + f" > {shlex.quote(redirect_name)}"
        if engine == "qe":
            # QE must receive its input through ``-in``. LLM-authored wrappers have
            # previously embedded the placeholder in unquoted shell assignments
            # (for example ``DFT_CMD=__DFT_COMMAND__``), causing ``-in`` to be
            # executed as a command, or added inaccurate namelist preflights. Use
            # the deterministic launcher so the exact argv reaches pw.x.
            return self._fallback_slurm_dft_script(
                state,
                mode=mode,
                engine=engine,
                processes=processes,
                exclusive=exclusive,
                node_id=node_id,
                command_text=command_text,
            )
        raw = self.slurm_script_chain.invoke(
            {
                "execution_mode": mode,
                "dft_engine": engine,
                "partition": state.get("slurm_partition") or "not applicable",
                "account": state.get("slurm_account") or "not specified",
                "allocation_id": state.get("slurm_allocation_id") or "not applicable",
                "node_id": node_id or "not applicable",
                "nodes": int(state.get("slurm_nodes", 1)),
                "processes": processes,
                "wall_time": state.get("slurm_time") or "allocation limit",
                "exclusive": exclusive,
                "env_source_file": state.get("env_source_file") or "not specified",
                "repair_guidance": state.get("slurm_repair_guidance") or "none",
            }
        )
        authored = self._safe_json_loads(raw)
        script = str(authored.get("script", ""))
        if script.count("__DFT_COMMAND__") != 1:
            corrected_raw = self.slurm_script_correction_chain.invoke(
                {
                    "execution_mode": mode,
                    "allocation_id": state.get("slurm_allocation_id")
                    or "not applicable",
                    "node_id": node_id or "not applicable",
                    "partition": state.get("slurm_partition") or "not applicable",
                    "account": state.get("slurm_account") or "not specified",
                    "nodes": int(state.get("slurm_nodes", 1)),
                    "processes": processes,
                    "wall_time": state.get("slurm_time") or "allocation limit",
                    "malformed_response": raw[-12000:],
                }
            )
            corrected = self._safe_json_loads(corrected_raw)
            script = str(corrected.get("script", ""))
        if script.count("__DFT_COMMAND__") != 1:
            LOGGER.warning(
                "Slurm script chains did not preserve the DFT placeholder; using "
                "the deterministic fallback launcher"
            )
            return self._fallback_slurm_dft_script(
                state,
                mode=mode,
                engine=engine,
                processes=processes,
                exclusive=exclusive,
                node_id=node_id,
                command_text=command_text,
            )
        structurally_invalid = (
            not script.startswith("#!")
            or (mode == "submit" and "#SBATCH" not in script)
            or (mode == "allocated" and "srun" not in script)
        )
        if structurally_invalid:
            LOGGER.warning(
                "Corrected Slurm script is structurally invalid; using the "
                "deterministic fallback launcher"
            )
            return self._fallback_slurm_dft_script(
                state,
                mode=mode,
                engine=engine,
                processes=processes,
                exclusive=exclusive,
                node_id=node_id,
                command_text=command_text,
            )
        script = script.replace("__DFT_COMMAND__", command_text)
        return self._inject_environment_source(script, state.get("env_source_file"))

    @staticmethod
    def _inject_environment_source(script: str, env_source_file: Any) -> str:
        """Ensure a generated launcher activates the user-selected environment."""
        source_file = str(env_source_file or "").strip()
        if not source_file:
            return script
        source_line = f"source {shlex.quote(source_file)}"
        lines = script.splitlines()
        if source_line in (line.strip() for line in lines):
            return script.rstrip("\n") + "\n"
        insert_at = 1
        for index, line in enumerate(lines):
            if line.startswith("#SBATCH"):
                insert_at = index + 1
        lines.insert(insert_at, source_line)
        return "\n".join(lines) + "\n"

    @staticmethod
    def _fallback_slurm_dft_script(
        state: MLIPFineTuningState,
        *,
        mode: str,
        engine: DFTBackend,
        processes: int,
        exclusive: bool,
        node_id: str | None,
        command_text: str,
    ) -> str:
        tasks = 1 if engine == "orca" else processes
        cpus = processes if engine == "orca" else 1
        if mode == "allocated":
            launch = [
                "srun",
                f"--jobid={state['slurm_allocation_id']}",
                "--exclusive" if exclusive else "--overlap",
                "--nodes=1",
                f"--nodelist={node_id}",
                f"--ntasks={tasks}",
                f"--cpus-per-task={cpus}",
            ]
            script = (
                "#!/usr/bin/env bash\nset -euo pipefail\n"
                + shlex.join(launch)
                + " "
                + command_text
                + "\n"
            )
            return MLIPFineTuningAgent._inject_environment_source(
                script, state.get("env_source_file")
            )

        directives = [
            f"#SBATCH --partition={state['slurm_partition']}",
            f"#SBATCH --time={state['slurm_time']}",
            f"#SBATCH --nodes={int(state.get('slurm_nodes', 1))}",
            f"#SBATCH --ntasks={tasks}",
            f"#SBATCH --cpus-per-task={cpus}",
            "#SBATCH --exclusive" if exclusive else "#SBATCH --oversubscribe",
            "#SBATCH --output=slurm-%j.stdout.log",
            "#SBATCH --error=slurm-%j.stderr.log",
        ]
        if state.get("slurm_account"):
            directives.append(f"#SBATCH --account={state['slurm_account']}")
        launch = shlex.join(
            [
                "srun",
                f"--ntasks={tasks}",
                f"--cpus-per-task={cpus}",
            ]
        )
        script = (
            "#!/usr/bin/env bash\n"
            + "\n".join(directives)
            + "\nset -euo pipefail\n"
            + launch
            + " "
            + command_text
            + "\n"
        )
        return MLIPFineTuningAgent._inject_environment_source(
            script, state.get("env_source_file")
        )

    def _base_job(
        self, name: str, structure_path: str, job_dir: Path
    ) -> dict[str, Any]:
        return {
            "name": name,
            "structure_path": structure_path,
            "job_dir": str(job_dir),
            "returncode": None,
            "status": "pending",
            "stdout": "",
            "stderr": "",
            "attempts": [],
        }

    def _write_gpaw_jobs(
        self,
        state: MLIPFineTuningState,
        settings: Mapping[str, Any],
        dft_dir: Path,
    ) -> list[dict[str, Any]]:
        _, _, _, _, _, ase_read, ase_write = self._optional_imports()
        gpaw_settings = {
            "mode": "fd",
            "xc": "PBE",
            "txt": "gpaw.txt",
            "maxiter": 200,
            **dict(settings.get("settings") or {}),
        }
        jobs: list[dict[str, Any]] = []
        for structure_path in state["selected_structures"]:
            name = Path(structure_path).stem
            job_dir = dft_dir / name
            job_dir.mkdir(parents=True, exist_ok=True)
            atoms = ase_read(structure_path)
            ase_write(job_dir / "structure.traj", atoms)
            script = self._gpaw_script(gpaw_settings)
            script_path = job_dir / "run_gpaw.py"
            script_path.write_text(script, encoding="utf-8")
            job = self._base_job(name, structure_path, job_dir)
            job.update(
                {
                    "input_path": str(script_path),
                    "output_path": str(job_dir / "result.extxyz"),
                    "settings": gpaw_settings,
                }
            )
            jobs.append(job)
        return jobs

    @staticmethod
    def _gpaw_script(settings: Mapping[str, Any]) -> str:
        settings_json = json.dumps(settings, indent=2)
        return f'''from __future__ import annotations

import json

from ase.io import read, write
from gpaw import GPAW

settings = json.loads("""{settings_json}""")
atoms = read("structure.traj")
atoms.calc = GPAW(**settings)
energy = atoms.get_potential_energy()
forces = atoms.get_forces()
atoms.info["energy"] = float(energy)
atoms.arrays["forces"] = forces
try:
    atoms.info["stress"] = atoms.get_stress(voigt=False)
except Exception:
    pass
write("result.extxyz", atoms)
'''

    def _write_vasp_jobs(
        self,
        state: MLIPFineTuningState,
        settings: Mapping[str, Any],
        dft_dir: Path,
    ) -> list[dict[str, Any]]:
        _, _, _, _, _, ase_read, ase_write = self._optional_imports()
        incar = settings.get("incar") or self._default_incar(state["elements"])
        kpoints = settings.get("kpoints") or "Automatic mesh\n0\nGamma\n2 2 2\n0 0 0\n"
        jobs: list[dict[str, Any]] = []
        for structure_path in state["selected_structures"]:
            name = Path(structure_path).stem
            job_dir = dft_dir / name
            job_dir.mkdir(parents=True, exist_ok=True)
            ase_write(job_dir / "POSCAR", ase_read(structure_path), format="vasp")
            (job_dir / "INCAR").write_text(str(incar), encoding="utf-8")
            (job_dir / "KPOINTS").write_text(str(kpoints), encoding="utf-8")
            job = self._base_job(name, structure_path, job_dir)
            job.update(
                {
                    "input_path": str(job_dir / "INCAR"),
                    "output_path": str(job_dir / "vasprun.xml"),
                    "settings": {"incar": incar, "kpoints": kpoints},
                }
            )
            jobs.append(job)
        return jobs

    @staticmethod
    def _default_incar(elements: list[str]) -> str:
        ispin = 2 if any(element in MAGNETIC_ELEMENTS for element in elements) else 1
        return "\n".join(
            [
                "SYSTEM = URSA MLIP label",
                "ENCUT = 520",
                "EDIFF = 1E-6",
                "IBRION = -1",
                "NSW = 0",
                "ISMEAR = 0",
                "SIGMA = 0.05",
                f"ISPIN = {ispin}",
                "LWAVE = .FALSE.",
                "LCHARG = .FALSE.",
            ]
        )

    def _write_qe_jobs(
        self,
        state: MLIPFineTuningState,
        settings: Mapping[str, Any],
        dft_dir: Path,
    ) -> list[dict[str, Any]]:
        _, _, _, _, _, ase_read, ase_write = self._optional_imports()
        raw_input_data = dict(settings.get("settings") or {})
        input_data_source = raw_input_data.get("input_data") or raw_input_data
        input_data = {
            key: dict(value) if isinstance(value, Mapping) else value
            for key, value in dict(input_data_source).items()
        }
        input_data.setdefault("control", {})
        input_data.setdefault("system", {})
        input_data.setdefault("electrons", {})
        input_data["control"].update(
            {
                "calculation": "scf",
                "tprnfor": True,
                "tstress": True,
                "pseudo_dir": settings.get("pseudo_dir")
                or input_data["control"].get("pseudo_dir")
                or "./pseudo",
                "disk_io": "none",
                "wf_collect": False,
            }
        )
        input_data["electrons"].setdefault("conv_thr", 1.0e-8)
        pseudos = settings.get("pseudopotentials") or {
            element: f"{element}.UPF" for element in state["elements"]
        }
        kpts = settings.get("kpts") or [2, 2, 2]
        jobs: list[dict[str, Any]] = []
        for structure_path in state["selected_structures"]:
            name = Path(structure_path).stem
            job_dir = dft_dir / name
            job_dir.mkdir(parents=True, exist_ok=True)
            input_path = job_dir / "job.in"
            ase_write(
                input_path,
                ase_read(structure_path),
                format="espresso-in",
                input_data=input_data,
                pseudopotentials=pseudos,
                kpts=tuple(kpts[:3]),
            )
            job = self._base_job(name, structure_path, job_dir)
            job.update(
                {
                    "input_path": str(input_path),
                    "output_path": str(job_dir / "job.out"),
                    "settings": {
                        "settings": input_data,
                        "pseudopotentials": pseudos,
                        "kpts": kpts,
                    },
                }
            )
            jobs.append(job)
        return jobs

    def _write_orca_jobs(
        self,
        state: MLIPFineTuningState,
        settings: Mapping[str, Any],
        dft_dir: Path,
    ) -> list[dict[str, Any]]:
        _, _, _, _, _, ase_read, _ = self._optional_imports()

        template = self._sanitize_orca_template(
            settings.get("input_template") or self._default_orca_template()
        )

        jobs: list[dict[str, Any]] = []
        for structure_path in state["selected_structures"]:
            atoms = ase_read(structure_path)
            name = Path(structure_path).stem
            job_dir = dft_dir / name
            job_dir.mkdir(parents=True, exist_ok=True)

            coords = "\n".join(
                f"{sym} {xyz[0]:.10f} {xyz[1]:.10f} {xyz[2]:.10f}"
                for sym, xyz in zip(atoms.get_chemical_symbols(), atoms.positions)
            )
            multiplicity = self._multiplicity(atoms.get_chemical_symbols())

            content = template.replace("__COORDS__", coords)
            content = re.sub(
                r"(?im)^\*\s*xyz\s+[-+]?\d+\s+\d+\s*$",
                f"* xyz 0 {multiplicity}",
                content,
            )

            input_path = job_dir / "job.inp"
            input_path.write_text(content, encoding="utf-8")

            job = self._base_job(name, structure_path, job_dir)
            job.update(
                {
                    "input_path": str(input_path),
                    "output_path": str(job_dir / "job.out"),
                    "settings": {"input_template": template},
                }
            )
            jobs.append(job)

        return jobs

    def _sanitize_orca_template(self, template: Any) -> str:
        """Make ORCA input robust against bad LLM grid keywords and pal settings."""
        text = str(template).strip()
        if "__COORDS__" not in text:
            return self._default_orca_template()

        sanitized: list[str] = []
        in_method_block = False
        has_method_block = False
        method_has_grid = False
        method_has_final_grid = False

        in_pal_block = False
        has_pal_block = False

        for line in text.splitlines():
            stripped = line.strip()
            lower = stripped.lower()

            if lower.startswith("%method"):
                in_method_block = True
                has_method_block = True
                sanitized.append(line)
                continue

            if in_method_block:
                if lower == "end":
                    if not method_has_grid:
                        sanitized.append("  Grid 5")
                    if not method_has_final_grid:
                        sanitized.append("  FinalGrid 6")
                    sanitized.append(line)
                    in_method_block = False
                    continue

                if re.match(r"(?i)^grid\s+", stripped):
                    method_has_grid = True
                if re.match(r"(?i)^finalgrid\s+", stripped):
                    method_has_final_grid = True

                sanitized.append(line)
                continue

            if lower.startswith("%pal"):
                in_pal_block = True
                has_pal_block = True
                sanitized.append(line)
                continue

            if in_pal_block:
                if lower == "end":
                    sanitized.append(f"  nprocs {self.mpi_procs}")
                    sanitized.append(line)
                    in_pal_block = False
                    continue

                # Drop any nprocs line the LLM wrote — we force our own below.
                if re.match(r"(?i)^nprocs\s+", stripped):
                    continue

                sanitized.append(line)
                continue

            if stripped.startswith("!"):
                tokens = stripped.split()
                tokens = [
                    token
                    for token in tokens
                    if not re.fullmatch(
                        r"(?i)(grid\d+|finalgrid\d+|gridx\d+|finalgridx\d+)",
                        token,
                    )
                ]
                sanitized.append(" ".join(tokens))
                continue

            sanitized.append(line)

        text = "\n".join(sanitized).strip() + "\n"

        if not has_method_block:
            method_block = "%method\n  Grid 5\n  FinalGrid 6\nend\n"
            xyz_match = re.search(r"(?im)^\*\s*xyz\s+", text)
            if xyz_match:
                text = (
                    text[: xyz_match.start()] + method_block + text[xyz_match.start() :]
                )
            else:
                text += method_block

        if not has_pal_block:
            pal_block = f"%pal\n  nprocs {self.mpi_procs}\nend\n"
            xyz_match = re.search(r"(?im)^\*\s*xyz\s+", text)
            if xyz_match:
                text = text[: xyz_match.start()] + pal_block + text[xyz_match.start() :]
            else:
                text += pal_block

        return text

    def _default_orca_template(self) -> str:
        return (
            "! r2SCAN def2-SVP RIJK def2/J TightSCF NumGrad NoUseSym EnGrad\n"
            "%method\n"
            "  Grid 4\n"
            "  FinalGrid 5\n"
            "end\n"
            "%scf\n"
            "  MaxIter 200\n"
            "end\n"
            "%pal\n"
            f"  nprocs {self.mpi_procs}\n"
            "end\n"
            "* xyz 0 1\n"
            "__COORDS__\n"
            "*\n"
        )

    """
    @staticmethod
    def _default_orca_template() -> str:
        return (
            "! r2SCAN def2-SVP RIJK def2/J TightSCF NumGrad NoUseSym EnGrad\n"
            "%method\n"
            "  Grid 4\n"
            "  FinalGrid 5\n"
            "end\n"
            "%scf\n"
            "  MaxIter 200\n"
            "end\n"
            "%pal\n"
            "  nprocs 32\n"
            "end\n"
            "* xyz 0 1\n"
            "__COORDS__\n"
            "*\n"
        )
        """

    @staticmethod
    def _multiplicity(symbols: list[str], charge: int = 0) -> int:
        electrons = (
            sum(_VALENCE_ELECTRONS.get(symbol, 0) for symbol in symbols) - charge
        )
        return 1 if electrons % 2 == 0 else 2

    def _run_dft(
        self,
        state: MLIPFineTuningState,
        config: RunnableConfig,
    ) -> MLIPFineTuningState:
        jobs = list(state.get("dft_jobs", []))
        pending = [
            (index, job)
            for index, job in enumerate(jobs)
            if job.get("status") != "done"
        ]
        mode = state.get("dft_execution_mode", "local")
        workers = 1 if mode == "local" else max(1, int(state.get("slurm_nodes", 1)))
        workers = min(workers, len(pending)) if pending else 1
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(self._run_one_dft_job, job, state): index
                for index, job in pending
            }
            for future in as_completed(futures):
                jobs[futures[future]] = future.result()
        n_done = sum(1 for job in jobs if job.get("status") == "done")
        n_failed = sum(1 for job in jobs if job.get("status") == "failed")
        updated = {
            **state,
            "dft_jobs": jobs,
            "workflow_log": self._record(
                state,
                "DFT execution finished",
                stage="run_dft",
                config=config,
                succeeded=n_done,
                failed=n_failed,
            ),
        }
        self._checkpoint_state(updated, "run_dft", config)
        return updated

    @staticmethod
    def _clean_slurm_env() -> dict[str, str]:
        import os

        drop_prefixes = ("SLURM_CPU_BIND", "SLURM_STEP", "SLURM_TASK", "SLURM_DISTRIBUTION")
        return {
            k: v for k, v in os.environ.items()
            if not k.startswith(drop_prefixes)
        }
    
    def _submit_dft_jobs(
        self,
        state: MLIPFineTuningState,
        config: RunnableConfig,
    ) -> MLIPFineTuningState:
        """Submit authored DFT scripts and checkpoint the scheduler job IDs.

        Submission and monitoring are separate graph nodes.  This makes a resumed
        agent observe existing jobs instead of accidentally submitting duplicates.
        """
        jobs = [dict(job) for job in state.get("dft_jobs", [])]
        for job in jobs:
            if job.get("status") != "pending" or job.get("slurm_job_id"):
                continue
            script = Path(job["slurm_script"])
            try:
                result = subprocess.run(
                    ["sbatch", "--parsable", script.name],
                    cwd=job["job_dir"],
                    env=self._clean_slurm_env(),      # <-- add this line
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                result = None
                message = str(exc)
            else:
                message = result.stderr.strip()
            if result is not None and result.returncode == 0:
                # --parsable may return "jobid;cluster" on federated clusters.
                job_id = result.stdout.strip().split(";", 1)[0]
                if job_id.isdigit():
                    job["slurm_job_id"] = job_id
                    job["status"] = "submitted"
                    job["submitted_at"] = time.time()
                    continue
                message = f"Unrecognized sbatch response: {result.stdout.strip()}"
            job["returncode"] = result.returncode if result is not None else -1
            job["status"] = "failed"
            job["stderr"] = f"Slurm submission failed: {message}"[-12000:]
            job.setdefault("attempts", []).append(
                {"returncode": job["returncode"], "stderr_tail": job["stderr"]}
            )

        updated = {
            **state,
            "dft_jobs": jobs,
            "workflow_log": self._record(
                state,
                "DFT jobs submitted to Slurm",
                stage="submit_dft",
                config=config,
                submitted=sum(job.get("status") == "submitted" for job in jobs),
                failed=sum(job.get("status") == "failed" for job in jobs),
            ),
        }
        self._checkpoint_state(updated, "submit_dft", config)
        return updated

    @staticmethod
    def _slurm_terminal_state(state: str) -> bool:
        return state.split("+", 1)[0] in {
            "BOOT_FAIL",
            "CANCELLED",
            "COMPLETED",
            "DEADLINE",
            "FAILED",
            "NODE_FAIL",
            "OUT_OF_MEMORY",
            "PREEMPTED",
            "REVOKED",
            "TIMEOUT",
        }

    def _query_slurm_job(self, job_id: str) -> tuple[str, int | None, str]:
        """Return scheduler state, exit code, and diagnostic text for one job."""
        try:
            result = subprocess.run(
                ["sacct", "-X", "-j", job_id, "-n", "-P", "-o", "State,ExitCode"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return "UNKNOWN", None, str(exc)
        rows = [row for row in result.stdout.splitlines() if row.strip()]
        if rows:
            fields = rows[0].split("|")
            scheduler_state = fields[0].strip().upper()
            exit_code = None
            if len(fields) > 1 and fields[1].split(":", 1)[0].isdigit():
                exit_code = int(fields[1].split(":", 1)[0])
            return scheduler_state, exit_code, result.stderr.strip()
        # Accounting can lag behind squeue immediately after submission.
        queue = subprocess.run(
            ["squeue", "-h", "-j", job_id, "-o", "%T"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        queue_state = queue.stdout.strip().splitlines()
        return (
            queue_state[0].upper() if queue_state else "UNKNOWN",
            None,
            queue.stderr.strip(),
        )

    def _monitor_dft_jobs(
        self,
        state: MLIPFineTuningState,
        config: RunnableConfig,
    ) -> MLIPFineTuningState:
        """Reason over Slurm state until every submitted calculation terminates."""
        jobs = [dict(job) for job in state.get("dft_jobs", [])]
        deadline = time.monotonic() + self.dft_timeout_seconds
        poll_seconds = max(1, int(state.get("slurm_poll_interval_seconds", 30)))
        while any(job.get("status") == "submitted" for job in jobs):
            for job in jobs:
                if job.get("status") != "submitted":
                    continue
                scheduler_state, exit_code, diagnostic = self._query_slurm_job(
                    str(job["slurm_job_id"])
                )
                job["slurm_state"] = scheduler_state
                if self._slurm_terminal_state(scheduler_state):
                    self._finalize_slurm_job(
                        job, state, scheduler_state, exit_code, diagnostic
                    )
            if not any(job.get("status") == "submitted" for job in jobs):
                break
            if time.monotonic() >= deadline:
                for job in jobs:
                    if job.get("status") == "submitted":
                        job["status"] = "failed"
                        job["returncode"] = -1
                        job["stderr"] = (
                            "Agent timed out while monitoring this Slurm job"
                        )
                break
            time.sleep(poll_seconds)

        updated = {
            **state,
            "dft_jobs": jobs,
            "workflow_log": self._record(
                state,
                "Slurm DFT jobs reached terminal states",
                stage="monitor_dft",
                config=config,
                succeeded=sum(job.get("status") == "done" for job in jobs),
                failed=sum(job.get("status") == "failed" for job in jobs),
            ),
        }
        self._checkpoint_state(updated, "monitor_dft", config)
        return updated

    def _finalize_slurm_job(
        self,
        job: dict[str, Any],
        state: MLIPFineTuningState,
        scheduler_state: str,
        exit_code: int | None,
        diagnostic: str,
    ) -> None:
        job_dir = Path(job["job_dir"])
        job_id = str(job["slurm_job_id"])
        stdout_path = job_dir / f"slurm-{job_id}.stdout.log"
        stderr_path = job_dir / f"slurm-{job_id}.stderr.log"
        stdout = (
            stdout_path.read_text(encoding="utf-8", errors="ignore")
            if stdout_path.exists()
            else ""
        )
        stderr = (
            stderr_path.read_text(encoding="utf-8", errors="ignore")
            if stderr_path.exists()
            else diagnostic
        )
        if state["dft_engine"] in {"qe", "orca"} and Path(job["output_path"]).exists():
            stdout = Path(job["output_path"]).read_text(
                encoding="utf-8", errors="ignore"
            )
        returncode = (
            exit_code
            if exit_code is not None
            else (0 if scheduler_state.startswith("COMPLETED") else 1)
        )
        job["returncode"] = returncode
        job["stdout"] = stdout[-12000:]
        job["stderr"] = stderr[-12000:]
        job["status"] = (
            "done"
            if scheduler_state.startswith("COMPLETED") and returncode == 0
            else "failed"
        )
        job.setdefault("attempts", []).append(
            {
                "slurm_job_id": job_id,
                "slurm_state": scheduler_state,
                "returncode": returncode,
                "stdout_tail": job["stdout"],
                "stderr_tail": job["stderr"],
            }
        )

    def _run_one_dft_job(
        self,
        job: dict[str, Any],
        state: MLIPFineTuningState,
    ) -> dict[str, Any]:
        engine = state["dft_engine"]
        executable = state.get("dft_executable") or self.dft_cmd_map[engine]
        job_dir = job["job_dir"]

        if job.get("slurm_script"):
            script_name = Path(job["slurm_script"]).name
            if job.get("execution_mode") == "submit":
                command = ["sbatch", "--wait", "--parsable", script_name]
            else:
                command = ["bash", script_name]
        elif engine == "gpaw":
            command = [
                executable,
                "-P",
                str(self.mpi_procs),
                "python",
                Path(job["input_path"]).name,
            ]
        elif engine == "vasp":
            command = [executable]
        elif engine == "qe":
            command = [
                "mpirun",
                "-np",
                str(self.mpi_procs),
                executable,
                "-in",
                Path(job["input_path"]).name,
            ]
        elif engine == "orca":
            command = [executable, Path(job["input_path"]).name]
        else:
            command = [executable, Path(job["input_path"]).name]

        if job.get("slurm_script"):
            stdout_path = Path(job_dir) / "slurm_submission.stdout.log"
        elif engine in {"qe", "orca"}:
            stdout_path = Path(job["output_path"])
            if not stdout_path.is_absolute():
                stdout_path = Path(job_dir) / stdout_path.name
        else:
            stdout_path = Path(job_dir) / "stdout.log"

        stderr_path = Path(job_dir) / "stderr.log"

        try:
            with (
                stdout_path.open("w", encoding="utf-8") as stdout,
                stderr_path.open("w", encoding="utf-8") as stderr,
            ):
                result = subprocess.run(
                    command,
                    cwd=job_dir,
                    stdout=stdout,
                    stderr=stderr,
                    text=True,
                    timeout=self.dft_timeout_seconds,
                    check=False,
                )
            returncode = result.returncode
        except (OSError, subprocess.SubprocessError) as exc:
            stderr_path.write_text(f"[driver] {exc}\n", encoding="utf-8")
            returncode = -1

        stdout_text = stdout_path.read_text(encoding="utf-8", errors="ignore")
        stderr_text = stderr_path.read_text(encoding="utf-8", errors="ignore")
        if job.get("slurm_script") and engine in {"qe", "orca"}:
            engine_output = Path(job["output_path"])
            if engine_output.exists():
                stdout_text = engine_output.read_text(encoding="utf-8", errors="ignore")

        if engine == "orca" and (
            "ORCA finished by error termination" in stdout_text
            or "ORCA finished by error termination" in stderr_text
            or "aborting the run" in stdout_text
            or "aborting the run" in stderr_text
        ):
            returncode = returncode if returncode != 0 else 1

        job["returncode"] = returncode
        job["stdout"] = stdout_text[-12000:]
        job["stderr"] = stderr_text[-12000:]
        job["status"] = "done" if returncode == 0 else "failed"
        job.setdefault("attempts", []).append(
            {
                "returncode": returncode,
                "stdout_tail": job["stdout"],
                "stderr_tail": job["stderr"],
            }
        )

        return job

    def _route_dft(self, state: MLIPFineTuningState) -> str:
        failed = [
            job for job in state.get("dft_jobs", []) if job.get("status") == "failed"
        ]
        if not failed:
            return "success"
        if state.get("dft_fix_attempts", 0) < self.max_dft_fix_attempts:
            if any(self._is_slurm_failure(job) for job in failed):
                return "repair_slurm"
            return "repair"
        return "continue_with_successes"

    @staticmethod
    def _is_slurm_failure(job: Mapping[str, Any]) -> bool:
        scheduler_state = str(job.get("slurm_state") or "").split("+", 1)[0]
        return bool(
            scheduler_state
            and scheduler_state != "COMPLETED"
            or "Slurm submission failed" in str(job.get("stderr", ""))
        )

    def _repair_slurm(
        self,
        state: MLIPFineTuningState,
        config: RunnableConfig,
    ) -> MLIPFineTuningState:
        """Use scheduler-specific reasoning before re-authoring launch scripts."""
        failed = [
            job
            for job in state.get("dft_jobs", [])
            if job.get("status") == "failed" and self._is_slurm_failure(job)
        ]
        history = "\n\n".join(
            f"Job {job['name']}\n"
            f"Script:\n{Path(job['slurm_script']).read_text(encoding='utf-8')}\n"
            f"Slurm job ID: {job.get('slurm_job_id')}\n"
            f"Slurm state: {job.get('slurm_state')}\n"
            f"STDOUT:\n{job.get('stdout', '')[-3000:]}\n"
            f"STDERR:\n{job.get('stderr', '')[-3000:]}"
            for job in failed[:3]
        )
        repaired = self._safe_json_loads(
            self.slurm_repair_chain.invoke(
                {
                    "resources": json.dumps(
                        {
                            "partition": state.get("slurm_partition"),
                            "account": state.get("slurm_account"),
                            "time": state.get("slurm_time"),
                            "nodes": state.get("slurm_nodes"),
                            "processes_per_job": state.get("dft_processes_per_job"),
                        },
                        indent=2,
                    ),
                    "history": history,
                }
            )
        )
        updated_state: MLIPFineTuningState = {
            **state,
            "slurm_repair_guidance": str(repaired.get("guidance", "")),
        }
        updates = repaired.get("slurm_updates", {})
        if isinstance(updates, Mapping):
            proposed_time = updates.get("time")
            if proposed_time and _SLURM_TIME.fullmatch(str(proposed_time)):
                updated_state["slurm_time"] = str(proposed_time)
            for proposed_key, state_key in (
                ("nodes", "slurm_nodes"),
                ("processes_per_job", "dft_processes_per_job"),
            ):
                proposed = updates.get(proposed_key)
                if isinstance(proposed, int) and proposed > 0:
                    updated_state[state_key] = proposed

        jobs = [dict(job) for job in state.get("dft_jobs", [])]
        resubmit = bool(repaired.get("resubmit", True))
        failed_names = {job["name"] for job in failed}
        for job in jobs:
            if job["name"] not in failed_names:
                continue
            for key in ("slurm_job_id", "slurm_state", "submitted_at"):
                job.pop(key, None)
            job["status"] = "pending" if resubmit else "failed"
            job["returncode"] = None if resubmit else job.get("returncode")

        failure_log = [
            *state.get("dft_failure_log", []),
            {
                "attempt": state.get("dft_fix_attempts", 0) + 1,
                "type": "slurm",
                "diagnosis": repaired.get("diagnosis", ""),
                "failed_jobs": sorted(failed_names),
            },
        ]
        updated = {
            **updated_state,
            "dft_jobs": jobs,
            "dft_fix_attempts": state.get("dft_fix_attempts", 0) + 1,
            "dft_failure_log": failure_log,
            "workflow_log": self._record(
                state,
                "Slurm failure diagnosed; scripts queued for re-authoring",
                stage="repair_slurm",
                config=config,
                diagnosis=repaired.get("diagnosis", ""),
                resubmit=resubmit,
            ),
        }
        self._checkpoint_state(updated, "repair_slurm", config)
        return updated

    def _repair_dft(
        self,
        state: MLIPFineTuningState,
        config: RunnableConfig,
    ) -> MLIPFineTuningState:
        failed = [job for job in state["dft_jobs"] if job.get("status") == "failed"]
        history = "\n\n".join(
            f"Job {job['name']} returncode={job.get('returncode')} "
            f"slurm_job_id={job.get('slurm_job_id')} "
            f"slurm_state={job.get('slurm_state')}\n"
            f"STDOUT:\n{job.get('stdout', '')[-3000:]}\n"
            f"STDERR:\n{job.get('stderr', '')[-3000:]}"
            for job in failed[:3]
        )
        repaired = self._safe_json_loads(
            self.dft_repair_chain.invoke(
                {
                    "dft_engine": state["dft_engine"],
                    "material_description": state["material_description"],
                    "history": history,
                }
            )
        )
        failure_log = [
            *state.get("dft_failure_log", []),
            {
                "attempt": state.get("dft_fix_attempts", 0) + 1,
                "diagnosis": repaired.get("diagnosis", ""),
                "failed_jobs": [job["name"] for job in failed],
            },
        ]
        repaired_state: MLIPFineTuningState = {**state}
        jobs = [
            job
            for job in state["dft_jobs"]
            if not (
                repaired.get("discard_failed_geometry")
                and job.get("status") == "failed"
            )
        ]
        if not repaired.get("discard_failed_geometry"):
            dft_dir = Path(state["dft_input_dir"])
            repaired_jobs = self._materialize_dft_jobs(
                {
                    **repaired_state,
                    "selected_structures": [job["structure_path"] for job in failed],
                },
                repaired,
                dft_dir,
            )
            by_name = {job["name"]: job for job in repaired_jobs}
            jobs = [
                by_name.get(job["name"], job) if job.get("status") == "failed" else job
                for job in jobs
            ]
        updated = {
            **repaired_state,
            "dft_jobs": jobs,
            "dft_fix_attempts": state.get("dft_fix_attempts", 0) + 1,
            "dft_failure_log": failure_log,
            "workflow_log": self._record(
                state,
                "DFT repair attempted",
                stage="repair_dft",
                config=config,
                diagnosis=repaired.get("diagnosis", ""),
            ),
        }
        self._checkpoint_state(updated, "repair_dft", config)
        return updated

    def _build_dataset(
        self,
        state: MLIPFineTuningState,
        config: RunnableConfig,
    ) -> MLIPFineTuningState:
        _, _, _, _, _, ase_read, ase_write = self._optional_imports()
        dataset_dir = self._stage_dir("dataset")
        existing = []
        if state.get("dataset_path") and Path(state["dataset_path"]).exists():
            existing = list(ase_read(state["dataset_path"], index=":"))
        labeled = list(existing)
        failed_jobs = []
        for job in state.get("dft_jobs", []):
            if job.get("status") == "failed":
                failed_jobs.append(job)
                continue
            if job.get("status") != "done":
                continue
            atoms = self._parse_completed_label(job, state["dft_engine"])
            if atoms is not None:
                atoms.info["ursa_dft_engine"] = state["dft_engine"]
                atoms.info["ursa_source_job"] = job["name"]
                labeled.append(atoms)

        # Log why DFT calculations failed
        warnings = list(state.get("warnings", []))
        if failed_jobs:
            failure_reasons = self._analyze_dft_failures(failed_jobs, state)
            failure_msg = (
                f"DFT calculation failures: {len(failed_jobs)}/{len(state.get('dft_jobs', []))} jobs failed. "
                f"Common reasons: {', '.join(failure_reasons)}. "
                f"Proceeding with {len(labeled)} successful structures."
            )
            warnings.append(failure_msg)
            LOGGER.warning(failure_msg)

        dataset_path = dataset_dir / "labeled_dataset.extxyz"
        if labeled:
            ase_write(dataset_path, labeled)
        summary = self._dataset_summary(labeled)
        updated = {
            **state,
            "dataset_path": str(dataset_path),
            "n_labeled": len(labeled),
            "dataset_summary": summary,
            "warnings": warnings,
            "workflow_log": self._record(
                state,
                "Training dataset built",
                stage="build_dataset",
                config=config,
                n_labeled=len(labeled),
                n_failed=len(failed_jobs),
            ),
        }
        self._checkpoint_state(updated, "build_dataset", config)
        return updated

    def _analyze_dft_failures(
        self,
        failed_jobs: list[dict[str, Any]],
        state: MLIPFineTuningState,
    ) -> list[str]:
        """Analyze failed DFT jobs to identify common failure patterns."""
        failure_patterns = {
            "SCF convergence": 0,
            "timeout": 0,
            "memory": 0,
            "geometry": 0,
            "slurm": 0,
            "other": 0,
        }

        for job in failed_jobs:
            stderr = str(job.get("stderr", "")).lower()
            stdout = str(job.get("stdout", "")).lower()
            combined = stderr + stdout

            if any(
                keyword in combined
                for keyword in ["scf", "convergence", "not converged", "diag"]
            ):
                failure_patterns["SCF convergence"] += 1
            elif any(
                keyword in combined
                for keyword in ["timeout", "time limit", "walltime"]
            ):
                failure_patterns["timeout"] += 1
            elif any(
                keyword in combined for keyword in ["memory", "oom", "out of memory"]
            ):
                failure_patterns["memory"] += 1
            elif any(
                keyword in combined
                for keyword in ["geometry", "forces too large", "bad structure"]
            ):
                failure_patterns["geometry"] += 1
            elif self._is_slurm_failure(job):
                failure_patterns["slurm"] += 1
            else:
                failure_patterns["other"] += 1

        # Return top 3 failure reasons
        sorted_patterns = sorted(
            failure_patterns.items(), key=lambda x: x[1], reverse=True
        )
        return [f"{reason} ({count})" for reason, count in sorted_patterns if count > 0][
            :3
        ]

    def _parse_completed_label(
        self,
        job: Mapping[str, Any],
        engine: DFTBackend,
    ) -> Any | None:
        _, _, _, _, _, ase_read, _ = self._optional_imports()
        try:
            if engine == "gpaw":
                return ase_read(job["output_path"])
            if engine == "vasp":
                return ase_read(Path(job["job_dir"]) / "vasprun.xml")
            if engine == "qe":
                return self._parse_qe_label(job)
            return self._parse_orca_label(job)
        except (OSError, TypeError, ValueError, RuntimeError) as exc:
            LOGGER.warning("Failed to parse label for %s: %s", job.get("name"), exc)
            return None

    def _parse_qe_label(self, job: Mapping[str, Any]) -> Any | None:
        np, _, _, _, _, ase_read, _ = self._optional_imports()
        atoms = ase_read(job["structure_path"])
        text = self._qe_output_text(job)
        if not text:
            LOGGER.warning("QE output missing for %s", job.get("name"))
            return None

        energy = self._parse_qe_energy_ev(text)
        forces = self._parse_qe_forces_ev_per_angstrom(text, len(atoms))
        stress = self._parse_qe_stress_ev_per_angstrom3(text, np)

        if energy is None or forces is None:
            LOGGER.warning(
                "Incomplete QE label for %s: energy=%s forces=%s/%d",
                job.get("name"),
                energy is not None,
                0 if forces is None else len(forces),
                len(atoms),
            )
            return None

        atoms.info["energy"] = energy
        atoms.arrays["forces"] = np.array(forces, dtype=float)
        if stress is not None:
            atoms.info["stress"] = stress
        return atoms

    @staticmethod
    def _qe_output_text(job: Mapping[str, Any]) -> str:
        candidates = []
        output_path = job.get("output_path")
        if output_path:
            candidates.append(Path(str(output_path)))

        job_dir = job.get("job_dir")
        if job_dir:
            candidates.extend(
                [
                    Path(str(job_dir)) / "stdout.log",
                    Path(str(job_dir)) / "job.out",
                ]
            )

        for path in candidates:
            if path.exists():
                return path.read_text(encoding="utf-8", errors="ignore")

        return str(job.get("stdout") or "")

    @staticmethod
    def _parse_qe_energy_ev(text: str) -> float | None:
        ry_to_ev = 13.605693122994
        matches = re.findall(
            r"!\s+total energy\s+=\s+([-+]?\d+(?:\.\d*)?(?:[Ee][-+]?\d+)?)\s+Ry",
            text,
        )
        if not matches:
            matches = re.findall(
                r"total energy\s+=\s+([-+]?\d+(?:\.\d*)?(?:[Ee][-+]?\d+)?)\s+Ry",
                text,
            )
        return float(matches[-1]) * ry_to_ev if matches else None

    @staticmethod
    def _parse_qe_forces_ev_per_angstrom(
        text: str,
        natoms: int,
    ) -> list[list[float]] | None:
        ry_to_ev = 13.605693122994
        bohr_to_angstrom = 0.529177210903
        force_factor = ry_to_ev / bohr_to_angstrom
        force_pattern = re.compile(
            r"atom\s+\d+\s+type\s+\d+\s+force\s+=\s+"
            r"([-+]?\d+(?:\.\d*)?(?:[Ee][-+]?\d+)?)\s+"
            r"([-+]?\d+(?:\.\d*)?(?:[Ee][-+]?\d+)?)\s+"
            r"([-+]?\d+(?:\.\d*)?(?:[Ee][-+]?\d+)?)"
        )

        force_blocks: list[list[list[float]]] = []
        current: list[list[float]] = []
        in_force_block = False
        for line in text.splitlines():
            if "Forces acting on atoms" in line:
                current = []
                in_force_block = True
                continue

            if not in_force_block:
                continue

            match = force_pattern.search(line)
            if match is None:
                if current and line.strip().startswith("Total force"):
                    force_blocks.append(current)
                    current = []
                    in_force_block = False
                continue

            current.append([float(value) * force_factor for value in match.groups()])
            if len(current) == natoms:
                force_blocks.append(current)
                current = []
                in_force_block = False

        valid_blocks = [block for block in force_blocks if len(block) == natoms]
        return valid_blocks[-1] if valid_blocks else None

    @staticmethod
    def _parse_qe_stress_ev_per_angstrom3(text: str, np: Any) -> Any | None:
        ry_to_ev = 13.605693122994
        bohr_to_angstrom = 0.529177210903
        stress_factor = ry_to_ev / bohr_to_angstrom**3
        lines = text.splitlines()
        stress_blocks: list[Any] = []

        for index, line in enumerate(lines):
            if "total   stress" not in line or "Ry/bohr**3" not in line:
                continue

            rows: list[list[float]] = []
            for candidate in lines[index + 1 : index + 4]:
                fields = candidate.split()
                if len(fields) < 3:
                    break
                try:
                    rows.append([float(fields[0]), float(fields[1]), float(fields[2])])
                except ValueError:
                    break

            if len(rows) == 3:
                stress_blocks.append(np.array(rows, dtype=float) * stress_factor)

        return stress_blocks[-1] if stress_blocks else None

    def _parse_orca_label(self, job: Mapping[str, Any]) -> Any | None:
        np, _, _, _, _, ase_read, _ = self._optional_imports()
        atoms = ase_read(job["structure_path"])

        hartree = 27.211386245988
        bohr = 0.529177210903

        output_path = Path(job["output_path"])
        if not output_path.exists():
            fallback = Path(job["job_dir"]) / "stdout.log"
            if fallback.exists():
                output_path = fallback
            else:
                LOGGER.warning("ORCA output missing for %s", job.get("name"))
                return None

        text = output_path.read_text(encoding="utf-8", errors="ignore")

        energy = None
        for line in text.splitlines():
            if "FINAL SINGLE POINT ENERGY" in line:
                energy = float(line.split()[-1]) * hartree

        gradients = self._parse_orca_gradients_from_output(text, len(atoms))

        if energy is None or gradients is None:
            LOGGER.warning(
                "Incomplete ORCA label for %s: energy=%s gradients=%s/%d",
                job.get("name"),
                energy is not None,
                0 if gradients is None else len(gradients),
                len(atoms),
            )
            return None

        atoms.info["energy"] = energy
        atoms.arrays["forces"] = -np.array(gradients) * (hartree / bohr)
        return atoms

    @staticmethod
    def _parse_orca_gradients_from_output(
        text: str,
        natoms: int,
    ) -> list[list[float]] | None:
        lines = text.splitlines()

        markers = (
            "The current gradient in Eh/bohr",
            "CARTESIAN GRADIENT",
        )

        for index, line in enumerate(lines):
            if not any(marker.lower() in line.lower() for marker in markers):
                continue

            rows: list[list[float]] = []
            for candidate in lines[index + 1 :]:
                if len(rows) == natoms:
                    return rows

                stripped = candidate.strip()
                if not stripped or stripped.startswith("-"):
                    continue

                fields = stripped.replace(":", " ").split()
                floats: list[float] = []
                for field in fields:
                    try:
                        floats.append(float(field))
                    except ValueError:
                        continue

                if len(floats) >= 3:
                    rows.append(floats[-3:])

            if len(rows) == natoms:
                return rows

        return None

    def _dataset_summary(self, atoms_list: list[Any]) -> dict[str, Any]:
        np, _, _, _, _, _, _ = self._optional_imports()
        if not atoms_list:
            return {"n_structures": 0}
        energies = np.array(
            [
                float(atoms.info["energy"]) / max(len(atoms), 1)
                for atoms in atoms_list
                if "energy" in atoms.info
            ]
        )
        force_norms = []
        for atoms in atoms_list:
            forces = atoms.arrays.get("forces")
            if forces is not None:
                force_norms.extend(np.linalg.norm(forces, axis=1).tolist())
        force_norms_arr = np.array(force_norms) if force_norms else np.array([])
        return {
            "n_structures": len(atoms_list),
            "n_atoms_min": min(len(atoms) for atoms in atoms_list),
            "n_atoms_max": max(len(atoms) for atoms in atoms_list),
            "energy_ev_per_atom_min": float(np.min(energies))
            if energies.size
            else None,
            "energy_ev_per_atom_max": float(np.max(energies))
            if energies.size
            else None,
            "force_norm_ev_per_a_mean": (
                float(np.mean(force_norms_arr)) if force_norms_arr.size else None
            ),
            "force_norm_ev_per_a_max": (
                float(np.max(force_norms_arr)) if force_norms_arr.size else None
            ),
        }

    def _route_dataset(self, state: MLIPFineTuningState) -> str:
        return (
            "enough"
            if state.get("n_labeled", 0) >= state.get("n_target_structures", 0)
            else "insufficient"
        )

    def _split_dataset(
        self,
        state: MLIPFineTuningState,
        config: RunnableConfig,
    ) -> MLIPFineTuningState:
        _, _, _, _, _, ase_read, ase_write = self._optional_imports()
        atoms_list = list(ase_read(state["dataset_path"], index=":"))
        indices = list(range(len(atoms_list)))
        self.random.shuffle(indices)
        n_total = len(indices)
        n_test = max(1, math.floor(0.15 * n_total))
        n_val = max(1, math.floor(0.15 * n_total))
        test_idx = set(indices[:n_test])
        val_idx = set(indices[n_test : n_test + n_val])
        train = [
            atoms
            for index, atoms in enumerate(atoms_list)
            if index not in test_idx and index not in val_idx
        ]
        val = [atoms for index, atoms in enumerate(atoms_list) if index in val_idx]
        test = [atoms for index, atoms in enumerate(atoms_list) if index in test_idx]
        dataset_dir = self._stage_dir("dataset")
        train_path = dataset_dir / "train.extxyz"
        val_path = dataset_dir / "val.extxyz"
        test_path = dataset_dir / "test.extxyz"
        ase_write(train_path, train)
        ase_write(val_path, val)
        ase_write(test_path, test)
        split_summary = {
            "train": len(train),
            "val": len(val),
            "test": len(test),
        }
        updated = {
            **state,
            "train_path": str(train_path),
            "val_path": str(val_path),
            "test_path": str(test_path),
            "split_summary": split_summary,
            "workflow_log": self._record(
                state,
                "Dataset split written",
                stage="split_dataset",
                config=config,
                **split_summary,
            ),
        }
        self._checkpoint_state(updated, "split_dataset", config)
        return updated

    def _prepare_and_run_training(
        self,
        state: MLIPFineTuningState,
        config: RunnableConfig,
    ) -> MLIPFineTuningState:
        _, _, _, _, _, ase_read, _ = self._optional_imports()
        n_train = len(list(ase_read(state["train_path"], index=":")))
        raw = self.training_config_chain.invoke(
            {
                "foundation_mlip": state["foundation_mlip"],
                "material_description": state["material_description"],
                "is_periodic": state["is_periodic"],
                "elements": state["elements"],
                "train_path": str(Path(state["train_path"]).resolve()),
                "val_path": str(Path(state["val_path"]).resolve()),
                "n_train": n_train,
                "device": self.device,
            }
        )
        config_payload = self._safe_json_loads(raw)
        run_dir = self._stage_dir("training")
        config_path = run_dir / "mace_finetune.yaml"
        config_yaml = self._sanitize_mace_training_config(
            config_payload["config_yaml"],
            state["foundation_mlip"],
            state,
        )
        config_path.write_text(config_yaml, encoding="utf-8")
        returncode, log_tail, model_path = self._run_training_command(
            config_path,
            run_dir,
        )
        updated = {
            **state,
            "training_config_path": str(config_path),
            "training_run_dir": str(run_dir),
            "training_returncode": returncode,
            "training_log_tail": log_tail,
            "training_fix_attempts": state.get("training_fix_attempts", 0),
            "finetuned_model_path": model_path or "",
            "workflow_log": self._record(
                state,
                "MLIP training finished",
                stage="train_mlip",
                config=config,
                returncode=returncode,
                model_path=model_path or "",
            ),
        }
        self._checkpoint_state(updated, "train_mlip", config)
        return updated

    def _run_training_command(
        self,
        config_path: Path,
        run_dir: Path,
    ) -> tuple[int, str, str | None]:
        log_path = run_dir / "train.log"
        try:
            with log_path.open("w", encoding="utf-8") as log_file:
                result = subprocess.run(
                    ["mace_run_train", f"--config={config_path.name}"],
                    cwd=run_dir,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=self.training_timeout_seconds,
                    check=False,
                )
            returncode = result.returncode
        except (OSError, subprocess.SubprocessError) as exc:
            log_path.write_text(f"[driver] {exc}\n", encoding="utf-8")
            returncode = -1
        log_tail = log_path.read_text(encoding="utf-8", errors="ignore")[-12000:]
        candidates = sorted(
            glob.glob(str(run_dir / "*best*.model"))
            + glob.glob(str(run_dir / "*.model"))
            + glob.glob(str(run_dir / "models" / "*best*.model"))
            + glob.glob(str(run_dir / "models" / "*.model"))
            + glob.glob(str(run_dir / "checkpoints" / "*.model"))
        )
        return returncode, log_tail, candidates[-1] if candidates else None

    def _route_training(self, state: MLIPFineTuningState) -> str:
        if state.get("training_returncode") == 0 and state.get("finetuned_model_path"):
            return "success"
        if state.get("training_fix_attempts", 0) < self.max_training_fix_attempts:
            return "repair"
        return "failed"

    def _repair_training(
        self,
        state: MLIPFineTuningState,
        config: RunnableConfig,
    ) -> MLIPFineTuningState:
        config_path = Path(state["training_config_path"])
        current_config = config_path.read_text(encoding="utf-8")
        repaired = self._safe_json_loads(
            self.training_repair_chain.invoke(
                {
                    "config_yaml": current_config,
                    "log_tail": state.get("training_log_tail", ""),
                }
            )
        )
        repaired_yaml = self._sanitize_mace_training_config(
            repaired["config_yaml"],
            state["foundation_mlip"],
            state,
        )
        config_path.write_text(repaired_yaml, encoding="utf-8")
        returncode, log_tail, model_path = self._run_training_command(
            config_path,
            Path(state["training_run_dir"]),
        )
        updated = {
            **state,
            "training_returncode": returncode,
            "training_log_tail": log_tail,
            "training_fix_attempts": state.get("training_fix_attempts", 0) + 1,
            "finetuned_model_path": model_path or "",
            "workflow_log": self._record(
                state,
                "MLIP training repair attempted",
                stage="repair_training",
                config=config,
                diagnosis=repaired.get("diagnosis", ""),
                returncode=returncode,
            ),
        }
        self._checkpoint_state(updated, "repair_training", config)
        return updated

    def _export_model(
        self,
        state: MLIPFineTuningState,
        config: RunnableConfig,
    ) -> MLIPFineTuningState:
        model_path = state.get("finetuned_model_path", "")
        lammps_model = ""
        if model_path and Path(model_path).exists():
            try:
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "mace.cli.create_lammps_model",
                        model_path,
                    ],
                    cwd=Path(model_path).parent,
                    capture_output=True,
                    text=True,
                    timeout=600,
                    check=False,
                )
                compiled = sorted(Path(model_path).parent.glob("*compiled*.model"))
                lammps_model = str(compiled[-1]) if compiled else ""
            except (OSError, subprocess.SubprocessError) as exc:
                LOGGER.warning("MACE LAMMPS export failed: %s", exc)
        updated = {
            **state,
            "lammps_model_path": lammps_model,
            "workflow_log": self._record(
                state,
                "MLIP model export finished",
                stage="export_model",
                config=config,
                lammps_model_path=lammps_model,
            ),
        }
        self._checkpoint_state(updated, "export_model", config)
        return updated

    def _evaluate_model(
        self,
        state: MLIPFineTuningState,
        config: RunnableConfig,
    ) -> MLIPFineTuningState:
        metrics: dict[str, Any]
        try:
            metrics = self._evaluate_mace(state)
        except (
            ImportError,
            OSError,
            TypeError,
            ValueError,
            RuntimeError,
        ) as exc:
            metrics = {"error": str(exc)}
            LOGGER.warning("Evaluation failed: %s", exc)
        artifacts = dict(state.get("artifacts", {}))
        self._write_metric_plots(state, metrics, artifacts)
        updated = {
            **state,
            "evaluation_metrics": metrics,
            "artifacts": artifacts,
            "workflow_log": self._record(
                state,
                "Model evaluation finished",
                stage="evaluate",
                config=config,
                metrics=metrics,
            ),
        }
        self._checkpoint_state(updated, "evaluate", config)
        return updated

    def _evaluate_mace(self, state: MLIPFineTuningState) -> dict[str, Any]:
        np, _, _, _, _, ase_read, _ = self._optional_imports()
        from mace.calculators import MACECalculator

        calc = MACECalculator(
            model_paths=state["finetuned_model_path"],
            device=self.device,
        )
        foundation_calc = None
        try:
            foundation_calc = MACECalculator(
                model_paths=state["foundation_mlip"],
                device=self.device,
            )
        except (ImportError, OSError, TypeError, ValueError, RuntimeError):
            foundation_calc = None

        test_atoms = list(ase_read(state["test_path"], index=":"))[
            : self.max_structures_for_evaluation
        ]
        tuned_energy_err: list[float] = []
        tuned_force_err: list[Any] = []
        foundation_energy_err: list[float] = []
        foundation_force_err: list[Any] = []
        parity_rows: list[dict[str, float]] = []

        for atoms in test_atoms:
            try:
                ref_energy = atoms.get_potential_energy()
                ref_forces = atoms.get_forces()
            except (KeyError, RuntimeError):
                continue
            tuned = atoms.copy()
            tuned.calc = calc
            pred_energy = tuned.get_potential_energy()
            pred_forces = tuned.get_forces()
            tuned_energy_err.append((pred_energy - ref_energy) / len(atoms))
            tuned_force_err.append((pred_forces - ref_forces).reshape(-1))
            parity_rows.append(
                {
                    "reference_energy": float(ref_energy / len(atoms)),
                    "tuned_energy": float(pred_energy / len(atoms)),
                }
            )
            if foundation_calc is not None:
                foundation = atoms.copy()
                foundation.calc = foundation_calc
                base_energy = foundation.get_potential_energy()
                base_forces = foundation.get_forces()
                foundation_energy_err.append((base_energy - ref_energy) / len(atoms))
                foundation_force_err.append((base_forces - ref_forces).reshape(-1))

        if not tuned_energy_err:
            raise ValueError(
                "No test structures contained readable reference energies and forces."
            )

        tuned_force = (
            np.concatenate(tuned_force_err) if tuned_force_err else np.array([np.nan])
        )
        tuned_energy = (
            np.array(tuned_energy_err) if tuned_energy_err else np.array([np.nan])
        )
        metrics = {
            "n_test_structures": len(test_atoms),
            "n_evaluated": len(tuned_energy_err),
            "energy_mae_ev_per_atom": float(np.mean(np.abs(tuned_energy))),
            "energy_rmse_ev_per_atom": float(np.sqrt(np.mean(tuned_energy**2))),
            "force_mae_ev_per_a": float(np.mean(np.abs(tuned_force))),
            "force_rmse_ev_per_a": float(np.sqrt(np.mean(tuned_force**2))),
            "parity_rows": parity_rows,
        }
        if foundation_energy_err:
            base_energy = np.array(foundation_energy_err)
            base_force = np.concatenate(foundation_force_err)
            metrics.update(
                {
                    "foundation_energy_rmse_ev_per_atom": float(
                        np.sqrt(np.mean(base_energy**2))
                    ),
                    "foundation_force_rmse_ev_per_a": float(
                        np.sqrt(np.mean(base_force**2))
                    ),
                }
            )
        return metrics

    def _parse_training_log(self, log_path: Path) -> dict[str, list[float]]:
        """Parse MACE training log to extract metrics vs. epoch/step."""
        metrics = {
            "epoch": [],
            "train_loss": [],
            "val_loss": [],
            "train_energy_rmse": [],
            "val_energy_rmse": [],
            "train_force_rmse": [],
            "val_force_rmse": [],
        }

        if not log_path.exists():
            return metrics

        try:
            log_text = log_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return metrics

        # Parse MACE log format - looking for lines like:
        # Epoch 10: loss=1.234, train_rmse_e=0.012, val_rmse_e=0.015, train_rmse_f=0.056, val_rmse_f=0.067
        for line in log_text.splitlines():
            # Match various MACE logging patterns
            epoch_match = re.search(r"Epoch\s+(\d+)", line, re.IGNORECASE)
            if epoch_match:
                epoch = int(epoch_match.group(1))
                metrics["epoch"].append(epoch)

                # Extract losses
                loss_match = re.search(
                    r"(?:loss|train.*loss)[=:\s]+([\d.eE+-]+)", line, re.IGNORECASE
                )
                if loss_match:
                    metrics["train_loss"].append(float(loss_match.group(1)))

                val_loss_match = re.search(
                    r"val.*loss[=:\s]+([\d.eE+-]+)", line, re.IGNORECASE
                )
                if val_loss_match:
                    metrics["val_loss"].append(float(val_loss_match.group(1)))

                # Extract RMSE metrics
                train_e_match = re.search(
                    r"train.*(?:rmse_e|energy.*rmse)[=:\s]+([\d.eE+-]+)",
                    line,
                    re.IGNORECASE,
                )
                if train_e_match:
                    metrics["train_energy_rmse"].append(float(train_e_match.group(1)))

                val_e_match = re.search(
                    r"val.*(?:rmse_e|energy.*rmse)[=:\s]+([\d.eE+-]+)",
                    line,
                    re.IGNORECASE,
                )
                if val_e_match:
                    metrics["val_energy_rmse"].append(float(val_e_match.group(1)))

                train_f_match = re.search(
                    r"train.*(?:rmse_f|force.*rmse)[=:\s]+([\d.eE+-]+)",
                    line,
                    re.IGNORECASE,
                )
                if train_f_match:
                    metrics["train_force_rmse"].append(float(train_f_match.group(1)))

                val_f_match = re.search(
                    r"val.*(?:rmse_f|force.*rmse)[=:\s]+([\d.eE+-]+)",
                    line,
                    re.IGNORECASE,
                )
                if val_f_match:
                    metrics["val_force_rmse"].append(float(val_f_match.group(1)))

        return metrics

    def _write_metric_plots(
        self,
        state: MLIPFineTuningState,
        metrics: Mapping[str, Any],
        artifacts: dict[str, str],
    ) -> None:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            return

        plot_dir = self._stage_dir("plots")

        # Plot training curves
        training_run_dir = state.get("training_run_dir")
        if training_run_dir:
            log_path = Path(training_run_dir) / "train.log"
            training_metrics = self._parse_training_log(log_path)

            if training_metrics["epoch"]:
                # Plot loss vs epoch
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

                # Loss plot
                if training_metrics["train_loss"]:
                    ax1.plot(
                        training_metrics["epoch"],
                        training_metrics["train_loss"],
                        label="Train",
                        marker="o",
                        markersize=3,
                    )
                if training_metrics["val_loss"]:
                    ax1.plot(
                        training_metrics["epoch"][: len(training_metrics["val_loss"])],
                        training_metrics["val_loss"],
                        label="Validation",
                        marker="s",
                        markersize=3,
                    )
                ax1.set_xlabel("Epoch")
                ax1.set_ylabel("Loss")
                ax1.set_title("Training Loss")
                ax1.legend()
                ax1.grid(True, alpha=0.3)
                ax1.set_yscale("log")

                # RMSE plot
                if training_metrics["train_energy_rmse"]:
                    ax2.plot(
                        training_metrics["epoch"],
                        training_metrics["train_energy_rmse"],
                        label="Train Energy",
                        marker="o",
                        markersize=3,
                    )
                if training_metrics["val_energy_rmse"]:
                    ax2.plot(
                        training_metrics["epoch"][
                            : len(training_metrics["val_energy_rmse"])
                        ],
                        training_metrics["val_energy_rmse"],
                        label="Val Energy",
                        marker="s",
                        markersize=3,
                    )
                if training_metrics["train_force_rmse"]:
                    ax2.plot(
                        training_metrics["epoch"],
                        training_metrics["train_force_rmse"],
                        label="Train Force",
                        marker="^",
                        markersize=3,
                        linestyle="--",
                    )
                if training_metrics["val_force_rmse"]:
                    ax2.plot(
                        training_metrics["epoch"][
                            : len(training_metrics["val_force_rmse"])
                        ],
                        training_metrics["val_force_rmse"],
                        label="Val Force",
                        marker="v",
                        markersize=3,
                        linestyle="--",
                    )
                ax2.set_xlabel("Epoch")
                ax2.set_ylabel("RMSE")
                ax2.set_title("Energy & Force RMSE")
                ax2.legend(fontsize=8)
                ax2.grid(True, alpha=0.3)
                ax2.set_yscale("log")

                path = plot_dir / "training_curves.png"
                fig.tight_layout()
                fig.savefig(path, dpi=200)
                plt.close(fig)
                artifacts["training_curves_plot"] = str(path)
                LOGGER.info("Training curves plotted to %s", path)

        # Plot energy parity
        rows = metrics.get("parity_rows") or []
        if rows:
            ref = [row["reference_energy"] for row in rows]
            pred = [row["tuned_energy"] for row in rows]
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.scatter(ref, pred, s=18)
            lo = min(ref + pred)
            hi = max(ref + pred)
            ax.plot([lo, hi], [lo, hi], color="black", linewidth=1)
            ax.set_xlabel("DFT energy (eV/atom)")
            ax.set_ylabel("MLIP energy (eV/atom)")
            ax.set_title("Energy parity")
            path = plot_dir / "energy_parity.png"
            fig.tight_layout()
            fig.savefig(path, dpi=200)
            plt.close(fig)
            artifacts["energy_parity_plot"] = str(path)

    def _decide_active_learning(
        self,
        state: MLIPFineTuningState,
        config: RunnableConfig,
    ) -> MLIPFineTuningState:
        metrics = state.get("evaluation_metrics", {})
        if "error" in metrics:
            reason = f"Evaluation failed: {metrics['error']}"
            decision = {
                "continue": False,
                "reason": reason,
                "additional_structures": 0,
                "sampling_adjustment": "",
            }
        else:
            decision = self._safe_json_loads(
                self.active_learning_chain.invoke(
                    {
                        "material_description": state["material_description"],
                        "n_target_structures": state["n_target_structures"],
                        "n_labeled": state.get("n_labeled", 0),
                        "iteration": state.get("active_learning_iteration", 0),
                        "max_iterations": state["max_active_learning_iterations"],
                        "metrics": json.dumps(metrics, indent=2),
                    }
                )
            )
            force_ok = (
                metrics.get("force_rmse_ev_per_a", float("inf"))
                <= state["target_force_rmse_ev_per_a"]
            )
            energy_ok = (
                metrics.get("energy_rmse_ev_per_atom", float("inf"))
                <= state["target_energy_rmse_ev_per_atom"]
            )
            if force_ok and energy_ok:
                decision.update(
                    {
                        "continue": False,
                        "reason": "Target energy and force RMSE reached.",
                    }
                )
            if (
                state.get("active_learning_iteration", 0)
                >= state["max_active_learning_iterations"]
            ):
                decision.update(
                    {
                        "continue": False,
                        "reason": "Maximum active-learning iterations reached.",
                    }
                )

        updated = {
            **state,
            "active_learning_decision": decision,
            "workflow_log": self._record(
                state,
                "Active-learning decision made",
                stage="active_learning",
                config=config,
                decision=decision,
            ),
        }
        self._checkpoint_state(updated, "active_learning", config)
        return updated

    def _route_active_learning(self, state: MLIPFineTuningState) -> str:
        decision = state.get("active_learning_decision", {})
        if not decision.get("continue"):
            return "report"
        if state.get("n_labeled", 0) >= state.get("n_target_structures", 0):
            return "report"
        return "continue"

    def _advance_active_learning(
        self,
        state: MLIPFineTuningState,
        config: RunnableConfig,
    ) -> MLIPFineTuningState:
        decision = state.get("active_learning_decision", {})
        target = min(
            state["n_target_structures"],
            state.get("n_labeled", 0) + int(decision.get("additional_structures", 0)),
        )
        if target <= state.get("n_labeled", 0):
            target = state["n_target_structures"]
        updated = {
            **state,
            "n_target_structures": target,
            "active_learning_iteration": state.get("active_learning_iteration", 0) + 1,
            "selected_structures": [],
            "candidate_structures": [],
            "dft_jobs": [],
            "dft_fix_attempts": 0,
            "workflow_log": self._record(
                state,
                "Starting next active-learning iteration",
                stage="advance_active_learning",
                config=config,
                target=target,
            ),
        }
        self._checkpoint_state(updated, "advance_active_learning", config)
        return updated

    def _write_report(
        self,
        state: MLIPFineTuningState,
        config: RunnableConfig,
    ) -> MLIPFineTuningState:
        report_dir = self._stage_dir("report")
        summary = {
            "material": state.get("material_description"),
            "elements": state.get("elements"),
            "dft_engine": state.get("dft_engine"),
            "foundation_mlip": state.get("foundation_mlip"),
            "sampling_plan": state.get("sampling_plan"),
            "dataset_summary": state.get("dataset_summary"),
            "split_summary": state.get("split_summary"),
            "evaluation_metrics": {
                k: v
                for k, v in state.get("evaluation_metrics", {}).items()
                if k != "parity_rows"
            },
            "active_learning_decision": state.get("active_learning_decision"),
            "failures": state.get("dft_failure_log", []),
            "warnings": state.get("warnings", []),
            "artifacts": state.get("artifacts", {}),
            "workflow_log": state.get("workflow_log", []),
            "hardware": {
                "mpi_procs": self.mpi_procs,
                "device": self.device,
            },
        }
        try:
            latex = self.report_chain.invoke(
                {"summary_json": json.dumps(summary, indent=2, default=str)}
            )
        except (OSError, TypeError, ValueError, RuntimeError):
            latex = self._fallback_latex_report(summary)
        report_path = report_dir / "mlip_finetuning_report.tex"
        report_path.write_text(latex, encoding="utf-8")
        artifacts = dict(state.get("artifacts", {}))
        artifacts["report"] = str(report_path)
        if state.get("finetuned_model_path"):
            artifacts["finetuned_model"] = state["finetuned_model_path"]
        if state.get("lammps_model_path"):
            artifacts["lammps_model"] = state["lammps_model_path"]
        updated = {
            **state,
            "report_path": str(report_path),
            "artifacts": artifacts,
            "workflow_log": self._record(
                state,
                "LaTeX report written",
                stage="report",
                config=config,
                report_path=str(report_path),
            ),
        }
        self._checkpoint_state(updated, "report", config)
        return updated

    @staticmethod
    def _fallback_latex_report(summary: Mapping[str, Any]) -> str:
        metrics = summary.get("evaluation_metrics", {})
        dataset = summary.get("dataset_summary", {})
        plan = summary.get("sampling_plan", {}) or {}
        material = summary.get("material")
        dft_engine = summary.get("dft_engine")
        foundation_mlip = summary.get("foundation_mlip")
        rationale = plan.get("rationale", "Not available")
        n_structures = dataset.get("n_structures", 0)
        energy_rmse = metrics.get("energy_rmse_ev_per_atom", "not available")
        force_rmse = metrics.get("force_rmse_ev_per_a", "not available")
        appendix = json.dumps(summary, indent=2, default=str)[:12000]
        return rf"""\documentclass{{article}}
\usepackage{{booktabs}}
\usepackage{{graphicx}}
\usepackage[margin=1in]{{geometry}}
\begin{{document}}
\title{{Autonomous Foundation-MLIP Fine-Tuning Report}}
\maketitle
\section{{Introduction}}
This report summarizes an autonomous fine-tuning workflow for {material} using
{dft_engine} labels and the foundation model {foundation_mlip}.
\section{{Workflow}}
Sampling rationale: {rationale}
\section{{Dataset Statistics}}
Number of labeled structures: {n_structures}.
\section{{Results}}
\begin{{tabular}}{{lr}}
\toprule
Metric & Value \\
\midrule
Energy RMSE (eV/atom) & {energy_rmse} \\
Force RMSE (eV/A) & {force_rmse} \\
\bottomrule
\end{{tabular}}
\section{{Discussion}}
Observed warnings and recovery actions are recorded in the workflow log.
\section{{Appendix}}
\begin{{verbatim}}
{appendix}
\end{{verbatim}}
\end{{document}}
"""

    def _fatal_report(
        self,
        state: MLIPFineTuningState,
        config: RunnableConfig,
    ) -> MLIPFineTuningState:
        report_dir = self._stage_dir("report")
        report_path = report_dir / "mlip_finetuning_report.tex"
        report_path.write_text(
            "\\documentclass{article}\n"
            "\\begin{document}\n"
            "\\section*{MLIP Fine-Tuning Workflow Failed Validation}\n"
            f"{state.get('error', 'Unknown error')}\n"
            "\\end{document}\n",
            encoding="utf-8",
        )
        updated = {
            **state,
            "report_path": str(report_path),
            "artifacts": {"report": str(report_path)},
            "workflow_log": self._record(
                state,
                "Fatal validation report written",
                stage="fatal_report",
                config=config,
                error=state.get("error", ""),
            ),
        }
        self._checkpoint_state(updated, "fatal_report", config)
        return updated

    def _build_graph(self) -> None:
        # add_node and self.graph are BaseAgent facilities.  Keeping all
        # orchestration here makes this agent composable and inspectable in the
        # same way as URSA's execution and LAMMPS agents.
        self.add_node(self._validate_and_initialize)
        self.add_node(self._plan_sampling)
        self.add_node(self._generate_structures)
        self.add_node(self._select_structures)
        self.add_node(self._write_dft_inputs)
        self.add_node(self._configure_dft_execution)
        self.add_node(self._run_dft)
        self.add_node(self._submit_dft_jobs)
        self.add_node(self._monitor_dft_jobs)
        self.add_node(self._repair_slurm)
        self.add_node(self._repair_dft)
        self.add_node(self._build_dataset)
        self.add_node(self._split_dataset)
        self.add_node(self._prepare_and_run_training)
        self.add_node(self._repair_training)
        self.add_node(self._export_model)
        self.add_node(self._evaluate_model)
        self.add_node(self._decide_active_learning)
        self.add_node(self._advance_active_learning)
        self.add_node(self._write_report)
        self.add_node(self._fatal_report)

        self.graph.set_entry_point(
            getattr(self, "_graph_entry_point", "_validate_and_initialize")
        )
        self.graph.add_conditional_edges(
            "_validate_and_initialize",
            self._route_validation,
            {"ok": "_plan_sampling", "fatal": "_fatal_report"},
        )
        self.graph.add_edge("_plan_sampling", "_generate_structures")
        self.graph.add_edge("_generate_structures", "_select_structures")
        self.graph.add_conditional_edges(
            "_select_structures",
            self._route_after_selection,
            {"continue": "_write_dft_inputs", "no_budget": "_write_report"},
        )
        self.graph.add_edge("_write_dft_inputs", "_configure_dft_execution")
        self.graph.add_conditional_edges(
            "_configure_dft_execution",
            self._route_dft_execution_configuration,
            {
                "run": "_run_dft",
                "submit": "_submit_dft_jobs",
                "fatal": "_fatal_report",
            },
        )
        self.graph.add_edge("_submit_dft_jobs", "_monitor_dft_jobs")
        self.graph.add_conditional_edges(
            "_monitor_dft_jobs",
            self._route_dft,
            {
                "success": "_build_dataset",
                "repair": "_repair_dft",
                "repair_slurm": "_repair_slurm",
                "continue_with_successes": "_build_dataset",
            },
        )
        self.graph.add_conditional_edges(
            "_run_dft",
            self._route_dft,
            {
                "success": "_build_dataset",
                "repair": "_repair_dft",
                "repair_slurm": "_repair_slurm",
                "continue_with_successes": "_build_dataset",
            },
        )
        self.graph.add_edge("_repair_slurm", "_configure_dft_execution")
        self.graph.add_edge("_repair_dft", "_configure_dft_execution")
        self.graph.add_conditional_edges(
            "_build_dataset",
            self._route_dataset,
            {"enough": "_split_dataset", "insufficient": "_write_report"},
        )
        self.graph.add_edge("_split_dataset", "_prepare_and_run_training")
        self.graph.add_conditional_edges(
            "_prepare_and_run_training",
            self._route_training,
            {
                "success": "_export_model",
                "repair": "_repair_training",
                "failed": "_write_report",
            },
        )
        self.graph.add_conditional_edges(
            "_repair_training",
            self._route_training,
            {
                "success": "_export_model",
                "repair": "_repair_training",
                "failed": "_write_report",
            },
        )
        self.graph.add_edge("_export_model", "_evaluate_model")
        self.graph.add_edge("_evaluate_model", "_decide_active_learning")
        self.graph.add_conditional_edges(
            "_decide_active_learning",
            self._route_active_learning,
            {"continue": "_advance_active_learning", "report": "_write_report"},
        )
        self.graph.add_edge("_advance_active_learning", "_plan_sampling")
        self.graph.add_edge("_write_report", END)
        self.graph.add_edge("_fatal_report", END)
