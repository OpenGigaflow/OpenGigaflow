"""Load released planner weights without running code from the checkpoint file."""

import hashlib
import json
import pickle
from pathlib import Path
from types import SimpleNamespace
from typing import Any, TypeVar

import torch


HASH_BLOCK_BYTES = 1 << 20
Model = TypeVar("Model", bound=torch.nn.Module)


class DiscardedMetadata:
    """Stands in for training-time objects stored next to the tensors. Their content is never used."""


TENSOR_GLOBALS = frozenset(
    (
        ("collections", "Counter"),
        ("collections", "OrderedDict"),
        ("collections", "defaultdict"),
        ("torch._utils", "_rebuild_tensor_v2"),
        ("torch", "FloatStorage"),
        ("typing", "Any"),
        *(("__builtin__", name) for name in ("dict", "list", "long", "int", "set")),
    )
)
METADATA_GLOBALS = frozenset(
    (
        ("nuplan.planning.training.callbacks.checkpoint_callback", "ModelCheckpointAtEpochEnd"),
        ("nuplan.planning.training.modeling.objectives.diffusion_pva_objective", "DiffusionPVAObjective"),
        ("tuplan_garage.planning.training.modeling.objectives.l1_objective", "L1Objective"),
        ("pytorch_lightning.callbacks.timer", "Timer"),
        ("torch.nn.modules.loss", "L1Loss"),
        ("omegaconf.dictconfig", "DictConfig"),
        ("omegaconf.listconfig", "ListConfig"),
        ("omegaconf.nodes", "AnyNode"),
        ("omegaconf.base", "ContainerMetadata"),
        ("omegaconf.base", "Metadata"),
        *(
            ("nuplan.planning.training.modeling.metrics.planning_metrics", f"{kind}{measure}Error")
            for kind in ("Average", "Final")
            for measure in ("Displacement", "Heading")
        ),
    )
)


class RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if (module, name) in METADATA_GLOBALS:
            return DiscardedMetadata
        if (module, name) in TENSOR_GLOBALS:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Unexpected checkpoint global {module}.{name}")


RESTRICTED_PICKLE = SimpleNamespace(__name__="restricted_pickle", Unpickler=RestrictedUnpickler)


def sha256_of(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(HASH_BLOCK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def load_lightning_weights(path: str | Path, expected_sha256: str) -> dict[str, torch.Tensor]:
    """Model tensors of one pinned PyTorch Lightning checkpoint, without the 'model.' prefix."""
    if sha256_of(path) != expected_sha256:
        raise ValueError(f"{path} is not the supported released checkpoint (SHA-256 mismatch)")
    saved = torch.load(path, map_location="cpu", pickle_module=RESTRICTED_PICKLE, weights_only=False)
    weights = saved["state_dict"]
    if not weights or any(not name.startswith("model.") for name in weights):
        raise ValueError("Unexpected checkpoint state_dict prefix")
    return {name.removeprefix("model."): value for name, value in weights.items()}


def load_manifest_weights(manifest_path: str | Path) -> dict[str, torch.Tensor]:
    """Tensors of a JSON manifest that names 'weights_file' (next to it) and 'weights_sha256'."""
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    names = [manifest.get(key) for key in ("weights_file", "weights_sha256")] if isinstance(manifest, dict) else [None]
    if not all(isinstance(name, str) for name in names):
        raise ValueError(f"{manifest_path.name} must name weights_file and weights_sha256 as text")
    relative = Path(manifest["weights_file"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("weights_file must be a plain path inside the manifest folder")
    path = manifest_path.parent / relative
    if not path.is_file():
        raise ValueError(f"{path}, named in {manifest_path.name}, is not a file")
    if sha256_of(path) != manifest["weights_sha256"].lower():
        raise ValueError(f"{path} does not match weights_sha256 in {manifest_path.name}")
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, EOFError, RuntimeError) as error:
        raise ValueError(f"{path} does not hold PyTorch tensors only") from error


def frozen(model: Model, weights: dict[str, torch.Tensor]) -> Model:
    """Load the weights strictly and return the model ready for inference on the CPU."""
    if not isinstance(weights, dict) or not all(isinstance(value, torch.Tensor) for value in weights.values()):
        raise ValueError("The weights must be a flat dictionary of tensors, as model.state_dict() returns it")
    if not all(torch.isfinite(value).all() for value in weights.values()):
        raise ValueError("The checkpoint holds nonfinite weights")
    try:
        model.load_state_dict(weights, strict=True)
    except RuntimeError as error:
        raise ValueError(f"The weights do not fit the model: {error}") from error
    return model.eval().requires_grad_(False)
