"""The walks a training step makes over its model: ``train()``, ``zero_grad()`` and ``parameters()``. Each visits
every module. :class:`ModuleWalks` keeps the lists of the last walk and answers from them only after an identity check
that the tree still holds the same modules and parameters."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from itertools import repeat
from operator import is_

import torch.nn as nn
from transformers import PreTrainedModel, TrainerCallback

# The stock walks a kept list stands for. A tree with any other one is always walked.
_WALK_METHODS = (
    "modules",
    "named_modules",
    "children",
    "named_children",
    "parameters",
    "named_parameters",
    "_named_members",
)
# Each does nothing but set ``training`` when the mode is the one every module already holds.
_TRAIN_METHODS = (nn.Module.train, PreTrainedModel.train)
_INSTALLED = ("train", "zero_grad", "parameters")
# A tree that changes between calls costs a check and a walk each time, so the lists are dropped after this many.
_MAX_REFRESHES = 3


def _values(mappings: list[dict]) -> list:
    return [value for mapping in mappings for value in mapping.values()]


def has_same_objects(left: list, right: list) -> bool:
    """By identity and in order. ``==`` on two parameters would compare their elements."""
    return len(left) == len(right) and all(map(is_, left, right))


class ModuleWalks:
    """``root``'s modules and parameters as its own walks return them. :meth:`installed` puts :meth:`train`,
    :meth:`zero_grad` and :meth:`parameters` on ``root`` as instance attributes. Each one does what the method of
    ``root``'s class does, and calls that method wherever the kept lists cannot prove the same result."""

    def __init__(self, root: nn.Module):
        self.root = root
        self._refreshes_left = _MAX_REFRESHES
        self._modules: list[nn.Module] | None = None
        self._refresh()

    @contextlib.contextmanager
    def installed(self) -> Iterator[ModuleWalks]:
        # Through the instance dict: a compiled wrapper forwards attribute writes to the module it wraps.
        attributes = vars(self.root)
        for name in _INSTALLED:
            attributes[name] = getattr(self, name)
        try:
            yield self
        finally:
            for name in _INSTALLED:
                del attributes[name]

    def train(self, mode: bool = True) -> nn.Module:
        root = self.root
        if mode is True and self._holds_same_modules() and self._train_only_sets_flags:
            if all(map(is_, [module.training for module in self._modules], repeat(True))):
                return root
            return type(root).train(root, mode)
        result = type(root).train(root, mode)
        self._refresh_if_changed()
        return result

    def zero_grad(self, set_to_none: bool = True) -> None:
        root = self.root
        stock = set_to_none is True and type(root).zero_grad is nn.Module.zero_grad
        if stock and not getattr(root, "_is_replica", False) and self._holds_same_parameters():
            for parameter in self._parameters:
                if parameter.grad is not None:
                    parameter.grad = None
            return
        type(root).zero_grad(root, set_to_none)
        self._refresh_if_changed()

    def parameters(self, recurse: bool = True) -> Iterator[nn.Parameter]:
        if recurse is True and self._holds_same_parameters():
            return iter(self._parameters)
        result = type(self.root).parameters(self.root, recurse)
        self._refresh_if_changed()
        return result

    def _refresh(self) -> None:
        """Walk ``root`` with its own methods, or keep nothing where a module replaces one of them."""
        root = self.root
        modules = list(root.modules())
        stock = all(
            getattr(kind, name) is getattr(nn.Module, name)
            for kind in {type(m) for m in modules}
            for name in _WALK_METHODS
        ) and not any(name in vars(module) for module in modules if module is not root for name in _WALK_METHODS)
        if not stock:
            self._modules = None
            return
        self._modules = modules
        child_maps = [module._modules for module in modules]
        self._child_counts = [len(children) for children in child_maps]
        self._children = _values(child_maps)
        parameter_maps = [module._parameters for module in modules]
        self._parameter_counts = [len(parameters) for parameters in parameter_maps]
        self._registered = _values(parameter_maps)
        self._parameters = list(type(root).parameters(root))
        self._train_only_sets_flags = all(
            kind.train in _TRAIN_METHODS for kind in {type(m) for m in modules}
        ) and not any("train" in vars(module) for module in modules if module is not root)

    def _refresh_if_changed(self) -> None:
        if self._refreshes_left and not (self._holds_same_modules() and self._holds_same_parameters()):
            self._refreshes_left -= 1
            if self._refreshes_left:
                self._refresh()
            else:
                self._modules = None

    def _holds_same_modules(self) -> bool:
        """Each kept module holds the children it held, in their order, so the walk visits the kept modules."""
        modules = self._modules
        if modules is None:
            return False
        child_maps = [module._modules for module in modules]
        return [len(children) for children in child_maps] == self._child_counts and has_same_objects(
            _values(child_maps), self._children
        )

    def _holds_same_parameters(self) -> bool:
        if not self._holds_same_modules():
            return False
        parameter_maps = [module._parameters for module in self._modules]
        return [len(parameters) for parameters in parameter_maps] == self._parameter_counts and has_same_objects(
            _values(parameter_maps), self._registered
        )


class ModuleWalksForRun(TrainerCallback):
    """The :class:`ModuleWalks` of the model that a run steps. The trainer hands it each step's model; the end of the
    run removes the installed methods. A run that raises leaves them on the model, where each call still checks the
    tree, and the next run's end removes them."""

    def __init__(self):
        self._root: nn.Module | None = None
        self._scope: contextlib.ExitStack | None = None

    def install(self, root: nn.Module) -> None:
        if root is self._root:
            return
        self.remove()
        scope = contextlib.ExitStack()
        scope.enter_context(ModuleWalks(root).installed())
        self._root, self._scope = root, scope

    def remove(self) -> None:
        if self._scope is not None:
            self._scope.close()
        self._root = self._scope = None

    def on_train_end(self, args, state, control, **kwargs):
        self.remove()
