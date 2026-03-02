from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Generic, Set, Tuple, TypeVar

A = TypeVar("A")
B = TypeVar("B")
C = TypeVar("C")

@dataclass(frozen=True)
class FiniteFunction(Generic[A, B]):
    domain: Set[A]
    codomain: Set[B]
    mapping: Dict[A, B]
    is_partial: bool = False

    def __post_init__(self):
        for x, y in self.mapping.items():
            if x not in self.domain:
                raise ValueError(f"{x!r} not in domain.")
            if y not in self.codomain:
                raise ValueError(f"{y!r} not in codomain.")

        if not self.is_partial:
            missing = self.domain - set(self.mapping.keys())
            if missing:
                raise ValueError(f"Missing mappings for {missing}")

    def __call__(self, x: A) -> B:
        return self.mapping[x]

    def range(self) -> Set[B]:
        return set(self.mapping.values())

    def is_injective(self) -> bool:
        vals = list(self.mapping.values())
        return len(set(vals)) == len(vals)

    def is_surjective(self) -> bool:
        return self.range() == self.codomain

    def is_bijective(self) -> bool:
        return (not self.is_partial) and self.is_injective() and self.is_surjective()

    def inverse(self):
        if not self.is_bijective():
            raise ValueError("Not invertible")
        inv = {v: k for k, v in self.mapping.items()}
        return FiniteFunction(self.codomain, self.domain, inv)

    def compose(self, g):
        if not g.codomain.issubset(self.domain):
            raise ValueError("Composition undefined")
        new_mapping = {x: self.mapping[g.mapping[x]] for x in g.mapping}
        return FiniteFunction(g.domain, self.codomain, new_mapping)


def identity(X: Set[A]) -> FiniteFunction[A, A]:
    return FiniteFunction(X, X, {x: x for x in X})