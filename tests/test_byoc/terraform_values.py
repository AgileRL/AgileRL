# Copyright 2026 AgileRL
# SPDX-License-Identifier: Apache-2.0

"""Works out the values a Terraform module plans, without Terraform or a cloud.

Reads the HCL the bundled modules use and fails on anything else. A value the
cloud picks, such as an id, is its own address: ``azurerm_subnet.host.id``.
"""

from __future__ import annotations

import json
import operator
import re
from collections import ChainMap
from collections.abc import Callable, Iterator, Mapping, MutableMapping
from dataclasses import dataclass, field
from functools import lru_cache
from ipaddress import IPv4Network
from typing import Any

STRING = r'"(?:\\.|\$\{[^}]*\}|[^"\\])*"'
COMMENT = r"\#[^\n]*|//[^\n]*"
HEREDOC = r"<<-?(?P<end>\w+)\n.*?\n[ \t]*(?P=end)(?=\n)"
BODY_TOKEN = re.compile(rf"{HEREDOC}|{STRING}|{COMMENT}|.", re.DOTALL)
EXPRESSION_TOKEN = re.compile(
    rf"\s+|{COMMENT}|({STRING}|\d+(?:\.\d+)?|[A-Za-z_][\w-]*"
    r"|=>|==|!=|<=|>=|&&|\|\||.)"
)
OPERATORS: tuple[dict[str, Callable[[Any, Any], Any]], ...] = (
    {"||": lambda left, right: left or right},
    {"&&": lambda left, right: left and right},
    {"==": operator.eq, "!=": operator.ne},
    {"<": operator.lt, ">": operator.gt, "<=": operator.le, ">=": operator.ge},
    {"+": operator.add, "-": operator.sub},
    {"*": operator.mul, "/": operator.truediv, "%": operator.mod},
)

Scope = MutableMapping[str, Any]
Expression = Callable[[Scope], Any]


def statements(text: str) -> list[str]:
    """Split a body, object or list at its own line ends and commas."""
    found = [""]
    depth = 0
    for match in BODY_TOKEN.finditer(text):
        token = match[0]
        if token.startswith(("#", "//")):
            continue
        if token in "([{":
            depth += 1
        elif token in ")]}":
            depth -= 1
        if depth == 0 and token in "\n,":
            found.append("")
        else:
            found[-1] += token
    return [statement.strip() for statement in found if statement.strip()]


@dataclass
class Body:
    """A block's own attributes, as written, and the blocks inside it."""

    text: str
    attributes: dict[str, str] = field(default_factory=dict)
    blocks: list[tuple[str, tuple[str, ...], Body]] = field(default_factory=list)


# Nothing changes a Body, so one module text is read once.
@lru_cache
def parse_body(text: str) -> Body:
    """Read the attributes and blocks of a block body or a whole file."""
    body = Body("\n".join(statements(text)))
    for statement in statements(text):
        attribute = re.fullmatch(r'"?(\w+)"?\s*=(?![=>])\s*(.+)', statement, re.DOTALL)
        block = re.fullmatch(r'(\w+)((?:\s+"[^"]+")*)\s*\{(.*)\}', statement, re.DOTALL)
        if attribute is not None:
            body.attributes[attribute[1]] = attribute[2]
        else:
            assert block is not None, f"cannot read {statement}"
            labels = tuple(re.findall(r'"([^"]+)"', block[2]))
            body.blocks.append((block[1], labels, parse_body(block[3])))
    return body


class Address(str):
    """A value only the cloud knows, named by where it comes from."""

    __slots__ = ()

    def __getitem__(self, name: object) -> Address:
        suffix = f".{name}" if isinstance(name, str) else f"[{name}]"
        return Address(f"{self}{suffix}")


class Lazy(Mapping[str, Any]):
    """Values worked out when they are first read."""

    def __init__(self, makers: dict[str, Callable[[], Any]]) -> None:
        self.makers = makers
        self.made: dict[str, Any] = {}

    def __getitem__(self, name: str) -> Any:
        if name not in self.made:
            self.made[name] = self.makers[name]()
        return self.made[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self.makers)

    def __len__(self) -> int:
        return len(self.makers)


@dataclass
class Section:
    """One resource instance, or one block inside it, with its values."""

    address: str
    body: Body
    scope: Scope
    answer: Callable[[Section], Mapping[str, Any]] | None = None

    def __getitem__(self, name: str) -> Any:
        if name in self.body.attributes:
            return evaluate(self.body.attributes[name], self.scope)
        if self.answer is not None:
            return self.answer(self)[name]
        return Address(f"{self.address}.{name}")

    def get(self, name: str) -> Any:
        """Return an argument's value, or None when the module does not set it."""
        return self[name] if name in self.body.attributes else None

    def sections(self, kind: str) -> list[Section]:
        """Return the blocks of one kind inside this one."""
        assert not any(name == "dynamic" for name, _, _ in self.body.blocks), (
            f"{self.address} has dynamic blocks, which this does not read"
        )
        return [
            Section(f"{self.address}.{kind}", body, self.scope)
            for name, _, body in self.body.blocks
            if name == kind
        ]


def pairs(value: Any) -> list[tuple[Any, Any]]:
    """Return a collection's keys and values in the order Terraform walks them."""
    if isinstance(value, dict):
        return sorted(value.items())
    if isinstance(value, frozenset):
        return [(item, item) for item in sorted(value)]
    return list(enumerate(value))


def cidrsubnet(prefix: str, newbits: int, number: int) -> str:
    network = IPv4Network(prefix)
    length = network.prefixlen + newbits
    assert number < 2**newbits, f"{prefix} has no /{length} number {number}"
    start = int(network.network_address) + (number << (32 - length))
    return str(IPv4Network((start, length)))


def flatten(value: Any) -> list[Any]:
    return [
        inner
        for _, item in pairs(value)
        for inner in (flatten(item) if isinstance(item, list | frozenset) else [item])
    ]


def one(value: Any) -> Any:
    items = [item for _, item in pairs(value)]
    assert len(items) <= 1, f"one() of {items}"
    return items[0] if items else None


FUNCTIONS: dict[str, Callable[..., Any]] = {
    "cidrhost": lambda prefix, number: str(IPv4Network(prefix)[number]),
    "cidrsubnet": cidrsubnet,
    "coalesce": lambda *values: next(value for value in values if value is not None),
    "coalescelist": lambda *lists: next(each for each in lists if each),
    "compact": lambda value: [item for item in value if item],
    "concat": lambda *lists: [item for each in lists for _, item in pairs(each)],
    "contains": lambda value, item: item in [each for _, each in pairs(value)],
    "distinct": lambda value: list(dict.fromkeys(value)),
    "element": lambda value, index: value[index % len(value)],
    "flatten": flatten,
    "index": lambda value, item: value.index(item),
    "join": lambda separator, value: separator.join(value),
    "keys": sorted,
    "length": len,
    "lookup": lambda value, key, default: value.get(key, default),
    "merge": lambda *maps: {key: item for each in maps for key, item in each.items()},
    "one": one,
    "setintersection": lambda *sets: frozenset.intersection(*map(frozenset, sets)),
    "setsubtract": lambda left, right: frozenset(left) - frozenset(right),
    "slice": lambda value, start, end: value[start:end],
    "sort": sorted,
    "substr": lambda value, start, length: value[start : start + length],
    "tolist": lambda value: [item for _, item in pairs(value)],
    "toset": frozenset,
    "values": lambda value: [item for _, item in pairs(value)],
}


class Parser:
    """Turns one HCL expression into a function of the names it can see."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.tokens = [token for token in EXPRESSION_TOKEN.findall(text) if token]

    def accept(self, token: str) -> bool:
        if self.tokens[:1] != [token]:
            return False
        self.tokens.pop(0)
        return True

    def expect(self, token: str) -> None:
        assert self.accept(token), f"no {token} before {self.tokens} in {self.text}"

    def parse(self) -> Expression:
        expression = self.expression()
        assert not self.tokens, f"cannot read {self.tokens} in {self.text}"
        return expression

    def expression(self) -> Expression:
        condition = self.binary(0)
        if not self.accept("?"):
            return condition
        chosen = self.expression()
        self.expect(":")
        other = self.expression()
        return lambda scope: chosen(scope) if condition(scope) else other(scope)

    def binary(self, level: int) -> Expression:
        if level == len(OPERATORS):
            return self.unary()
        left = self.binary(level + 1)
        while self.tokens and self.tokens[0] in OPERATORS[level]:
            apply = OPERATORS[level][self.tokens.pop(0)]
            left = self.applied(apply, left, self.binary(level + 1))
        return left

    @staticmethod
    def applied(
        apply: Callable[[Any, Any], Any], left: Expression, right: Expression
    ) -> Expression:
        return lambda scope: apply(left(scope), right(scope))

    def unary(self) -> Expression:
        if self.accept("!"):
            value = self.unary()
            return lambda scope: not value(scope)
        if self.accept("-"):
            value = self.unary()
            return lambda scope: -value(scope)
        base = self.primary()
        steps = self.steps()
        return lambda scope: steps(base(scope), scope)

    def steps(self) -> Callable[[Any, Scope], Any]:
        """Read the ``.name``, ``[index]`` and ``[*]`` that follow a value."""
        if self.accept("."):
            name = self.tokens.pop(0)
            rest = self.steps()
            return lambda value, scope: rest(value[name], scope)
        if self.accept("["):
            if self.accept("*"):
                self.expect("]")
                rest = self.steps()
                return lambda value, scope: [
                    rest(item, scope)
                    for item in (value if isinstance(value, list) else [value])
                ]
            index = self.expression()
            self.expect("]")
            rest = self.steps()
            return lambda value, scope: rest(value[index(scope)], scope)
        return lambda value, _: value

    def primary(self) -> Expression:
        token = self.tokens.pop(0)
        if token == "(":
            inner = self.expression()
            self.expect(")")
            return inner
        if token == "[":
            return self.comprehension("]") if self.accept("for") else self.items()
        if token == "{":
            return self.comprehension("}") if self.accept("for") else self.object()
        if token.startswith('"'):
            return template(token[1:-1])
        if token[0].isdigit():
            return lambda _: json.loads(token)
        if token in ("true", "false", "null"):
            return lambda _: json.loads(token)
        if self.accept("("):
            if token == "try":
                return self.first_that_works(self.listed(")"))
            arguments = self.items(")")
            assert token in FUNCTIONS, f"no function {token} in {__name__}"
            return lambda scope: FUNCTIONS[token](*arguments(scope))
        return lambda scope: scope[token]

    def listed(self, end: str) -> list[Expression]:
        found = []
        while not self.accept(end):
            found.append(self.expression())
            self.accept(",")
        return found

    def items(self, end: str = "]") -> Expression:
        found = self.listed(end)
        return lambda scope: [item(scope) for item in found]

    def first_that_works(self, choices: list[Expression]) -> Expression:
        first, *others = choices
        if not others:
            return first
        rest = self.first_that_works(others)

        def chosen(scope: Scope) -> Any:
            try:
                return first(scope)
            except (LookupError, TypeError):
                return rest(scope)

        return chosen

    def object(self) -> Expression:
        found: list[tuple[Expression, Expression]] = []
        while not self.accept("}"):
            computed = self.tokens[0][0] in '("'
            key = self.primary() if computed else self.constant(self.tokens.pop(0))
            assert self.accept("=") or self.accept(":"), f"no value in {self.text}"
            found.append((key, self.expression()))
            self.accept(",")
        return lambda scope: {key(scope): value(scope) for key, value in found}

    @staticmethod
    def constant(value: str) -> Expression:
        return lambda _: value

    def comprehension(self, end: str) -> Expression:
        names = [self.tokens.pop(0)]
        if self.accept(","):
            names.append(self.tokens.pop(0))
        self.expect("in")
        source = self.expression()
        self.expect(":")
        first = self.expression()
        if end == "}":
            self.expect("=>")
        second = self.expression() if end == "}" else first
        keep = self.expression() if self.accept("if") else self.constant("yes")
        self.expect(end)

        def scopes(scope: Scope) -> list[Scope]:
            inner = [
                ChainMap(dict(zip(names, pair[-len(names) :], strict=True)), scope)
                for pair in pairs(source(scope))
            ]
            return [each for each in inner if keep(each)]

        if end == "]":
            return lambda scope: [first(each) for each in scopes(scope)]
        return lambda scope: {first(each): second(each) for each in scopes(scope)}


def template(text: str) -> Expression:
    """Read a string's ``${}`` parts; a string that is only one keeps its type."""
    assert not re.search(r"%\{|\$\$\{", text), f"cannot read the template {text}"
    parts = [
        Parser(part[2:-1]).parse()
        if part.startswith("${")
        else Parser.constant(json.loads(f'"{part}"'))
        for part in re.split(r"(\$\{[^}]*\})", text)
        if part
    ]
    if len(parts) == 1:
        return parts[0]
    return lambda scope: "".join(str(part(scope)) for part in parts)


def evaluate(text: str, scope: Scope) -> Any:
    return Parser(text).parse()(scope)


class Module:
    """A module's resources and outputs for one set of variables.

    ``answers`` gives, for a kind of data source, what the cloud returns to one
    data block. A data source without an answer is its own address.
    """

    def __init__(
        self,
        text: str,
        variables: dict[str, Any],
        answers: Mapping[str, Callable[[Section], Mapping[str, Any]]] | None = None,
    ) -> None:
        self.body = parse_body(text)
        defaults = {
            labels[0]: evaluate(body.attributes["default"], {})
            for kind, labels, body in self.body.blocks
            if kind == "variable" and "default" in body.attributes
        }
        self.local_text = {
            name: expression
            for kind, _, body in self.body.blocks
            if kind == "locals"
            for name, expression in body.attributes.items()
        }
        self.resource_bodies = {
            labels: body
            for kind, labels, body in self.body.blocks
            if kind == "resource"
        }
        self.scope: dict[str, Any] = {
            "var": defaults | variables,
            "local": Lazy(
                {
                    name: lambda expression=expression: evaluate(expression, self.scope)
                    for name, expression in self.local_text.items()
                }
            ),
            "data": self.data_sources(answers) if answers else Address("data"),
        }
        for kind in {kind for kind, _ in self.resource_bodies}:
            self.scope[kind] = Lazy(
                {
                    name: lambda labels=(kind, name): self.instances(*labels)
                    for each, name in self.resource_bodies
                    if each == kind
                }
            )
        self.outputs = Lazy(
            {
                labels[0]: lambda body=body: evaluate(
                    body.attributes["value"], self.scope
                )
                for kind, labels, body in self.body.blocks
                if kind == "output"
            }
        )

    def data_sources(
        self, answers: Mapping[str, Callable[[Section], Mapping[str, Any]]]
    ) -> Lazy:
        """Return ``data`` as expressions see it, with the cloud's answers."""
        makers: dict[str, dict[str, Callable[[], Any]]] = {}
        for block, labels, body in self.body.blocks:
            if block == "data":
                kind, name = labels
                makers.setdefault(kind, {})[name] = (
                    lambda address=f"data.{kind}.{name}", body=body, kind=kind: (
                        self.planned(address, body, answers.get(kind))
                    )
                )
        return Lazy(
            {kind: lambda named=named: Lazy(named) for kind, named in makers.items()}
        )

    def instances(self, kind: str, name: str) -> Any:
        """Return a resource as expressions see it: one, a list or a map."""
        return self.planned(f"{kind}.{name}", self.resource_bodies[kind, name])

    def planned(
        self,
        address: str,
        body: Body,
        answer: Callable[[Section], Mapping[str, Any]] | None = None,
    ) -> Any:
        """Return a block's one instance, or its ``count`` list or ``for_each`` map."""
        if "count" in body.attributes:
            return [
                Section(
                    f"{address}[{index}]",
                    body,
                    ChainMap({"count": {"index": index}}, self.scope),
                    answer,
                )
                for index in range(evaluate(body.attributes["count"], self.scope))
            ]
        if "for_each" in body.attributes:
            return {
                key: Section(
                    f'{address}["{key}"]',
                    body,
                    ChainMap({"each": {"key": key, "value": value}}, self.scope),
                    answer,
                )
                for key, value in pairs(
                    evaluate(body.attributes["for_each"], self.scope)
                )
            }
        return Section(address, body, self.scope, answer)

    def resources(self, kind: str) -> dict[str, Section]:
        """Return ``{address: instance}`` for every planned instance of a kind."""
        found = []
        for value in self.scope.get(kind, {}).values():
            single = isinstance(value, Section)
            found += [value] if single else [item for _, item in pairs(value)]
        return {instance.address: instance for instance in found}

    def refusals(self, variable: str) -> list[str]:
        """Return the message of every validation the variable's value fails."""
        (body,) = (
            body
            for kind, labels, body in self.body.blocks
            if kind == "variable" and labels == (variable,)
        )
        return [
            evaluate(check.attributes["error_message"], self.scope)
            for kind, _, check in body.blocks
            if kind == "validation"
            and not evaluate(check.attributes["condition"], self.scope)
        ]

    def failed_preconditions(self, address: str) -> list[str]:
        """Return the message of every precondition a resource's instance fails."""
        kind, name = address.split(".", 1)
        instance = self.scope[kind][name]
        return [
            check["error_message"]
            for lifecycle in instance.sections("lifecycle")
            for check in lifecycle.sections("precondition")
            if not check["condition"]
        ]

    def changes_since(self, applied: Module, address: str) -> dict[str, Any]:
        """Return the arguments this plan changes on a resource ``applied`` made.

        Leaves out what its ``ignore_changes`` names, any argument that is a
        block, such as ``scaling_config``, and ``depends_on``, which only orders.
        """
        kind, name = address.split(".", 1)
        before, after = applied.scope[kind][name], self.scope[kind][name]
        ignored = {
            argument
            for lifecycle in after.sections("lifecycle")
            for argument in statements(
                lifecycle.body.attributes.get("ignore_changes", "[]")[1:-1]
            )
        }
        arguments = before.body.attributes.keys() | after.body.attributes.keys()
        arguments -= {"depends_on"}
        return {
            argument: after.get(argument)
            for argument in sorted(arguments - ignored)
            if before.get(argument) != after.get(argument)
        }

    def waits_for(self, address: str) -> set[str]:
        """Return every resource Terraform finishes before it starts this one."""
        reached: set[str] = set()
        ahead = [address]
        while ahead:
            name = ahead.pop()
            kind, _, label = name.partition(".")
            text = (
                self.local_text[label]
                if kind == "local"
                else self.resource_bodies[kind, label].text
            )
            named = set(
                re.findall(r"(?<![.\w])(?:local|(?:azurerm|nebius|tls)_\w+)\.\w+", text)
            )
            ahead += named - reached
            reached |= named
        return reached
