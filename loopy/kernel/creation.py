"""UI for kernel creation."""

from __future__ import annotations


__copyright__ = "Copyright (C) 2012 Andreas Kloeckner"

__license__ = """
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
"""

import logging
import re
from dataclasses import dataclass
from sys import intern
from types import EllipsisType
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, TypeAlias, cast

import numpy as np
from constantdict import constantdict
from strenum import StrEnum
from typing_extensions import override

import islpy as isl
import namedisl as nisl
from pymbolic.mapper import CSECachingMapperMixin
from pymbolic.primitives import (
    Call,
    CallWithKwargs,
    CommonSubexpression,
    Slice,
    Subscript,
    Variable,
)
from pytools import ProcessLogger, T, UniqueNameGenerator

from loopy.diagnostic import LoopyError, warn_with_kernel
from loopy.kernel.array import FixedStrideArrayDimTag
from loopy.kernel.data import (
    AddressSpace,
    KernelArgument,
    SubstitutionRule,
    TemporaryVariable,
    ValueArg,
)
from loopy.kernel.instruction import (
    Assignable,
    Assignment,
    CallInstruction,
    InstructionBase,
    MultiAssignmentBase,
    to_barrier_kind,
)
from loopy.symbolic import (
    IdentityMapper,
    Reduction,
    SubArrayRef,
    SubstitutionRuleExpander,
    WalkMapper,
    get_access_map_storage_names,
    pwaff_from_expr,
)
from loopy.tools import Optional, intern_frozenset_of_ids
from loopy.translation_unit import TranslationUnit, for_each_kernel
from loopy.types import NumpyType
from loopy.typing import (
    InameStr,
    InameStrSet,
    PreambleGenerator,
    SymbolMangler,
    auto,
    is_integer,
)


if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Collection,
        Iterable,
        Mapping,
        Sequence,
        Set as AbstractSet,
    )

    from numpy.typing import DTypeLike

    from pymbolic import ArithmeticExpression, Expression
    from pytools.tag import Tag, ToTagSetConvertible

    from loopy.kernel import LoopKernel
    from loopy.match import MatchExpressionBase
    from loopy.options import Options
    from loopy.target import TargetBase
    from loopy.types import LoopyType

logger = logging.getLogger(__name__)

KernelArgumentLike: TypeAlias = str | EllipsisType | KernelArgument

# {{{ identifier wrangling

_IDENTIFIER_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\b")

# source: check_keywords() in isl_stream.c, ISL version 0.17
_ISL_KEYWORDS = frozenset([
        "exists", "and", "or", "implies", "not", "infty", "infinity", "NaN", "min",
        "max", "rat", "true", "false", "ceild", "floord", "mod", "ceil", "floor"])


def _gather_isl_identifiers(s: str) -> set[str]:
    return set(_IDENTIFIER_RE.findall(s)) - _ISL_KEYWORDS


@dataclass(frozen=True)
class UniqueName:
    """A tag for a string that identifies a partial identifier that is to
    be made unique by the UI.
    """
    name: str


class InstructionKind(StrEnum):
    assignment = "assignment"
    lbarrier = "lbarrier"
    gbarrier = "gbarrier"
    nop = "nop"
    with_block = "with-block"

# }}}


# {{{ tag normalization

def _normalize_string_tag(tag: str) -> Tag:
    from pytools.tag import Tag

    from loopy.kernel.instruction import (
        LegacyStringInstructionTag,
        UseStreamingStoreTag,
    )
    if tag == "!streaming_store":
        return UseStreamingStoreTag()
    else:
        from pkgutil import resolve_name
        try:
            tag_cls = resolve_name(tag)
        except ImportError:
            pass
        except AttributeError:
            pass
        else:
            if issubclass(tag_cls, Tag):
                return tag_cls()

        return LegacyStringInstructionTag(tag)


def _normalize_tags(tags: Iterable[str | Tag]) -> frozenset[Tag]:
    return frozenset(
                    _normalize_string_tag(t) if isinstance(t, str) else t
                    for t in tags)

# }}}


# {{{ instruction options

def get_default_insn_options_dict() -> dict[str, Any]:
    return {
        "depends_on": frozenset(),
        "depends_on_is_final": False,
        "no_sync_with": frozenset(),
        "insn_id": None,
        "inames_to_dup": [],
        "priority": 0,
        "within_inames_is_final": False,
        "within_inames": frozenset(),
        "predicates": frozenset(),
        "tags": frozenset(),
        "atomicity": (),
        }


class _NosyncParseResult(NamedTuple):
    expr: str
    scope: str


# FIXME(pyright): would be nice to make a TypedDict for the options (or even
# a dataclass?). That should remove almost all the remaining typing issues here
def parse_insn_options(
            opt_dict: dict[str, Any],
            options_str: str | None,
            assignee_names: Sequence[str] | None = None,
        ) -> dict[str, Any]:
    if options_str is None:
        return opt_dict

    is_with_block = assignee_names is None

    result = dict(opt_dict)

    def parse_nosync_option(opt_value: str) -> _NosyncParseResult:
        if "@" in opt_value:
            expr, scope = opt_value.split("@")
        else:
            expr = opt_value
            scope = "any"
        allowable_scopes = ("local", "global", "any")
        if scope not in allowable_scopes:
            raise ValueError(
                "unknown scope for nosync option: '%s' "
                "(allowable scopes are %s)" %
                (scope, ", ".join("'%s'" % s for s in allowable_scopes)))
        return _NosyncParseResult(expr, scope)

    for option in options_str.split(","):
        option = option.strip()
        if not option:
            raise RuntimeError("empty option supplied")

        equal_idx = option.find("=")
        if equal_idx == -1:
            opt_key = option
            opt_value = None
        else:
            opt_key = option[:equal_idx].strip()
            opt_value = option[equal_idx+1:].strip()

        if opt_key == "id" and opt_value is not None:
            if is_with_block:
                raise LoopyError("'id' option may not be specified "
                        "in a 'with' block")

            result["insn_id"] = intern(opt_value)

        elif opt_key == "id_prefix" and opt_value is not None:
            result["insn_id"] = UniqueName(opt_value)

        elif opt_key == "priority" and opt_value is not None:
            if is_with_block:
                raise LoopyError("'priority' option may not be specified "
                        "in a 'with' block")

            result["priority"] = int(opt_value)

        elif opt_key == "dup" and opt_value is not None:
            if is_with_block:
                raise LoopyError("'dup' option may not be specified "
                        "in a 'with' block")

            for value in opt_value.split(":"):
                arrow_idx = value.find("->")
                if arrow_idx >= 0:
                    result["inames_to_dup"] = (
                            [*result.get("inames_to_dup", []),
                                (value[:arrow_idx], value[arrow_idx + 2:])
                            ])
                else:
                    result["inames_to_dup"] = (
                            [*result.get("inames_to_dup", []), (value, None)])

        elif opt_key == "dep" and opt_value is not None:
            if opt_value.startswith("*"):
                result["depends_on_is_final"] = True
                opt_value = (opt_value[1:]).strip()

            result["depends_on"] = result["depends_on"].union(frozenset(
                    intern(dep.strip()) for dep in opt_value.split(":")
                    if dep.strip()))

        elif opt_key == "dep_query" and opt_value is not None:
            from loopy.match import parse_match
            match = parse_match(opt_value)
            result["depends_on"] = result["depends_on"].union(frozenset([match]))

        elif opt_key == "nosync" and opt_value is not None:
            if is_with_block:
                raise LoopyError("'nosync' option may not be specified "
                        "in a 'with' block")

            result["no_sync_with"] = result["no_sync_with"].union(frozenset(
                    (option.expr.strip(), option.scope)
                    for option in (
                            parse_nosync_option(entry)
                            for entry in opt_value.split(":"))
                    if option.expr.strip()))

        elif opt_key == "nosync_query" and opt_value is not None:
            if is_with_block:
                raise LoopyError("'nosync' option may not be specified "
                        "in a 'with' block")

            match_expr, scope = parse_nosync_option(opt_value)

            from loopy.match import parse_match
            match = parse_match(match_expr)
            result["no_sync_with"] = result["no_sync_with"].union(
                    frozenset([(match, scope)]))

        elif opt_key == "inames" and opt_value is not None:
            if opt_value.startswith("+"):
                result["within_inames_is_final"] = False
                opt_value = (opt_value[1:]).strip()
            else:
                result["within_inames_is_final"] = True

            result["within_inames"] = intern_frozenset_of_ids(
                    [s for s in opt_value.split(":") if s])

        elif opt_key == "if" and opt_value is not None:
            predicates = opt_value.split(":")
            new_predicates = set(result["predicates"])

            for pred in predicates:
                from loopy.symbolic import parse
                pred = parse(pred)

                new_predicates.add(pred)

            result["predicates"] = frozenset(new_predicates)

            del predicates
            del new_predicates

        elif opt_key == "tags" and opt_value is not None:
            result["tags"] = _normalize_tags([
                    tag.strip() for tag in opt_value.split(":")
                    if tag.strip()])

        elif opt_key == "atomic":
            if is_with_block:
                raise LoopyError("'atomic' option may not be specified "
                        "in a with block")

            assert assignee_names is not None
            if len(assignee_names) != 1:
                raise LoopyError("atomic operations with more than one "
                        "left-hand side not supported")
            assignee_name, = assignee_names

            import loopy as lp
            if opt_value is None:
                result["atomicity"] = result["atomicity"] + (
                        lp.AtomicUpdate(assignee_name),)
            else:
                for v in opt_value.split(":"):
                    if v == "init":
                        result["atomicity"] = result["atomicity"] + (
                                lp.AtomicInit(assignee_name),)
                    else:
                        raise LoopyError("atomicity directive not "
                                "understood: %s"
                                % v)
            del assignee_name

        elif opt_key == "mem_kind":
            if opt_value is None:
                raise LoopyError("mem_kind requires a value")

            opt_value = opt_value.lower().strip()
            if opt_value not in ["local", "global"]:
                raise LoopyError("Unknown memory synchronization type %s specified"
                    " expected, 'local' or 'global'."
                    % opt_value)
            result["mem_kind"] = opt_value

        else:
            raise ValueError(
                    "unrecognized instruction option '%s' "
                    "(maybe a missing/extraneous =value?)"
                    % opt_key)

    return result

# }}}


# {{{ parse one instruction

WITH_OPTIONS_RE = re.compile(
        r"^"
        r"\s*with\s*"
        r"\{(?P<options>.+)\}"
        r"\s*$")

FOR_RE = re.compile(
        r"^"
        r"\s*(for)\s+"
        r"(?P<inames>[ ,\w]*)"
        r"\s*$")

IF_RE = re.compile(
        r"^"
        r"\s*if\s+"
        r"(?P<predicate>.+)"
        r"\s*$")

ELIF_RE = re.compile(
        r"^"
        r"\s*elif\s+"
        r"(?P<predicate>.+)"
        r"\s*$")

ELSE_RE = re.compile(r"^\s*else\s*$")

INSN_RE = re.compile(
        r"^"
        r"\s*"
        r"(?P<lhs>[^{]+?)"
        r"\s*(?<!\:)=\s*"
        r"(?P<rhs>.+?)"
        r"\s*?"
        r"(?:\{(?P<options>.+)\}\s*)?$")

EMPTY_LHS_INSN_RE = re.compile(
        r"^"
        r"\s*"
        r"(?P<rhs>.+?)"
        r"\s*?"
        r"(?:\{(?P<options>.+)\}\s*)?$")

SPECIAL_INSN_RE = re.compile(
        r"^"
        r"\s*"
        r"\.\.\."
        r"\s*"
        r"(?P<kind>[a-z]+?)"
        r"\s*?"
        r"(?:\{(?P<options>.+)\}\s*)?$")

SUBST_RE = re.compile(
        r"^\s*(?P<lhs>.+?)\s*:=\s*(?P<rhs>.+)\s*$")


def check_illegal_options(
            insn_options: Iterable[str],
            insn_type: InstructionKind
        ) -> None:
    illegal_options: list[str] = []
    if insn_type not in [InstructionKind.gbarrier, InstructionKind.lbarrier]:
        illegal_options.append("mem_kind")

    bad_options = [x for x in illegal_options if x in insn_options]
    if bad_options:
        raise LoopyError("Cannot supply option(s) '%s' to instruction type '%s'" %
                         ", ".join(bad_options), insn_type)


def parse_insn(
        groups: dict[str, str],
        insn_options: dict[str, Any],
    ) -> tuple[Assignment | CallInstruction,
               Sequence[tuple[InameStr, InameStr | None]]]:
    """
    :return: a tuple ``(insn, inames_to_dup)``, where *insn* is a
        :class:`Assignment`, a :class:`CallInstruction`, or a :class:`SubstitutionRule`
        and *inames_to_dup* is a list of tuples ``(old, new)``.
    """

    from loopy.symbolic import parse

    if "lhs" in groups:
        try:
            lhs = parse(groups["lhs"])
        except Exception:
            print("While parsing left hand side '%s', "
                    "the following error occurred:" % groups["lhs"])
            raise
    else:
        lhs = ()

    try:
        rhs = parse(groups["rhs"])
    except Exception:
        print("While parsing right hand side '%s', "
                "the following error occurred:" % groups["rhs"])
        raise

    from pymbolic.primitives import Lookup, Subscript, Variable

    from loopy.symbolic import TypeAnnotation

    if not isinstance(lhs, tuple):
        lhs = (lhs,)

    temp_var_types: list[LoopyType | Optional[Any]] = []
    new_lhs: list[Assignable] = []
    assignee_names: list[str] = []

    for lhs_i in lhs:
        if isinstance(lhs_i, TypeAnnotation):
            assert isinstance(lhs_i.type, Optional)
            temp_var_types.append(lhs_i.type)
            lhs_i = lhs_i.child
        else:
            temp_var_types.append(Optional())

        inner_lhs_i = lhs_i
        if isinstance(inner_lhs_i, Lookup):
            inner_lhs_i = inner_lhs_i.aggregate

        from loopy.symbolic import LinearSubscript
        if isinstance(inner_lhs_i, Variable):
            assignee_names.append(inner_lhs_i.name)
        elif isinstance(inner_lhs_i, (Subscript, LinearSubscript)):
            assert isinstance(inner_lhs_i.aggregate, Variable)
            assignee_names.append(inner_lhs_i.aggregate.name)
        elif isinstance(inner_lhs_i, SubArrayRef):
            assert isinstance(inner_lhs_i.subscript.aggregate, Variable)
            assignee_names.append(inner_lhs_i.subscript.aggregate.name)
        else:
            raise LoopyError("left hand side of assignment '%s' must "
                    "be variable, subscript or a SubArrayRef" % (lhs_i,))

        assert isinstance(lhs_i, (Lookup,
                                  Variable,
                                  Subscript, LinearSubscript,
                                  SubArrayRef))
        new_lhs.append(lhs_i)

    lhs = tuple(new_lhs)
    del new_lhs

    insn_options = parse_insn_options(
            insn_options.copy(),
            groups["options"],
            assignee_names=assignee_names)

    # check for bad options
    check_illegal_options(insn_options, InstructionKind.assignment)

    insn_id = insn_options.pop("insn_id", None)
    inames_to_dup = insn_options.pop("inames_to_dup", [])

    kwargs = dict(
                id=(
                    intern(insn_id)
                    if isinstance(insn_id, str)
                    else insn_id),
                **insn_options)

    from loopy.kernel.instruction import make_assignment
    return make_assignment(
            lhs, rhs, tuple(temp_var_types), **kwargs
            ), inames_to_dup

# }}}


# {{{ parse_subst_rule

def parse_subst_rule(groups: dict[str, str]) -> SubstitutionRule:
    from loopy.symbolic import parse
    try:
        lhs = parse(groups["lhs"])
    except Exception as exc:
        raise LoopyError(f"failed parsing left-hand side '{groups['lhs']}'") from exc

    try:
        rhs = parse(groups["rhs"])
    except Exception as exc:
        raise LoopyError(f"failed parsing right-hand side '{groups['rhs']}'") from exc

    from pymbolic.primitives import Call, Variable
    if isinstance(lhs, Variable):
        subst_name = lhs.name
        arg_names = []
    elif isinstance(lhs, Call):
        if not isinstance(lhs.function, Variable):
            raise LoopyError(
                "Invalid substitution rule left-hand side -- "
                f"function is not a Variable ({type(lhs.function)})")

        subst_name = lhs.function.name
        arg_names: list[str] = []

        for i, arg in enumerate(lhs.parameters):
            if not isinstance(arg, Variable):
                raise LoopyError(
                    f"Invalid substitution rule left-hand side: {lhs} -- "
                    f"arg number {i} is not a Variable ({type(arg)})")
            arg_names.append(arg.name)
    else:
        raise LoopyError(
            f"Invalid substitution rule left-hand side: got {type(lhs)} "
            "(expected Variable or Call)")

    return SubstitutionRule(
            name=subst_name,
            arguments=tuple(arg_names),
            expression=rhs)

# }}}


# {{{ parse_special_insn

def parse_special_insn(
        groups: dict[str, str],
        insn_options: dict[str, Any],
    ) -> tuple[InstructionBase, Sequence[tuple[InameStr, InameStr | None]]]:
    insn_options = parse_insn_options(
            insn_options.copy(),
            groups["options"],
            assignee_names=())

    del insn_options["atomicity"]

    insn_id = insn_options.pop("insn_id", None)
    inames_to_dup = insn_options.pop("inames_to_dup", [])

    kwargs = dict(
                id=(
                    intern(insn_id)
                    if isinstance(insn_id, str)
                    else insn_id),
                **insn_options)

    from loopy.kernel.instruction import BarrierInstruction, NoOpInstruction
    special_insn_kind = InstructionKind(groups["kind"])
    # check for bad options
    check_illegal_options(insn_options, special_insn_kind)

    if special_insn_kind == "gbarrier":
        cls: type[InstructionBase] = BarrierInstruction
        kwargs["synchronization_kind"] = to_barrier_kind("global")
    elif special_insn_kind == "lbarrier":
        cls = BarrierInstruction
        kwargs["synchronization_kind"] = to_barrier_kind("local")
    elif special_insn_kind == "nop":
        cls = NoOpInstruction
    else:
        raise LoopyError(
            "invalid kind of special instruction: '%s'" % special_insn_kind)

    return cls(**kwargs), inames_to_dup

# }}}


# {{{ parse_instructions

_PAREN_PAIRS = {
        "(": (+1, "("),
        ")": (-1, "("),
        "[": (+1, "["),
        "]": (-1, "["),
        "{": (+1, "{"),
        "}": (-1, "}"),
        }


def _count_open_paren_symbols(s: str) -> int:
    result = 0
    for c in s:
        val = _PAREN_PAIRS.get(c)
        if val is not None:
            increment, _cls = val
            result += increment

    return result


def parse_instructions(
            instructions: Sequence[InstructionBase | SubstitutionRule | str] | str,
        ) -> tuple[
            Sequence[InstructionBase],
            Sequence[Sequence[tuple[InameStr, InameStr | None]]],
            Mapping[str, SubstitutionRule]]:
    if isinstance(instructions, str):
        instructions = [instructions]

    substitutions: dict[str, SubstitutionRule] = {}

    new_instructions_pass1: list[InstructionBase | str] = []

    # {{{ pass 1: interning, comments, whitespace

    for insn in instructions:
        if isinstance(insn, SubstitutionRule):
            substitutions[insn.name] = insn
            continue

        elif isinstance(insn, InstructionBase):
            changed = False

            def checked_intern(s: str) -> str:
                nonlocal changed
                interned_s = intern(s)
                if id(interned_s) != id(s):
                    changed = True
                return interned_s

            def intern_if_str(s: T) -> T:
                if isinstance(s, str):
                    return checked_intern(s)
                else:
                    return s

            copy_args = {
                "id": intern_if_str(insn.id),
                "depends_on": frozenset(intern_if_str(dep)
                    for dep in insn.depends_on),
                "within_inames": frozenset(
                    checked_intern(iname) for iname in insn.within_inames),
            }
            if changed:
                insn = insn.copy(**copy_args)
            new_instructions_pass1.append(insn)
            continue

        elif not isinstance(insn, str):
            raise TypeError("Instructions must be either an Instruction "
                    "instance or a parseable string. got '%s' instead."
                    % type(insn))

        for sub_insn in insn.split("\n"):
            comment_start = sub_insn.find("#")
            if comment_start >= 0:
                sub_insn = sub_insn[:comment_start]

            sub_insn = sub_insn.strip()
            if not sub_insn:
                continue

            new_instructions_pass1.append(sub_insn)

    # }}}

    instructions = new_instructions_pass1
    del new_instructions_pass1

    # {{{ pass 2: join-by-paren

    new_instructions_pass2: list[InstructionBase | str] = []
    insn_buffer = None

    for i, insn in enumerate(instructions):
        if isinstance(insn, InstructionBase):
            if insn_buffer is not None:
                raise LoopyError("cannot join instruction lines "
                        "by paren-like delimiters "
                        "across InstructionBase instance at instructions index %d"
                        % i)

            new_instructions_pass2.append(insn)
        else:
            if insn_buffer is not None:
                insn_buffer = insn_buffer + " " + insn
                if _count_open_paren_symbols(insn_buffer) == 0:
                    new_instructions_pass2.append(insn_buffer)
                    insn_buffer = None

            else:
                if _count_open_paren_symbols(insn) == 0:
                    new_instructions_pass2.append(insn)
                else:
                    insn_buffer = insn

    if insn_buffer is not None:
        raise LoopyError("unclosed paren-like delimiter at end of 'instructions' "
                "while attempting to join lines by paren-like delimiters")

    # }}}

    instructions = new_instructions_pass2
    del new_instructions_pass2

    # one for each parsed_instruction
    inames_to_dup: list[Sequence[tuple[InameStr, InameStr | None]]] = []

    # {{{ pass 3: parsing

    insn_options_stack = [get_default_insn_options_dict()]
    if_predicates_stack: list[dict[str, Any]] = [
            {"predicates": frozenset(),
                "insn_predicates": frozenset()}]

    new_instructions_pass3: list[InstructionBase] = []
    for insn in instructions:
        if isinstance(insn, InstructionBase):
            local_w_inames: InameStrSet = (
                insn_options_stack[-1]["within_inames"])

            if insn.within_inames_is_final:
                if not (local_w_inames <= insn.within_inames):
                    raise LoopyError("non-parsed instruction '%s' without "
                            "inames '%s' (but with final iname dependencies) "
                            "found inside 'for'/'with' block for inames "
                            "'%s'" % (
                                insn.id,
                                ", ".join(local_w_inames - insn.within_inames),
                                local_w_inames))

            else:
                # not final, add inames from current scope
                kwargs = {}
                if insn.id is None:
                    kwargs["id"] = insn_options_stack[-1]["insn_id"]

                insn = insn.copy(
                        within_inames=insn.within_inames | local_w_inames,
                        within_inames_is_final=(
                            # If it's inside a for/with block, then it's
                            # final now.
                            bool(local_w_inames)),
                        depends_on=(
                            (insn.depends_on
                                | insn_options_stack[-1]["depends_on"])
                            if insn_options_stack[-1]["depends_on"] is not None
                            else insn.depends_on),
                        tags=(
                            insn.tags
                            | insn_options_stack[-1]["tags"]),
                        predicates=(
                            insn.predicates
                            | insn_options_stack[-1]["predicates"]),
                        **kwargs)

            norm_tags = _normalize_tags(insn.tags)
            if norm_tags != insn.tags:
                insn = insn.copy(tags=norm_tags)

            new_instructions_pass3.append(insn)
            inames_to_dup.append([])

            del local_w_inames
            continue

        with_options_match = WITH_OPTIONS_RE.match(insn)
        if with_options_match is not None:
            insn_options_stack.append(
                    parse_insn_options(
                        insn_options_stack[-1],
                        with_options_match.group("options")))
            # check for bad options
            check_illegal_options(insn_options_stack[-1], InstructionKind.with_block)
            continue

        for_match = FOR_RE.match(insn)
        if for_match is not None:
            options = insn_options_stack[-1].copy()
            added_inames = frozenset(
                    iname.strip()
                    for iname in for_match.group("inames").split(",")
                    if iname.strip())
            if not added_inames:
                raise LoopyError("'for' without inames encountered")

            options["within_inames"] = (
                    options.get("within_inames", frozenset())
                    | added_inames)
            options["within_inames_is_final"] = True

            insn_options_stack.append(options)
            del options
            continue

        if_match = IF_RE.match(insn)
        if if_match is not None:
            options = insn_options_stack[-1].copy()
            predicate = if_match.group("predicate")
            if not predicate:
                raise LoopyError("'if' without predicate encountered")

            from loopy.symbolic import parse
            predicate = parse(predicate)

            options["predicates"] = (
                    options.get("predicates", frozenset())
                    | frozenset([predicate]))

            insn_options_stack.append(options)

            # add to the if_stack
            if_options = options.copy()
            if_options["insn_predicates"] = options["predicates"]
            if_predicates_stack.append(if_options)
            del options
            del predicate
            continue

        elif_match = ELIF_RE.match(insn)
        else_match = ELSE_RE.match(insn)
        if elif_match is not None or else_match is not None:
            prev_predicates: frozenset[Expression] = (
                    insn_options_stack[-1].get("predicates", frozenset()))
            last_if_predicates: frozenset[Expression] = (
                    if_predicates_stack[-1].get("predicates", frozenset()))
            insn_options_stack.pop()
            if_predicates_stack.pop()

            outer_predicates: frozenset[Expression] = (
                    insn_options_stack[-1].get("predicates", frozenset()))
            last_if_predicates = last_if_predicates - outer_predicates

            if elif_match is not None:
                predicate = elif_match.group("predicate")
                if not predicate:
                    raise LoopyError("'elif' without predicate encountered")
                from loopy.symbolic import parse
                predicate = parse(predicate)

                additional_preds = frozenset([predicate])
                del predicate

            else:
                assert else_match is not None
                if not last_if_predicates:
                    raise LoopyError("'else' without 'if'/'elif' encountered")
                additional_preds = frozenset()

            options = insn_options_stack[-1].copy()
            if_options = insn_options_stack[-1].copy()

            from pymbolic.primitives import LogicalNot
            options["predicates"] = (
                    options.get("predicates", frozenset())
                    | outer_predicates
                    | prev_predicates - last_if_predicates
                    | frozenset(
                        LogicalNot(pred) for pred in last_if_predicates)
                    | additional_preds
                    )
            if_options["predicates"] = additional_preds
            # hold on to this for comparison / stack popping later
            if_options["insn_predicates"] = options["predicates"]

            insn_options_stack.append(options)
            if_predicates_stack.append(if_options)

            del options
            del additional_preds
            del last_if_predicates

            continue

        if insn == "end":
            obj = insn_options_stack.pop()
            # if this object is the end of an if statement
            if obj["predicates"] == if_predicates_stack[-1]["insn_predicates"] and\
                    if_predicates_stack[-1]["insn_predicates"] and\
                    obj["within_inames"] == if_predicates_stack[-1]["within_inames"]:
                if_predicates_stack.pop()
            continue

        insn_match = SPECIAL_INSN_RE.match(insn)
        if insn_match is not None:
            insn, insn_inames_to_dup = parse_special_insn(
                    insn_match.groupdict(), insn_options_stack[-1])
            new_instructions_pass3.append(insn)
            inames_to_dup.append(insn_inames_to_dup)
            continue

        subst_match = SUBST_RE.match(insn)
        if subst_match is not None:
            subst = parse_subst_rule(subst_match.groupdict())
            if subst.name in substitutions:
                raise LoopyError("attempt to redefine substitution rule "
                                 f"'{subst.name}'")
            substitutions[subst.name] = subst
            continue

        insn_match = INSN_RE.match(insn)
        if insn_match is not None:
            insn, insn_inames_to_dup = parse_insn(
                    insn_match.groupdict(), insn_options_stack[-1])
            new_instructions_pass3.append(insn)
            inames_to_dup.append(insn_inames_to_dup)
            continue

        insn_match = EMPTY_LHS_INSN_RE.match(insn)
        if insn_match is not None:
            insn, insn_inames_to_dup = parse_insn(
                    insn_match.groupdict(), insn_options_stack[-1])
            new_instructions_pass3.append(insn)
            inames_to_dup.append(insn_inames_to_dup)
            continue

        raise LoopyError("instruction parse error: %s" % insn)

    if len(insn_options_stack) != 1:
        raise LoopyError("unbalanced number of 'for'/'with' and 'end' "
                "declarations")

    # }}}

    return new_instructions_pass3, inames_to_dup, substitutions

# }}}


# {{{ domain parsing

EMPTY_SET_DIMS_RE = re.compile(r"^\s*\{\s*\:")
SET_DIMS_RE = re.compile(r"^\s*\{\s*\[([a-zA-Z0-9_, ]+)\]\s*\:")


def _find_inames_in_set(dom_str: str) -> set[str]:
    empty_match = EMPTY_SET_DIMS_RE.match(dom_str)
    if empty_match is not None:
        return set()

    match = SET_DIMS_RE.match(dom_str)
    if match is None:
        raise RuntimeError("invalid syntax for domain '%s'" % dom_str)

    return {stripped for iname in match.group(1).split(",")
            if (stripped := iname.strip())}


EX_QUANT_RE = re.compile(r"\bexists\s+([a-zA-Z0-9])\s*\:")


def _find_existentially_quantified_inames(dom_str: str) -> set[str]:
    return {ex_quant.group(1) for ex_quant in EX_QUANT_RE.finditer(dom_str)}


ToSetConvertible: TypeAlias = str | isl.BasicSet | isl.Set | nisl.BasicSet | nisl.Set


def parse_domains(
        domains: ToSetConvertible | Iterable[ToSetConvertible]
    ) -> Sequence[nisl.Set]:
    if isinstance(domains, ToSetConvertible):
        domains = [domains]

    result: list[nisl.Set] = []
    used_inames: set[InameStr] = set()

    for i, dom in enumerate(domains):
        if isinstance(dom, str):
            if not dom.lstrip().startswith("["):
                # i.e. if no parameters are already given
                parameters = (_gather_isl_identifiers(dom)
                        - _find_inames_in_set(dom)
                        - _find_existentially_quantified_inames(dom))
                dom = "[{}] -> {}".format(",".join(sorted(parameters)), dom)

            try:
                dom = nisl.make_set(dom)
            except Exception:
                print("failed to parse domain '%s'" % dom)
                raise
        elif isinstance(dom, isl.Set):
            dom = nisl.to_named(dom)
        elif isinstance(dom, isl.BasicSet):
            dom = nisl.to_named(dom).as_set()
        elif isinstance(dom, nisl.BasicSet):
            dom = dom.as_set()
        elif isinstance(dom, nisl.Set):
            pass
        else:
            raise TypeError(f"unexpected type of domain {i+1} (1-based)")

        for iname in dom.space.set_names:
            if iname in used_inames:
                raise RuntimeError("domain '%s' redefines iname '%s' "
                        "that is part of a previous domain" % (dom, iname))

            used_inames.add(iname)

        result.append(dom)

    if result == []:
        result = [nisl.make_set("{:}")]

    return result

# }}}


# {{{ guess kernel args (if requested)

class IndexRankFinder(CSECachingMapperMixin[None, []], WalkMapper[[]]):
    arg_name: str
    index_ranks: list[int]

    def __init__(self, arg_name: str) -> None:
        self.arg_name = arg_name
        self.index_ranks = []
        WalkMapper.__init__(self)

    @override
    def map_subscript(self, expr: Subscript, /) -> None:
        WalkMapper.map_subscript(self, expr)

        from pymbolic.primitives import Variable
        assert isinstance(expr.aggregate, Variable)

        if expr.aggregate.name == self.arg_name:
            if not isinstance(expr.index, tuple):
                self.index_ranks.append(1)
            else:
                self.index_ranks.append(len(expr.index))

    @override
    def map_common_subexpression_uncached(self, expr: CommonSubexpression, /) -> None:
        if not self.visit(expr):
            return

        self.rec(expr.child)
        self.post_visit(expr)


class ArgumentGuesser:
    domains: Sequence[nisl.Set]
    instructions: Sequence[InstructionBase]
    subst_rules: dict[str, SubstitutionRule]
    temporary_variables: dict[str, TemporaryVariable]
    default_offset: int | type[auto]

    submap: SubstitutionRuleExpander

    all_inames: set[InameStr]
    all_params: set[InameStr]
    all_names: set[str]
    all_written_names: set[str]

    def __init__(self,
                 domains: Sequence[nisl.Set],
                 instructions: Sequence[InstructionBase],
                 temporary_variables: dict[str, TemporaryVariable],
                 subst_rules: dict[str, SubstitutionRule],
                 default_offset: int | type[auto]) -> None:
        self.domains = domains
        self.instructions = instructions
        self.temporary_variables = temporary_variables
        self.subst_rules = subst_rules
        self.default_offset = default_offset

        from loopy.symbolic import SubstitutionRuleExpander
        self.submap = SubstitutionRuleExpander(subst_rules)

        self.all_inames = set()
        for dom in domains:
            self.all_inames.update(dom.space.set_names)

        all_params: set[InameStr] = set()
        for dom in domains:
            all_params.update(dom.space.param_names)
        self.all_params = all_params - self.all_inames

        self.all_names = set()
        self.all_written_names = set()
        from loopy.symbolic import get_dependencies
        for insn in instructions:
            for pred in insn.predicates:
                self.all_names.update(get_dependencies(self.submap(pred)))

            if isinstance(insn, MultiAssignmentBase):
                for assignee_var_name in insn.assignee_var_names():
                    self.all_written_names.add(assignee_var_name)

                self.all_names.update(get_dependencies(
                    self.submap(insn.assignees)))
                self.all_names.update(get_dependencies(
                    self.submap(insn.expression)))

    def find_index_rank(self, name: str) -> int:
        irf = IndexRankFinder(name)

        def run_irf(expr: Expression) -> Expression:
            irf(self.submap(expr))
            return expr

        for insn in self.instructions:
            insn.with_transformed_expressions(run_irf)

        if not irf.index_ranks:
            return 0
        else:
            from pytools import single_valued
            return single_valued(irf.index_ranks)

    def make_new_arg(self, arg_name: str) -> KernelArgument:
        arg_name = arg_name.strip()
        import loopy as lp
        from loopy.kernel.data import ArrayArg, ValueArg

        if arg_name in self.all_params:
            return ValueArg(arg_name)

        if arg_name in self.all_written_names:
            # It's not a temp var, and thereby not a domain parameter--the only
            # other writable type of variable is an argument.

            return ArrayArg(arg_name,
                    shape=lp.auto,
                    offset=self.default_offset,
                    address_space=AddressSpace.GLOBAL)

        irank = self.find_index_rank(arg_name)
        if irank == 0:
            # read-only, no indices
            return ValueArg(arg_name)
        else:
            return ArrayArg(
                    arg_name, shape=lp.auto, offset=self.default_offset,
                    address_space=AddressSpace.GLOBAL)

    def convert_names_to_full_args(
            self,
            kernel_args: Iterable[KernelArgumentLike]
        ) -> Sequence[EllipsisType | Literal["..."] | KernelArgument]:
        new_kernel_args: list[EllipsisType | Literal["..."] | KernelArgument] = []

        for arg in kernel_args:
            if isinstance(arg, str) and arg != "...":
                new_kernel_args.append(self.make_new_arg(arg))
            else:
                new_kernel_args.append(arg)

        return new_kernel_args

    def guess_kernel_args_if_requested(
            self, args: Sequence[EllipsisType | Literal["..."] | KernelArgument]
        ) -> Sequence[KernelArgument]:
        kernel_args: list[KernelArgument] = [
                arg for arg in args
                # Ellipsis is syntactically allowed in Py3.
                if not isinstance(arg, EllipsisType) and arg != "..."]

        if len(args) == len(kernel_args):
            return kernel_args

        # {{{ find names that are *not* arguments

        temp_var_names = set(self.temporary_variables)

        for insn in self.instructions:
            if isinstance(insn, MultiAssignmentBase):
                for assignee_var_name, temp_var_type in zip(
                        insn.assignee_var_names(),
                        insn.temp_var_types, strict=True):
                    if temp_var_type.has_value:
                        temp_var_names.add(assignee_var_name)

        # }}}

        # {{{ find existing and new arg names

        existing_arg_names: set[str] = set()
        existing_arg_names.update(arg.name for arg in kernel_args)

        not_new_arg_names = existing_arg_names | temp_var_names | self.all_inames

        from loopy.kernel.array import ArrayBase
        from loopy.symbolic import get_dependencies

        for arg in kernel_args:
            if isinstance(arg, ArrayBase) and isinstance(arg.shape, tuple):
                self.all_names.update(get_dependencies(arg.shape))

        new_arg_names = (self.all_names | self.all_params) - not_new_arg_names

        # }}}

        kernel_args.extend(self.make_new_arg(arg_name)
                           for arg_name in sorted(new_arg_names))

        return kernel_args

# }}}


# {{{ sanity checking

def check_for_duplicate_names(knl: LoopKernel) -> None:
    name_to_source: dict[str, str] = {}

    def add_name(name: str, source: str) -> None:
        if name in name_to_source:
            raise RuntimeError("invalid %s name '%s'--name already used as "
                    "%s" % (source, name, name_to_source[name]))

        name_to_source[name] = source

    for name in knl.all_inames():
        add_name(name, "iname")
    for arg in knl.args:
        add_name(arg.name, "argument")
    for name in knl.temporary_variables:
        add_name(name, "temporary")
    for name in knl.substitutions:
        add_name(name, "substitution")


def check_for_nonexistent_iname_deps(knl: LoopKernel) -> None:
    for insn in knl.instructions:
        if not set(insn.within_inames) <= knl.all_inames():
            raise ValueError("In instruction '%s': "
                    "cannot force dependency on inames '%s'--"
                    "they don't exist" % (
                        insn.id,
                        ",".join(
                            set(insn.within_inames)-knl.all_inames())))


def check_for_multiple_writes_to_loop_bounds(knl: LoopKernel) -> None:

    domain_parameters: set[str] = set()
    for dom in knl.domains:
        domain_parameters.update(dom.space.param_names)

    temp_var_domain_parameters = domain_parameters & set(knl.temporary_variables)

    wmap = knl.writer_map()
    for tvpar in temp_var_domain_parameters:
        par_writers = wmap[tvpar]
        if len(par_writers) != 1:
            raise RuntimeError("there must be exactly one write "
                    "to data-dependent domain parameter '%s' (found %d)"
                    % (tvpar, len(par_writers)))


def check_written_variable_names(knl: LoopKernel) -> None:
    admissible_vars = (
            {arg.name for arg in knl.args}
            | set(knl.temporary_variables.keys()))

    for insn in knl.instructions:
        for var_name in insn.assignee_var_names():
            if var_name not in admissible_vars:
                raise RuntimeError("variable '%s' not declared or not "
                        "allowed for writing" % var_name)

# }}}


# {{{ expand common subexpressions into assignments

# (prefix, expr, dtype, inames)
AddAssignmentCallable: TypeAlias = """Callable[
    [str | None, Expression, LoopyType | None, AbstractSet[InameStr]],
    str]"""


class CSEToAssignmentMapper(IdentityMapper[["AbstractSet[InameStr]"]]):
    add_assignment: AddAssignmentCallable
    expr_to_var: dict[Expression, Expression]

    def __init__(self, add_assignment: AddAssignmentCallable) -> None:
        self.add_assignment = add_assignment
        self.expr_to_var = {}
        super().__init__()

    @override
    def map_reduction(
            self,
            expr: Reduction, /,
            additional_inames: AbstractSet[InameStr]) -> Expression:
        additional_inames = additional_inames | frozenset(expr.inames)

        return super().map_reduction(expr, additional_inames)

    @override
    def map_common_subexpression(
            self,
            expr: CommonSubexpression, /,
            additional_inames: AbstractSet[InameStr]) -> Expression:
        try:
            return self.expr_to_var[expr.child]
        except KeyError:
            from loopy.symbolic import TypedCSE
            dtype = expr.dtype if isinstance(expr, TypedCSE) else None

            child = self.rec(expr.child, additional_inames)
            from pymbolic.primitives import Variable
            if isinstance(child, Variable):
                return child

            var_name = self.add_assignment(
                    expr.prefix, child, dtype, additional_inames)
            var = Variable(var_name)
            self.expr_to_var[expr.child] = var
            return var


def expand_cses(
        instructions: Sequence[InstructionBase],
        inames_to_dup: Sequence[Sequence[tuple[InameStr, InameStr | None]]],
        cse_prefix: str = "cse_expr"
    ) -> tuple[Sequence[InstructionBase],
               Sequence[Sequence[tuple[InameStr, InameStr | None]]],
               Sequence[TemporaryVariable]]:
    def add_assignment(base_name: str | None,
                       expr: Expression,
                       dtype: LoopyType | None,
                       additional_inames: AbstractSet[InameStr]):
        if base_name is None:
            base_name = "var"

        new_var_name = var_name_gen(base_name)

        import loopy as lp
        from loopy.kernel.data import TemporaryVariable
        new_temp_vars.append(TemporaryVariable(
                name=new_var_name,
                dtype=dtype,
                address_space=lp.auto,
                shape=()))

        from pymbolic.primitives import Variable
        new_insn = Assignment(
                id=None,
                assignee=Variable(new_var_name),
                expression=expr,
                predicates=insn.predicates,
                within_inames=insn.within_inames | additional_inames,
                within_inames_is_final=insn.within_inames_is_final,
                )
        newly_created_insn_ids.add(new_insn.id)
        new_insns.append(new_insn)
        if insn_inames_to_dup:
            raise LoopyError("in-line iname duplication not allowed in "
                    "an instruction containing a tagged common "
                    "subexpression (found in instruction '%s')"
                    % insn)

        new_inames_to_dup.append(insn_inames_to_dup)

        return new_var_name

    cseam = CSEToAssignmentMapper(add_assignment=add_assignment)
    var_name_gen = UniqueNameGenerator(forced_prefix=cse_prefix)

    new_insns: list[InstructionBase] = []
    new_inames_to_dup: list[Sequence[tuple[InameStr, InameStr | None]]] = []

    newly_created_insn_ids: set[str] = set()
    new_temp_vars: list[TemporaryVariable] = []

    for insn, insn_inames_to_dup in zip(instructions, inames_to_dup, strict=True):
        if isinstance(insn, MultiAssignmentBase):
            new_expression = cseam(insn.expression, frozenset[str]())
            if new_expression is not insn.expression:
                new_insns.append(insn.copy(expression=new_expression))
            else:
                new_insns.append(insn)
        else:
            new_insns.append(insn)
        new_inames_to_dup.append(insn_inames_to_dup)

    return new_insns, new_inames_to_dup, new_temp_vars

# }}}


# {{{ add_sequential_dependencies

def add_sequential_dependencies(knl: LoopKernel) -> LoopKernel:
    new_insns: list[InstructionBase] = []
    prev_insn = None
    for insn in knl.instructions:
        depon = insn.depends_on
        if depon is None:
            depon = frozenset()

        if prev_insn is not None:
            depon = depon | frozenset((prev_insn.id,))

        insn = insn.copy(
                depends_on=depon,
                depends_on_is_final=True)

        new_insns.append(insn)

        prev_insn = insn

    return knl.copy(instructions=new_insns)

# }}}


# {{{ temporary variable creation

def create_temporaries(knl: LoopKernel,
                       default_order: str | type[auto] | None) -> LoopKernel:
    new_insns: list[InstructionBase] = []
    new_temp_vars = dict(knl.temporary_variables)

    import loopy as lp

    for insn in knl.instructions:
        if isinstance(insn, MultiAssignmentBase):
            for assignee_name, temp_var_type in zip(
                    insn.assignee_var_names(),
                    insn.temp_var_types, strict=True):
                if not temp_var_type.has_value:
                    continue

                if assignee_name in new_temp_vars:
                    raise RuntimeError("cannot create temporary variable '%s'--"
                            "already exists" % assignee_name)
                if assignee_name in knl.arg_dict:
                    raise RuntimeError("cannot create temporary variable '%s'--"
                            "already exists as argument" % assignee_name)

                logger.debug("%s: creating temporary %s"
                        % (knl.name, assignee_name))

                new_temp_vars[assignee_name] = lp.TemporaryVariable(
                        name=assignee_name,
                        dtype=temp_var_type.value,
                        address_space=lp.auto,
                        base_indices=lp.auto,
                        shape=lp.auto,
                        order=default_order)

            if isinstance(insn, Assignment):
                insn = insn.copy(temp_var_type=Optional())
            else:
                insn = insn.copy(temp_var_types=(Optional(),) * len(insn.assignees))

        new_insns.append(insn)

    return knl.copy(
            instructions=new_insns,
            temporary_variables=new_temp_vars)

# }}}


# {{{ determine shapes of temporaries

def find_access_ranges_of_vars(
        knl: LoopKernel,
        var_names: Collection[str],
        feed_expression: Callable[
            [Callable[[Expression, InameStrSet], Expression]],
            None]
    ) -> dict[str, nisl.Set | None]:
    """Return a mapping from each name in *var_names* to the exact union of
    the logical access ranges of that variable in all expressions supplied
    via *feed_expression*, as a :class:`namedisl.Set` whose set dimensions
    are named by :func:`~loopy.symbolic.get_access_map_storage_names`.
    A value of *None* indicates that no subscripted access was found.

    :raises LoopyError: if the access range of any subscript to one of the
        variables cannot be represented quasi-affinely. No access is silently
        omitted.
    """
    if not var_names:
        return {}

    from loopy.symbolic import BatchedAccessMapMapper, SubstitutionRuleExpander
    submap = SubstitutionRuleExpander(knl.substitutions)

    armap = BatchedAccessMapMapper(knl, var_names)

    def run_through_armap(expr: Expression,
                          inames: InameStrSet) -> Expression:
        armap(submap(expr), inames)
        return expr

    feed_expression(run_through_armap)

    result: dict[str, nisl.Set | None] = {}
    for var_name in var_names:
        bad_subscripts = armap.bad_subscripts[var_name]
        if bad_subscripts:
            raise LoopyError(
                    f"cannot infer the shape of temporary '{var_name}' "
                    "(requested via shape=loopy.auto): the access range of "
                    "subscript(s) "
                    f"{', '.join(repr(str(s)) for s in bad_subscripts)} "
                    "cannot be represented quasi-affinely in terms of the "
                    "loop indices and integer parameters. Specify the shape "
                    "of the temporary explicitly.")

        result[var_name] = armap.get_access_range(var_name)

    return result


def _shape_from_access_range(
        knl: LoopKernel,
        var_name: str,
        access_range: nisl.Set,
        axis_names: Sequence[str],
    ) -> nisl.Set:
    """Turn an access range (in storage axis names) into a logical shape with
    set dimensions *axis_names* that depends only on integer parameters that
    are read-only value arguments."""
    from namedisl import DimType

    from loopy.kernel.shape import canonicalize_shape

    storage_names = get_access_map_storage_names(access_range)
    if len(storage_names) != len(axis_names):
        raise LoopyError(
                f"temporary '{var_name}' is accessed with "
                f"{len(storage_names)} indices, but has {len(axis_names)} "
                f"named axes ({', '.join(axis_names)})")

    # Parameters that are not read-only value arguments (e.g. temporaries
    # occurring in data-dependent loop bounds) cannot occur in a shape.
    # Projecting them out yields the union of the access ranges over all
    # their possible values.
    allowed_params = knl.get_unwritten_value_args()
    shape = access_range
    disallowed = sorted(set(shape.space.param_names) - allowed_params)
    if disallowed:
        shape = shape.project_out(disallowed)

    # Remove parameters that the set does not involve.
    unused_params = sorted(
            pname for pname in shape.space.param_names
            if not shape.involves_dims([pname]))
    if unused_params:
        shape = shape.project_out(unused_params)

    # rename storage axis names to logical axis names (two-phase, to allow
    # for permutations of default names)
    renames = [(s, a) for s, a in zip(storage_names, axis_names, strict=True)
               if s != a]
    if renames:
        if set(axis_names) & set(shape.space.param_names):
            raise LoopyError(
                    f"axis names of temporary '{var_name}' collide with "
                    "parameter names: "
                    f"{sorted(set(axis_names) & set(shape.space.param_names))}")
        tmp = [(s, f"_lpy_tmp_axis_{i}") for i, (s, _) in enumerate(renames)]
        shape = shape.rename_dims(tmp)
        shape = shape.rename_dims([
            (f"_lpy_tmp_axis_{i}", a) for i, (_, a) in enumerate(renames)])

    assert shape.space.dim(DimType.out) == len(axis_names)
    return canonicalize_shape(shape.coalesce(), axis_names)


def _layout_for_inferred_shape(
        knl: LoopKernel,
        tv: TemporaryVariable,
        shape: nisl.Set,
        axis_names: Sequence[str],
    ) -> TemporaryVariable:
    """Return *tv* with the exact inferred logical *shape* and a layout over
    the bounding box of *shape*."""
    from loopy.diagnostic import StaticValueFindingError
    from loopy.kernel.array_value import make_array
    from loopy.kernel.layout import make_c_layout, make_f_layout
    from loopy.kernel.shape import make_shape_from_extents, shape_bounding_box

    try:
        box = shape_bounding_box(shape, axis_names)
    except StaticValueFindingError:
        try:
            box = shape_bounding_box(shape, axis_names, context=shape.params())
        except StaticValueFindingError as e:
            raise LoopyError(
                    f"cannot allocate temporary '{tv.name}': no static "
                    f"bounding box was found for its inferred shape '{shape}' "
                    f"({e}). Specify the shape of the temporary explicitly."
                    ) from e

    origins = [o for o, _ in box]
    extents = [e for _, e in box]

    req = tv.layout_request
    order = "C" if req is None else req.order
    plain_request = req is None or (
            req.dim_tags is None
            and req.strides is None
            and req.storage_shape is None
            and req.offset in (0, None)
            and (order is None or (isinstance(order, str) and order in "cCfF")))

    if plain_request:
        make_layout = (make_f_layout
                       if isinstance(order, str) and order in "fF"
                       else make_c_layout)
        layout = make_layout(axis_names, extents, origins)
    else:
        # A legacy layout request (dim tags, strides, ...): let the legacy
        # machinery build the layout over the bounding box, then put back the
        # exact shape.
        boxed = tv.copy(shape=tuple(extents), base_indices=tuple(origins))
        if boxed.array.layout is auto:
            raise LoopyError(
                    f"temporary '{tv.name}': cannot construct a layout for "
                    f"inferred shape '{shape}' from the layout request "
                    f"{req}. Specify the shape of the temporary explicitly.")
        layout = boxed.array.layout

    box_set = make_shape_from_extents(extents, axis_names, origins)
    if not (box_set & shape.params()) <= shape:
        warn_with_kernel(knl, "temp_layout_overapproximates_shape",
                f"the layout of temporary '{tv.name}' allocates a bounding "
                f"box ('{box_set}') that strictly contains its inferred "
                f"logical shape ('{shape}'). Some allocated elements will "
                "never be accessed.")

    return tv.copy(
            array=make_array(shape, layout=layout, axis_names=axis_names),
            layout_request=None)


def determine_shapes_of_temporaries(knl: LoopKernel) -> LoopKernel:
    """Infer the logical shapes (and, if needed, layouts) of temporaries with
    ``shape=loopy.auto``.

    The inferred shape is the exact union of the logical access ranges of the
    temporary. Its layout (unless otherwise requested) is a C layout over the
    bounding box of that union, with origins at the box's lower bounds.
    """
    vars_needing_shape_inference: set[str] = set()
    scalar_vars: set[str] = set()

    for tv in knl.temporary_variables.values():
        if tv.array.shape is auto:
            vars_needing_shape_inference.add(tv.name)

    from pymbolic.primitives import Variable

    from loopy.kernel.instruction import Assignment
    for insn in knl.instructions:
        # If there's an assignment to a var without a subscript
        # then assume that the variable is a scalar.
        # This is beneficial if afterwards there's no vars
        # needing shape inference
        if isinstance(insn, Assignment) and isinstance(insn.assignee, Variable):
            vars_needing_shape_inference.discard(insn.assignee.name)
            scalar_vars.add(insn.assignee.name)

    def feed_all_expressions(
            receiver: Callable[[Expression, InameStrSet], Expression]
        ) -> None:
        for insn in knl.instructions:
            insn.with_transformed_expressions(
                    lambda expr: receiver(expr, insn.within_inames))  # ruff:ignore[function-uses-loop-variable]

    var_to_access_range = find_access_ranges_of_vars(
                knl, vars_needing_shape_inference, feed_all_expressions)

    new_temp_vars: dict[str, TemporaryVariable] = {}
    changed = False

    for tv in knl.temporary_variables.values():
        if tv.array.shape is auto:
            access_range = (None if tv.name in scalar_vars
                            else var_to_access_range[tv.name])
            if access_range is None:
                # no subscripted access: a scalar
                tv = tv.copy(shape=())
            else:
                if tv.array.axis_order is not auto:
                    axis_names = tv.array.axis_names
                else:
                    axis_names = tuple(get_access_map_storage_names(access_range))
                shape = _shape_from_access_range(
                        knl, tv.name, access_range, axis_names)
                tv = _layout_for_inferred_shape(knl, tv, shape, axis_names)
            changed = True
        new_temp_vars[tv.name] = tv

    if not changed:
        return knl

    return knl.copy(temporary_variables=new_temp_vars)

# }}}


# {{{ guess argument shapes

def guess_arg_shape_if_requested(kernel: LoopKernel,
                                 default_order: str | type[auto] | None) -> LoopKernel:
    new_args: list[KernelArgument] = []

    import loopy as lp
    from loopy.kernel.array import ArrayBase
    from loopy.kernel.tools import guess_var_shape

    var_names = [
        arg.name for arg in kernel.args
        if isinstance(arg, ArrayBase) and arg.array.shape is lp.auto]

    shapes = guess_var_shape(kernel, var_names) if var_names else []

    count = 0
    for arg in kernel.args:
        if isinstance(arg, ArrayBase) and arg.array.shape is lp.auto:
            shape = shapes[count]
            count = count + 1
            arg = arg.copy(shape=shape)

        new_args.append(arg)

    return kernel.copy(args=new_args)

# }}}


# {{{ apply default_order to args

def apply_default_order_to_args(kernel: LoopKernel,
                                default_order: str | type[auto] | None) -> LoopKernel:
    from loopy.kernel.array import ArrayBase

    processed_args: list[KernelArgument] = []
    for arg in kernel.args:
        if (isinstance(arg, ArrayBase)
                and arg.layout_request is None
                and arg.array.layout is not auto):
            # explicit layout given: nothing to default
            pass
        elif isinstance(arg, ArrayBase):
            if default_order in ["c", "f", "C", "F"]:
                if arg.dim_tags is None:
                    arg = arg.copy(order=default_order)
                else:
                    # leave them the way they are
                    pass
            elif default_order is auto:
                if arg.dim_tags is None and arg.shape is not None:
                    assert arg.shape is not auto
                    arg = arg.copy(
                            dim_tags=tuple(
                                FixedStrideArrayDimTag(auto)
                                for i in range(len(arg.shape))))
                    arg = arg.copy(
                            dim_tags=tuple(
                                FixedStrideArrayDimTag(auto)
                                if isinstance(dim_tag, FixedStrideArrayDimTag)
                                else dim_tag
                                for dim_tag in arg.dim_tags))
            else:
                raise ValueError("unexpected value for default_order: "
                                 f"'{default_order}'")

        processed_args.append(arg)

    return kernel.copy(args=processed_args)

# }}}


# {{{ resolve instruction dependencies

WILDCARD_SYMBOLS = "*?["


def _is_wildcard(s: str) -> bool:
    return any(c in s for c in WILDCARD_SYMBOLS)


def _resolve_dependencies(
        what: str,
        knl: LoopKernel,
        insn: InstructionBase,
        deps: Collection[str | MatchExpressionBase]) -> frozenset[str]:
    from loopy.match import MatchExpressionBase
    from loopy.transform.instruction import find_instructions

    new_deps: list[str] = []

    for dep in deps:
        found_any = False

        if isinstance(dep, MatchExpressionBase):
            for new_dep in find_instructions(knl, dep):
                if new_dep.id != insn.id:
                    new_deps.append(new_dep.id)
                    found_any = True
        elif _is_wildcard(dep):
            from fnmatch import fnmatchcase
            for other_insn in knl.instructions:
                if other_insn.id != insn.id and fnmatchcase(other_insn.id, dep):
                    new_deps.append(other_insn.id)
                    found_any = True
        else:
            if dep in knl.id_to_insn:
                new_deps.append(dep)
                found_any = True

        if not found_any and knl.options.check_dep_resolution:
            raise LoopyError("instruction '%s' declared %s on '%s', "
                    "which did not resolve to any instruction present in the "
                    "kernel '%s'. Set the kernel option 'check_dep_resolution'"
                    "to False to disable this check."
                    % (insn.id, what, dep, knl.name))

    for dep_id in new_deps:
        if dep_id not in knl.id_to_insn:
            raise LoopyError("instruction '%s' depends on instruction id '%s', "
                    "which was not found" % (insn.id, dep_id))

    return frozenset(new_deps)


def resolve_dependencies(knl: LoopKernel) -> LoopKernel:
    new_insns: list[InstructionBase] = []

    for insn in knl.instructions:
        depends_on = _resolve_dependencies(
                "a dependency", knl, insn, insn.depends_on)
        no_sync_with = frozenset(
                (resolved_insn_id, nosync_scope)
                for nosync_dep, nosync_scope in insn.no_sync_with
                for resolved_insn_id in
                _resolve_dependencies("nosync", knl, insn, (nosync_dep,)))

        if depends_on == insn.depends_on and no_sync_with == insn.no_sync_with:
            new_insn = insn
        else:
            new_insn = insn.copy(depends_on=depends_on, no_sync_with=no_sync_with)

        new_insns.append(new_insn)

    return knl.copy(instructions=new_insns)

# }}}


# {{{ add used inames deps

def add_used_inames(knl: LoopKernel) -> LoopKernel:
    new_insns: list[InstructionBase] = []

    for insn in knl.instructions:
        deps = insn.read_dependency_names() | insn.write_dependency_names()
        iname_deps = deps & knl.all_inames()

        new_within_inames = insn.within_inames | iname_deps

        if new_within_inames != insn.within_inames:
            insn = insn.copy(within_inames=new_within_inames)

        new_insns.append(insn)

    return knl.copy(instructions=new_insns)

# }}}


# {{{ add inferred iname deps

def add_inferred_inames(knl: LoopKernel) -> LoopKernel:
    from loopy.kernel.tools import find_all_insn_inames
    insn_inames = find_all_insn_inames(knl)

    instructions: list[InstructionBase] = []
    for insn in knl.instructions:
        new_within_inames = insn_inames[insn.id]
        if new_within_inames != insn.within_inames:
            insn = insn.copy(within_inames=new_within_inames)
        instructions.append(insn)

    return knl.copy(instructions=instructions)

# }}}


# {{{ apply single-writer heuristic

@for_each_kernel
def apply_single_writer_dependency_heuristic(
        kernel: LoopKernel, *,
        warn_if_used: bool = True,
        error_if_used: bool = False) -> LoopKernel:
    logger.debug("%s: default deps" % kernel.name)

    from loopy.transform.subst import expand_subst
    expanded_kernel = expand_subst(kernel)

    writer_map = kernel.writer_map()

    arg_names = {arg.name for arg in kernel.args}

    var_names = arg_names | set(kernel.temporary_variables.keys())

    dep_map = {
            insn.id: insn.read_dependency_names() & var_names
            for insn in expanded_kernel.instructions}

    changed = False
    new_insns: list[InstructionBase] = []
    for insn in kernel.instructions:
        if not insn.depends_on_is_final:
            auto_deps: set[str] = set()

            # {{{ add automatic dependencies

            all_my_var_writers = set()
            for var in dep_map[insn.id]:
                var_writers = writer_map.get(var, set())
                all_my_var_writers |= var_writers

                if not var_writers and var not in arg_names:
                    tv = kernel.temporary_variables[var]
                    if tv.initializer is None:
                        warn_with_kernel(kernel, "read_no_write(%s)" % var,
                                "temporary variable '%s' is read, but never written."
                                % var)

                if len(var_writers) == 1:
                    auto_deps.update(var_writers - {insn.id})

            # }}}

            depends_on = insn.depends_on
            # depends_on *can* be None here. The type annotations encode post-creation
            # invariants, rather than the state during creation. Ideally, we would
            # split those two types.
            if depends_on is None:
                depends_on = frozenset()

            new_deps = frozenset(auto_deps) | depends_on

            if new_deps != depends_on:
                msg = (
                    "The single-writer dependency heuristic added dependencies "
                    "on instruction ID(s) '%s' to instruction ID '%s' after "
                    "kernel creation is complete. This is deprecated and "
                    "may stop working in the future. "
                    "To fix this, ensure that instruction dependencies "
                    "are added/resolved as soon as possible, ideally at kernel "
                    "creation time."
                    % (", ".join(new_deps - depends_on), insn.id))
                if warn_if_used:
                    warn_with_kernel(kernel, "single_writer_after_creation", msg)
                if error_if_used:
                    raise LoopyError(msg)

                insn = insn.copy(depends_on=new_deps)
                changed = True

        new_insns.append(insn)

    if changed:
        return kernel.copy(instructions=new_insns)
    else:
        return kernel

# }}}


# {{{ slice to sub array ref

SliceParts: TypeAlias = """tuple[
    ArithmeticExpression, ArithmeticExpression, int
]"""


def normalize_slice_params(
        slice: Slice,
        dimension_length: ArithmeticExpression,
    ) -> SliceParts:
    """
    Returns the normalized slice parameters ``(start, stop, step)``.

    :arg slice: An instance of :class:`pymbolic.primitives.Slice`.
    :arg dimension_length: Length of the axis being sliced.
    """

    assert isinstance(slice, Slice)
    start, stop, step = slice.start, slice.stop, slice.step

    # {{{ defaulting parameters

    if step is None:
        step = 1

    if not isinstance(step, int):
        raise ValueError("step must be an integer")

    if step == 0:
        raise LoopyError("Slice cannot have 0 step size.")

    if start is None:
        start = 0 if step > 0 else dimension_length - 1

    if stop is None:
        stop = dimension_length if step > 0 else -1

    # }}}

    if not is_integer(step):
        raise LoopyError("Non-integral step sizes lead to non-affine domains =>"
                         " not supported")

    return start, stop, step


class SliceToInameReplacer(IdentityMapper[[]]):
    """
    Converts slices to instances of :class:`loopy.symbolic.SubArrayRef`.

    .. attribute:: var_name_gen

        Variable name generator, in order to generate unique inames within the
        kernel domain.

    .. attribute:: knl

        An instance of :class:`loopy.LoopKernel`

    .. attribute:: subarray_ref_bounds

        A :class:`list` (one entry for each :class:`SubArrayRef` to be created)
        of :class:`dict` instances to store the slices encountered in the
        expressions as a mapping from ``iname`` to a tuple of ``(start, stop,
        step)``, which describes the boxy (i.e. affine) constraints imposed on
        the ``iname`` by the corresponding slice notation its intended to
        replace.
    """
    subarray_ref_bounds: list[dict[str, SliceParts]]
    knl: LoopKernel
    var_name_gen: UniqueNameGenerator

    def __init__(self, knl: LoopKernel) -> None:
        self.subarray_ref_bounds = []
        self.knl = knl
        self.var_name_gen = knl.get_var_name_generator()
        super().__init__()

    @override
    def map_subscript(self, expr: Subscript, /) -> Expression:
        subscript_iname_bounds: dict[str, SliceParts] = {}

        assert isinstance(expr.aggregate, Variable)

        new_index: list[ArithmeticExpression] = []
        swept_inames: list[Variable] = []
        for i, index in enumerate(expr.index_tuple):
            if isinstance(index, Slice):
                unique_var_name = self.var_name_gen(based_on="i")
                if expr.aggregate.name in self.knl.arg_dict:
                    shape = self.knl.arg_dict[expr.aggregate.name].shape
                else:
                    assert expr.aggregate.name in self.knl.temporary_variables
                    shape = self.knl.temporary_variables[expr.aggregate.name].shape

                if shape is None or shape[i] is None:
                    raise LoopyError(
                            "Slice notation is only supported for "
                            "variables whose shapes are known at creation time "
                            f"-- maybe add the shape for '{expr.aggregate.name}'.")

                domain_length = shape[i]
                start, stop, step = normalize_slice_params(index, domain_length)
                subscript_iname_bounds[unique_var_name] = (start, stop, step)
                new_index.append(start+step*Variable(unique_var_name))
                swept_inames.append(Variable(unique_var_name))
            else:
                new_index.append(index)

        if swept_inames:
            self.subarray_ref_bounds.append(subscript_iname_bounds)
            result = SubArrayRef(tuple(swept_inames), Subscript(
                self.rec(expr.aggregate),
                self.rec(tuple(new_index))))
        else:
            result = super().map_subscript(expr)

        return result

    @override
    def map_call(self, expr: Call, /) -> Expression:
        def _convert_array_to_slices(arg: Expression) -> Expression:
            # FIXME: We do not support something like A[1] should point to the
            # second row if 'A' is 3 x 3 array.
            if isinstance(arg, Variable):
                if (arg.name in self.knl.temporary_variables):
                    if self.knl.temporary_variables[arg.name].shape in (auto, None):
                        # do not convert arrays with unknown shapes to slices.
                        # (If an array of unknown shape was passed in error, will be
                        # caught and raised during preprocessing).
                        array_arg_shape = ()
                    else:
                        array_arg_shape = (
                                self.knl.temporary_variables[arg.name].shape)
                elif arg.name in self.knl.arg_dict:
                    if isinstance(self.knl.arg_dict[arg.name], ValueArg):
                        array_arg_shape = ()
                    else:

                        if self.knl.arg_dict[arg.name].shape in (auto, None):
                            # do not convert arrays with unknown shapes to slices.
                            # (If an array of unknown shape was passed in error, will
                            # be caught and raised during preprocessing).
                            array_arg_shape = ()
                        else:
                            array_arg_shape = (
                                    self.knl.arg_dict[arg.name].shape)
                else:
                    # arg could be either an iname or a "mangled symbol"
                    array_arg_shape = ()

                if array_arg_shape != ():
                    return Subscript(arg, tuple(Slice(())
                                                for _ in array_arg_shape))
            return arg

        return Call(expr.function,
                    tuple(self.rec(_convert_array_to_slices(par))
                          for par in expr.parameters))

    @override
    def map_call_with_kwargs(self, expr: CallWithKwargs, /) -> Expression:
        # See: https://github.com/inducer/loopy/pull/323
        raise NotImplementedError

    def get_iname_domain_as_isl_set(self) -> Sequence[nisl.Set]:
        """
        Returns the extra domain constraints imposed by the slice inames,
        recorded in :attr:`iname_domains`.
        """
        subarray_ref_domains: list[nisl.Set] = []
        for sar_bounds in self.subarray_ref_bounds:

            from loopy.symbolic import get_dependencies
            args_as_params_for_domains: set[str] = set()
            for slice_ in sar_bounds.values():
                args_as_params_for_domains |= get_dependencies(slice_)

            space = nisl.Space.from_names(
                param=args_as_params_for_domains,
                out=sar_bounds)

            iname_set = nisl.Set.universe(space)
            v = iname_set.var_pw_affs

            for iname, (start, stop, step) in sar_bounds.items():
                start_pw = pwaff_from_expr(v, start)
                stop_pw = pwaff_from_expr(v, stop)
                if step > 0:
                    slab = (
                        (step*v[iname]).where(">=", 0)
                        & (step*v[iname]).where("<", stop_pw - start_pw)
                    )
                elif step < 0:
                    slab = (
                        (-step*v[iname]).where(">=", 0)
                        & (-step*v[iname]).where("<", start_pw - stop_pw)
                    )
                else:
                    raise ValueError("step must be nonzero in subarray ref")
                iname_set = iname_set & slab
            subarray_ref_domains.append(iname_set)

        return subarray_ref_domains


def realize_slices_array_inputs_as_sub_array_refs(kernel: LoopKernel) -> LoopKernel:
    """
    Returns a kernel with the instances of :class:`pymbolic.primitives.Slice`
    encountered in expressions replaced as `loopy.symbolic.SubArrayRef`.
    """
    slice_replacer = SliceToInameReplacer(kernel)
    new_insns = [insn.with_transformed_expressions(slice_replacer)
                for insn in kernel.instructions]

    return kernel.copy(
            domains=[
                *kernel.domains,
                *slice_replacer.get_iname_domain_as_isl_set()],
            instructions=new_insns)

# }}}


# {{{ make_function

def make_function(
            domains: str | Sequence[str | nisl.Set],
            instructions: Sequence[InstructionBase | SubstitutionRule | str] | str,
            kernel_data: (
                Sequence[str | EllipsisType | KernelArgument | TemporaryVariable]
                | str) = (...,),
            *,
            temporary_variables: Mapping[str, TemporaryVariable] | None = None,
            substitutions: Mapping[str, SubstitutionRule] | None = None,
            preambles: Sequence[tuple[str, str]] | None = (),
            preamble_generators: Sequence[PreambleGenerator] = (),
            default_order: Literal["C", "F"] | type[auto] = "C",
            default_offset: Literal[0] | type[auto] | None = None,
            symbol_manglers: Sequence[SymbolMangler] = (),
            assumptions: nisl.Set | str | None = "",
            silenced_warnings: str | Sequence[str] = (),
            options: str | Options = "",
            target: TargetBase | None = None,
            seq_dependencies: bool = False,
            fixed_parameters: Mapping[str, int | float] | None = None,
            lang_version: tuple[str | int, ...] | None = None,
            index_dtype: DTypeLike | None = None,
            tags: ToTagSetConvertible = None,
            name: str | None = None,
            loop_priority: frozenset[tuple[InameStr, ...]] | None = None,
            iname_slab_increments: Mapping[InameStr, tuple[int, int]] | None = None,
            applied_iname_rewrites: Sequence[Mapping[InameStr, Expression]] = (),
        ) -> TranslationUnit:
    """User-facing kernel creation entrypoint.

    :arg domains:

        A list of set instances
        representing the :ref:`domain-tree`. May also be a list of strings
        which will be parsed into such instances according to :ref:`isl-syntax`.

    :arg instructions:

        A list of :class:`Assignment` (or other :class:`InstructionBase`
        subclasses), possibly intermixed with instances of
        :class:`SubstitutionRule`. This same list may also contain strings
        which will be parsed into such objects using the
        :ref:`assignment-syntax` and the :ref:`subst-rule-syntax`.  May also be
        a single multi-line string which will be split into lines and then
        parsed.

    :arg kernel_data:

        A list of :class:`ValueArg`, :class:`ArrayArg`, ... (etc.) instances.
        The order of these arguments determines the order of the arguments
        to the generated kernel.

        May also contain :class:`TemporaryVariable` instances(which do not
        give rise to kernel-level arguments).

        The ellipsis ``...`` may be passed as one of the entries
        of the list, in which case loopy will infer names, shapes,
        and types of arguments from the kernel code. It is
        possible to just pass the list ``[...]`` (the default), in which case
        all arguments are inferred.

        As an additional option, each argument may be specified as just a name
        (a string). This is useful to specify argument ordering. All other
        characteristics of the named arguments are inferred.

    The following keyword arguments are recognized:

    :arg preambles: a list of (tag, code) tuples that identify preamble
        snippets.
        Each tag's snippet is only included once, at its first occurrence.
        The preambles will be inserted in order of their tags.
    :arg preamble_generators: a list of functions of signature
        (seen_dtypes, seen_functions) where seen_functions is a set of
        (name, c_name, arg_dtypes), generating extra entries for *preambles*.
    :arg default_order: "C" (default), "F" or :class:`loopy.auto`.
        The default memory layout of arrays that are not explicitly
        specified. If :class:`loopy.auto`, variables for strides are
        automatically created.
    :arg default_offset: 0 or :class:`loopy.auto`. The default value of
        *offset* in :attr:`ArrayArg` for guessed arguments.
        Defaults to 0.
    :arg symbol_manglers: list of functions of signature (name) returning
        a tuple (result_dtype, c_name), where c_name is the C-level symbol to
        be evaluated.
    :arg assumptions: same as argument of :func:`loopy.assume`.
    :arg silenced_warnings: a list (or semicolon-separated string) or warnings
        to silence
    :arg options: an instance of :class:`loopy.Options` or an equivalent
        string representation
    :arg target: an instance of :class:`loopy.TargetBase`, or *None*,
        to use the default target.
    :arg seq_dependencies: If *True*, dependencies that sequentially
        connect the given *instructions* will be added. Defaults to
        *False*.
    :arg fixed_parameters: A dictionary of *name*/*value* pairs, where *name*
        will be fixed to *value*. *name* may refer to :ref:`domain-parameters`
        or :ref:`arguments`. See also :func:`loopy.fix_parameters`.

    :arg lang_version: The language version against which the kernel was
        written, a tuple. To ensure future compatibility, copy the current value of
        :data:`loopy.MOST_RECENT_LANGUAGE_VERSION` and pass that value.

        (If you just pass :data:`loopy.MOST_RECENT_LANGUAGE_VERSION` directly,
        breaking language changes *will* apply to your kernel without asking,
        likely breaking your code.)

        If not given, this value defaults to version **(2018, 2)** and
        a warning will be issued.

        To set the kernel version for all :mod:`loopy` kernels in a (Python) source
        file, you may simply say::

            from loopy.version import LOOPY_USE_LANGUAGE_VERSION_2018_2

        If *lang_version* is not explicitly given, that version value will be used.

        See also :ref:`language-versioning`.

    .. versionchanged:: 2017.2.1

        *lang_version* added.

    .. versionchanged:: 2017.2

        *fixed_parameters* added.

    .. versionchanged:: 2016.3

        *seq_dependencies* added.
    """

    creation_plog = ProcessLogger(
            logger, f"{name or '(unnamed)'}%s: instantiate")

    if target is None:
        from loopy import _DEFAULT_TARGET
        assert _DEFAULT_TARGET is not None
        target = _DEFAULT_TARGET()

    if temporary_variables is None:
        temporary_variables = {}
    if fixed_parameters is None:
        fixed_parameters = {}
    if loop_priority is None:
        loop_priority = frozenset()
    if substitutions is None:
        substitutions = {}
    if default_offset is None:
        default_offset = 0
    if iname_slab_increments is None:
        iname_slab_increments = constantdict()
    if preambles is None:
        preambles = ()

    if name is None:
        from loopy.kernel import LoopKernel
        name = LoopKernel.name

    from loopy.options import make_options
    options = make_options(options)

    # {{{ handle kernel language version

    import loopy.version as v
    from loopy.version import LANGUAGE_VERSION_SYMBOLS
    version_to_symbol = {
            getattr(v, lvs): lvs
            for lvs in LANGUAGE_VERSION_SYMBOLS}

    if lang_version is None:
        # {{{ peek into caller's module to look for LOOPY_KERNEL_LANGUAGE_VERSION

        # This *is* gross. But it seems like the right thing interface-wise.
        import inspect

        # FIXME: currentframe() can return None? (according to the docs, this
        # is a cpython implementation detail that is not guaranteed to be available
        # on other interpreters)
        if inspect.currentframe().f_back.f_code.co_name == "make_kernel":
            # if caller is "make_kernel", read globals from make_kernel's caller
            caller_globals = inspect.currentframe().f_back.f_back.f_globals
        else:
            caller_globals = inspect.currentframe().f_back.f_globals

        for ver_sym in LANGUAGE_VERSION_SYMBOLS:
            try:
                lang_version = caller_globals[ver_sym]
                break
            except KeyError:
                pass

        # }}}

        if lang_version is None:
            from warnings import warn

            from loopy.diagnostic import LoopyWarning
            from loopy.version import (
                FALLBACK_LANGUAGE_VERSION,
                MOST_RECENT_LANGUAGE_VERSION,
            )
            warn("'lang_version' was not passed to make_function(). "
                    "To avoid this warning, pass "
                    f"lang_version={MOST_RECENT_LANGUAGE_VERSION} in this invocation. "
                    "(Or say 'from loopy.version import "
                    f"{version_to_symbol[MOST_RECENT_LANGUAGE_VERSION]}' in "
                    "the global scope of the calling frame.)",
                    LoopyWarning, stacklevel=2)

            lang_version = FALLBACK_LANGUAGE_VERSION

    if lang_version not in version_to_symbol:
        raise LoopyError(f"Language version '{lang_version}' is not known.")

    # }}}

    if isinstance(silenced_warnings, str):
        silenced_warnings = silenced_warnings.split(";")

    # {{{ separate temporary variables and arguments, take care of names with commas

    if isinstance(kernel_data, str):
        kernel_data = kernel_data.split(",")

    kernel_args: Sequence[KernelArgumentLike] = []
    temporary_variables = dict(temporary_variables)
    for dat in kernel_data:
        if isinstance(dat, (EllipsisType, str)):
            kernel_args.append(dat)
            continue

        for arg_name in dat.name.split(","):
            arg_name = arg_name.strip()
            if not arg_name:
                continue

            my_dat = dat.copy(name=arg_name)
            if isinstance(my_dat, TemporaryVariable):
                assert isinstance(dat, TemporaryVariable)
                temporary_variables[my_dat.name] = dat
            else:
                kernel_args.append(my_dat)

    del kernel_data

    # }}}

    instructions, inames_to_dup, inline_substitutions = parse_instructions(instructions)

    instructions, inames_to_dup, cse_temp_vars = expand_cses(
            instructions, inames_to_dup)
    for tv in cse_temp_vars:
        temporary_variables[tv.name] = tv
    del cse_temp_vars

    parsed_domains = parse_domains(domains)

    for domain in parsed_domains:
        assert domain._obj.get_ctx() == isl.DEFAULT_CONTEXT

    # }}}

    from loopy.kernel import _get_inames_from_domains
    from loopy.kernel.data import Iname
    inames = {name: Iname(name, frozenset())
              for name in _get_inames_from_domains(parsed_domains)}

    substitutions = constantdict(substitutions)
    for sname, rule in inline_substitutions.items():
        if sname in substitutions:
            raise LoopyError(f"substitution rule '{sname}' declared both in-line "
                             "and via substitutions argument")

        substitutions = substitutions.set(sname, rule)

    arg_guesser = ArgumentGuesser(parsed_domains, instructions,
            temporary_variables, substitutions,
            default_offset)

    kernel_args = arg_guesser.convert_names_to_full_args(kernel_args)
    kernel_args = arg_guesser.guess_kernel_args_if_requested(kernel_args)

    from pytools.tag import check_tag_uniqueness, normalize_tags
    tags = check_tag_uniqueness(normalize_tags(tags))

    from loopy.types import to_loopy_type
    norm_index_dtype = to_loopy_type(
                                    np.int32 if index_dtype is None else index_dtype)
    assert isinstance(norm_index_dtype, NumpyType)

    if not isinstance(preambles, tuple):
        preambles = tuple(preambles)

    if not isinstance(preamble_generators, tuple):
        preamble_generators = tuple(preamble_generators)

    from loopy.kernel import LoopKernel
    knl = LoopKernel(parsed_domains, instructions, kernel_args,
            temporary_variables=temporary_variables,
            substitutions=substitutions,
            silenced_warnings=frozenset(silenced_warnings),
            options=options,
            target=target,
            tags=tags,
            inames=inames,
            assumptions=nisl.Set.universe(nisl.Space.from_names(param=[], out=[])),
            index_dtype=norm_index_dtype,
            preambles=preambles,
            preamble_generators=preamble_generators,
            symbol_manglers=symbol_manglers,
            name=name,
            iname_slab_increments=constantdict(iname_slab_increments),
            applied_iname_rewrites=applied_iname_rewrites,
            )

    if assumptions is None:
        pass
    elif isinstance(assumptions, (str, nisl.Set, isl.Set, isl.BasicSet)):
        from loopy.transform.parameter import assume
        knl = assume(knl, assumptions)
    else:
        raise TypeError("unexpected type of 'assumptions'")

    from loopy.transform.instruction import uniquify_instruction_ids
    knl = uniquify_instruction_ids(knl)

    from loopy.check import check_for_duplicate_insn_ids
    check_for_duplicate_insn_ids(knl)

    if seq_dependencies:
        knl = add_sequential_dependencies(knl)

    assert len(knl.instructions) == len(inames_to_dup)

    check_for_nonexistent_iname_deps(knl)

    knl = create_temporaries(knl, default_order)

    # convert slices to iname domains
    knl = realize_slices_array_inputs_as_sub_array_refs(knl)

    # -------------------------------------------------------------------------
    # Ordering dependency:
    # -------------------------------------------------------------------------
    # Must create temporaries before inferring inames (because those temporaries
    # mediate dependencies that are then used for iname propagation.)
    # Must create temporaries before fixing parameters.
    # -------------------------------------------------------------------------
    knl = add_used_inames(knl)
    # NOTE: add_inferred_inames will be phased out and throws warnings if it
    # does something.
    knl = add_inferred_inames(knl)
    from loopy.transform.parameter import fix_parameters
    knl = fix_parameters(knl, within=None, **fixed_parameters)

    # -------------------------------------------------------------------------
    # Ordering dependency:
    # -------------------------------------------------------------------------
    # Must duplicate inames after adding all the inames to the instructions.
    # To duplicate an iname "i" in statement "S", lp.duplicate requires that
    # the statement "S" be nested within the iname "i".
    # -------------------------------------------------------------------------
    from loopy import duplicate_inames
    from loopy.match import Id
    for insn, insn_inames_to_dup in zip(knl.instructions, inames_to_dup, strict=True):
        for old_iname, new_iname in insn_inames_to_dup:
            knl = duplicate_inames(knl, old_iname,
                    within=Id(insn.id), new_inames=new_iname)
            new_insn = knl.id_to_insn[insn.id]
            assert old_iname not in (
                new_insn.within_inames
                | new_insn.reduction_inames()
                | new_insn.sub_array_ref_inames()
            )

    # -------------------------------------------------------------------------
    # Ordering dependency:
    # -------------------------------------------------------------------------
    # Must infer inames before determining shapes.
    # -------------------------------------------------------------------------
    knl = determine_shapes_of_temporaries(knl)

    knl = guess_arg_shape_if_requested(knl, default_order)
    knl = apply_default_order_to_args(knl, default_order)
    knl = resolve_dependencies(knl)
    knl = apply_single_writer_dependency_heuristic(knl, warn_if_used=False)

    # -------------------------------------------------------------------------
    # Ordering dependency:
    # -------------------------------------------------------------------------
    # Must create temporaries before checking for writes to temporary variables
    # that are domain parameters.
    # -------------------------------------------------------------------------

    check_for_multiple_writes_to_loop_bounds(knl)
    check_for_duplicate_names(knl)
    check_written_variable_names(knl)

    from loopy.kernel.tools import infer_args_are_input_output
    knl = infer_args_are_input_output(knl)

    creation_plog.done()

    from loopy.translation_unit import make_program
    return make_program(knl)

# }}}


# {{{ make_kernel

def make_kernel(
            domains: str | Sequence[str | nisl.Set],
            instructions: Sequence[InstructionBase | SubstitutionRule | str] | str,
            kernel_data: (
                Sequence[str | EllipsisType | KernelArgument | TemporaryVariable]
                | str) = (...,),
            *,
            temporary_variables: Mapping[str, TemporaryVariable] | None = None,
            substitutions: Mapping[str, SubstitutionRule] | None = None,
            preambles: Sequence[tuple[str, str]] | None = (),
            preamble_generators: Sequence[PreambleGenerator] = (),
            default_order: Literal["C", "F"] | type[auto] = "C",
            default_offset: Literal[0] | type[auto] | None = None,
            symbol_manglers: Sequence[SymbolMangler] = (),
            assumptions: nisl.Set | str | None = "",
            silenced_warnings: str | Sequence[str] = (),
            options: str | Options = "",
            target: TargetBase | None = None,
            seq_dependencies: bool = False,
            fixed_parameters: Mapping[str, int | float] | None = None,
            lang_version: tuple[str | int, ...] | None = None,
            name: str | None = None,
            tags: ToTagSetConvertible = None,
            index_dtype: DTypeLike | None = None,
            loop_priority: frozenset[tuple[InameStr, ...]] | None = None,
            iname_slab_increments: Mapping[InameStr, tuple[int, int]] | None = None,
            applied_iname_rewrites: Sequence[Mapping[InameStr, Expression]] = (),
        ) -> TranslationUnit:
    tunit = make_function(
            domains,
            instructions,
            kernel_data,

            temporary_variables=temporary_variables,
            substitutions=substitutions,
            preambles=preambles,
            preamble_generators=preamble_generators,
            default_order=default_order,
            default_offset=default_offset,
            symbol_manglers=symbol_manglers,
            assumptions=assumptions,
            silenced_warnings=silenced_warnings,
            options=options,
            target=target,
            seq_dependencies=seq_dependencies,
            fixed_parameters=fixed_parameters,
            lang_version=lang_version,
            name=name,
            tags=tags,
            index_dtype=index_dtype,
            loop_priority=loop_priority,
            iname_slab_increments=iname_slab_increments,
            applied_iname_rewrites=applied_iname_rewrites,
        )
    cname, = tunit.callables_table
    return tunit.with_entrypoints(cast("str", cname))


make_kernel.__doc__ = make_function.__doc__

# }}}

# vim: fdm=marker
