from __future__ import annotations


__copyright__ = "Copyright (C) 2012-17 Andreas Kloeckner, Nick Curtis"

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
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    cast,
)

from constantdict import constantdict

from pymbolic import Variable, var
from pytools.codegen import CodeGenerator, Indentation
from pytools.py_codegen import PythonFunctionGenerator

from loopy.diagnostic import LoopyError


logger = logging.getLogger(__name__)

from pytools.persistent_dict import WriteOncePersistentDict

from loopy.kernel import KernelState, LoopKernel
from loopy.tools import LoopyKeyBuilder, caches
from loopy.types import LoopyType, NumpyType
from loopy.typing import auto, integer_expr_or_err
from loopy.version import DATA_MODEL_VERSION


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence, Set as AbstractSet

    from pymbolic.typing import Expression

    from loopy.kernel.data import ArrayArg
    from loopy.kernel.layout import ParameterEquation, RuntimeArrayInterface
    from loopy.schedule.tools import KernelArgInfo
    from loopy.translation_unit import TranslationUnit


# {{{ object array argument packing

class SeparateArrayPackingController:
    """For argument arrays with axes tagged to be implemented as separate
    arrays, this class provides preprocessing of the incoming arguments so that
    all sub-arrays may be passed in one object array (under the original,
    un-split argument name) and are unpacked into separate arrays before being
    passed to the kernel.

    It also repacks outgoing arrays of this type back into an object array.
    """

    def __init__(self, packing_info: Mapping[
                str, Sequence[tuple[tuple[int, ...], str]]]) -> None:
        # These must work to index tuples if 1D.
        def untuple_length_1_indices(
                ind: tuple[int, ...]) -> int | tuple[int, ...]:
            if len(ind) == 1:
                return ind[0]
            else:
                return ind

        self.packing_info = {
                name: {
                    untuple_length_1_indices(ind): sep_name
                    for ind, sep_name in objects
                    }
                for name, objects in packing_info.items()
                }

    def __call__(self, kernel_kwargs: dict[str, Any]) -> dict[str, Any]:
        kernel_kwargs = kernel_kwargs.copy()

        for name, ind_to_subary_name in self.packing_info.items():
            if name in kernel_kwargs:
                arg = kernel_kwargs[name]
                for index, unpacked_name in ind_to_subary_name.items():
                    assert unpacked_name not in kernel_kwargs
                    kernel_kwargs[unpacked_name] = arg[index]
                del kernel_kwargs[name]

        return kernel_kwargs

# }}}


# {{{ ExecutionWrapperGeneratorBase

def _str_to_expr(name_or_expr: str | Expression) -> Expression:
    if isinstance(name_or_expr, str):
        return var(name_or_expr)
    else:
        return name_or_expr


def get_arg_runtime_interface(
            kernel: LoopKernel, arg: object
            ) -> RuntimeArrayInterface | None:
    """Return the host-array interface of *arg* as seen by the runtime
    wrappers, or *None* if *arg* is not an (non-image) array argument or its
    layout defines no host-array ABI (see
    :func:`loopy.kernel.layout.runtime_interface`).
    """
    from loopy.kernel.data import ArrayArg
    if not isinstance(arg, ArrayArg) or arg.is_image:
        return None
    return arg.array.runtime_interface(arg.dtype, kernel.target)


def runtime_host_shape(
            rt_iface: RuntimeArrayInterface
            ) -> tuple[Expression | None, ...] | None:
    """Return the host-array shape of *rt_iface*, with *None* for an axis of
    unknown extent, or *None* altogether if no extent is known (an unchecked
    array, e.g. one declared with legacy ``shape=None``).
    """
    shape = rt_iface.physical_shape
    if shape is None:
        return None
    if shape and all(extent is None for extent in shape):
        return None
    return shape


_EQUATION_KIND_PRIORITY = {"shape": 0, "stride": 1, "offset": 2}


def _parameter_equation_lhs(
            eqn: ParameterEquation, ary_name: str, itemsize: int
            ) -> Expression:
    """Return the expression (in the wrapper's namespace) for the observed
    runtime value that *eqn* equates with its right-hand side."""
    ary = var(ary_name)
    if eqn.kind == "shape":
        assert eqn.axis is not None
        return ary.attr("shape")[eqn.axis]
    elif eqn.kind == "stride":
        assert eqn.axis is not None
        return var("_lpy_even_div")(ary.attr("strides")[eqn.axis], itemsize)
    elif eqn.kind == "offset":
        return var("_lpy_even_div_none")(
                var("getattr")(ary, var('"offset"'), var("None")),
                itemsize)
    else:
        raise ValueError(f"unknown parameter equation kind: '{eqn.kind}'")


@dataclass(frozen=True)
class _ArgFindingEquation:
    lhs: Expression
    rhs: Expression

    # Arg finding code is sorted by priority, all equations (across all unknowns)
    # of lowest priority first.
    order: int

    based_on_names: frozenset[str]


class ExecutionWrapperGeneratorBase(ABC):
    """
    A set of common methods for generating a wrapper
    for execution

    """

    def __init__(self, system_args):
        self.system_args = system_args[:]

        from pytools import UniqueNameGenerator
        self.dtype_name_generator = UniqueNameGenerator(forced_prefix="_lpy_dtype_")
        self.dtype_str_to_name = {}

    @abstractmethod
    def python_dtype_str_inner(self, dtype):
        pass

    def python_dtype_str(self, gen: CodeGenerator, numpy_dtype):
        dtype_str = self.python_dtype_str_inner(numpy_dtype)
        try:
            return self.dtype_str_to_name[dtype_str]
        except KeyError:
            pass

        dtype_name = self.dtype_name_generator()
        gen.add_to_preamble(f"{dtype_name} = _lpy_np.dtype({dtype_str})")
        self.dtype_str_to_name[dtype_str] = dtype_name
        return dtype_name

    # {{{ invoker generation

    # /!\ This code runs in a namespace controlled by the user.
    # Prefix all auxiliary variables with "_lpy".

    # {{{ integer arg finding from array data

    def generate_integer_arg_finding_from_array_data(
            self, gen: CodeGenerator, kernel: LoopKernel, kai: KernelArgInfo
            ) -> None:
        from loopy.diagnostic import ParameterFinderWarning
        from loopy.symbolic import DependencyMapper, StringifyMapper
        dep_map: DependencyMapper[[]] = DependencyMapper()

        # {{{ find equations

        equations: list[_ArgFindingEquation] = []

        from loopy.kernel.array import get_abi_var_descriptor
        for arg_name in kai.passed_arg_names:
            arg = get_abi_var_descriptor(kernel, arg_name)
            rt_iface = get_arg_runtime_interface(kernel, arg)
            if rt_iface is None:
                # No host-array ABI: nothing can be learned from this array.
                continue

            assert arg.dtype is not None
            itemsize = arg.dtype.itemsize
            host_shape = runtime_host_shape(rt_iface)

            # Shape facts come first: when an unknown can be found from
            # several facts of one array, the first one is used, and strides
            # are unreliable (e.g. for length-0/1 axes).
            for eqn in sorted(rt_iface.equations,
                              key=lambda eqn: _EQUATION_KIND_PRIORITY[eqn.kind]):
                equations.append(
                        _ArgFindingEquation(
                            lhs=_parameter_equation_lhs(eqn, arg.name, itemsize),
                            rhs=_str_to_expr(eqn.expr),
                            order=0,
                            based_on_names=frozenset({arg.name})))

                if eqn.kind == "stride" and not arg.is_input \
                        and host_shape is not None \
                        and None not in host_shape:
                    # If no value was found by other means, provide
                    # C-contiguous default strides for output-only
                    # arguments.
                    assert eqn.axis is not None
                    assert rt_iface.strides is not None
                    next_axis = eqn.axis + 1
                    ndim = len(rt_iface.strides)
                    if next_axis < ndim:
                        next_stride = rt_iface.strides[next_axis]
                        if next_stride is auto:
                            continue
                        default_stride: Expression = (
                                integer_expr_or_err(
                                    cast("Expression", next_stride))
                                * integer_expr_or_err(
                                    cast("Expression", host_shape[next_axis])))
                    else:
                        default_stride = 1

                    equations.append(
                            _ArgFindingEquation(
                                lhs=default_stride,
                                rhs=_str_to_expr(eqn.expr),
                                # Find strides from last dim to first,
                                # starting at order=1 so that shape
                                # parameters (found above) are
                                # available.
                                order=ndim - eqn.axis,
                                based_on_names=frozenset(),
                                ))

                elif eqn.kind == "offset":
                    # If no value was found by other means, default to zero.
                    equations.append(
                        _ArgFindingEquation(
                            lhs=0,
                            rhs=_str_to_expr(eqn.expr),
                            order=1,
                            based_on_names=frozenset(),
                            ))

        # }}}

        # {{{ regroup equations by unknown

        order_to_unknown_to_equations: \
                dict[int, dict[str, list[_ArgFindingEquation]]] = {}

        for eqn in equations:
            deps = dep_map(eqn.rhs)

            if len(deps) == 1:
                unknown_var, = deps
                order_to_unknown_to_equations \
                        .setdefault(eqn.order, {}) \
                        .setdefault(cast("Variable", unknown_var).name, []) \
                        .append(eqn)
            else:
                # Zero deps: nothing to determine, forget about it.
                # 2+ deps: not implemented
                pass

        del equations

        # }}}

        # {{{ generate arg finding code

        from pymbolic.algorithm import solve_affine_equations_for
        from pytools.codegen import CodeGenerator

        gen("# {{{ find integer arguments from array data")
        gen("")

        for order_value in sorted(order_to_unknown_to_equations):
            for unknown_name in sorted(order_to_unknown_to_equations[order_value]):
                unk_equations = sorted(
                        order_to_unknown_to_equations[order_value][unknown_name],
                        key=lambda eqn: eqn.order)
                subgen = CodeGenerator()

                seen_based_on_names: set[frozenset[str]] = set()

                if_or_elif = "if"

                for eqn in unk_equations:
                    if eqn.rhs == Variable(unknown_name):
                        # Some of the expressions above are non-affine. Let's not
                        # get carried away by trying to solve a much more complex
                        # problem than needed.
                        value_expr = eqn.lhs
                    else:
                        try:
                            # overkill :)
                            value_expr = solve_affine_equations_for(
                                    [unknown_name],
                                    [(eqn.lhs, eqn.rhs)]
                                    )[Variable(unknown_name)]
                        except Exception as e:
                            # went wrong? oh well
                            from warnings import warn
                            warn("Unable to generate code to automatically "
                                    f"find '{unknown_name}' "
                                    f"from '{', '.join(eqn.based_on_names)}':\n"
                                    f"{e}", ParameterFinderWarning, stacklevel=1)
                            continue

                    # Do not use more than one bit of data from each of the
                    # 'based_on_names' to find each value, i.e. if a value can be
                    # found via shape and strides, only one of them suffices.
                    # This also helps because strides can be unreliable in the
                    # face of zero-length axes.
                    if eqn.based_on_names in seen_based_on_names:
                        continue
                    seen_based_on_names.add(eqn.based_on_names)

                    if eqn.based_on_names:
                        condition = " and ".join(
                                f"{ary_name} is not None"
                                for ary_name in eqn.based_on_names)
                    else:
                        condition = "True"

                    subgen(f"{if_or_elif} {condition}:")
                    with Indentation(subgen):
                        subgen(
                                f"{unknown_name} = {StringifyMapper()(value_expr)}")
                    if_or_elif = "elif"

                    subgen("")

                if subgen.code:
                    gen(f"if {unknown_name} is None:")
                    with Indentation(gen):
                        gen.extend(subgen)

        gen("# }}}")
        gen("")

        # }}}

    # }}}

    # {{{ check that value args are present

    def generate_value_arg_check(
            self, gen: CodeGenerator, kernel: LoopKernel, kai: KernelArgInfo
            ) -> None:
        if kernel.options.skip_arg_checks:
            return

        from loopy.kernel.data import ValueArg

        gen("# {{{ check that value args are present")
        gen("")

        for arg_name in kai.passed_arg_names:
            if arg_name not in kernel.arg_dict:
                # (a storage object of a separate array)
                continue
            arg = kernel.arg_dict[arg_name]
            if not isinstance(arg, ValueArg):
                continue

            gen("if %s is None:" % arg.name)
            with Indentation(gen):
                gen("raise TypeError(\"value argument '%s' "
                        "was not given and could not be automatically "
                        'determined")' % arg.name)

        gen("# }}}")
        gen("")

    # }}}

    # {{{ handle non numpy arguments

    def handle_non_numpy_arg(self, gen: CodeGenerator, arg):
        raise NotImplementedError()

    # }}}

    # {{{ handle allocation of unspecified arguments

    def handle_alloc(
            self, gen: CodeGenerator, arg: ArrayArg,
            rt_iface: RuntimeArrayInterface,
            strify: Callable[[Expression | tuple[Expression]], str],
            skip_arg_checks: bool) -> None:
        """
        Generate code allocating the unsupplied output argument *arg*,
        according to its runtime array interface *rt_iface* (whose
        physical shape is fully known).
        """
        raise NotImplementedError()

    # }}}

    def get_arg_pass(self, arg):
        raise NotImplementedError()

    def get_strides_check_expr(self, shape, strides, expected_strides):
        assert len(shape) == len(strides) == len(expected_strides)

        # Returns an expression suitable for use for checking the strides of an
        # argument. Arguments should be sequences of strings.

        # Shape axes of length 1 are ignored because strides along these
        # axes are never used: The only valid index is 1.
        match_expr = " and ".join(
                f"({shape_i} == 1 or {strides_i} == {expected_strides_i})"
                for shape_i, strides_i, expected_strides_i
                in zip(shape, strides, expected_strides, strict=True)) or "True"

        if shape:
            # If any shape component is zero, the array is empty and the strides
            # don't matter.
            match_expr = (f"({match_expr})"
            + "".join(f" or not {shape_i}" for shape_i in shape))

        return match_expr

    # {{{ arg setup

    def generate_arg_setup(
            self, gen: CodeGenerator, kernel: LoopKernel, kai: KernelArgInfo,
            ) -> Sequence[str]:
        options = kernel.options
        import loopy as lp
        from loopy.kernel.array import ArrayBase
        from loopy.kernel.data import is_image_arg
        from loopy.symbolic import StringifyMapper
        from loopy.types import NumpyType

        gen("# {{{ set up array arguments")
        gen("")

        if not options.no_numpy:
            gen("_lpy_encountered_numpy = False")
            gen("_lpy_encountered_dev = False")
            gen("")

        args = []

        strify = StringifyMapper()

        from loopy.kernel.array import get_abi_var_descriptor
        for arg_name in kai.passed_arg_names:
            arg = get_abi_var_descriptor(kernel, arg_name)
            is_written = arg_name in kai.written_names

            if not isinstance(arg, ArrayBase):
                args.append(arg.name)
                continue

            gen("# {{{ process %s" % arg.name)
            gen("")

            if not options.no_numpy:
                self.handle_non_numpy_arg(gen, arg)

            if not options.skip_arg_checks and arg.is_input:
                gen("if %s is None:" % arg.name)
                with Indentation(gen):
                    gen("raise RuntimeError(\"input argument '%s' must "
                            'be supplied")' % arg.name)
                    gen("")

            if (is_written and is_image_arg(arg)
                    and not options.skip_arg_checks):
                gen("if %s is None:" % arg.name)
                with Indentation(gen):
                    gen("raise RuntimeError(\"written image '%s' must "
                            'be supplied")' % arg.name)
                    gen("")

            is_host_array = isinstance(arg, lp.ArrayArg) and not arg.is_image
            rt_iface = get_arg_runtime_interface(kernel, arg)
            host_shape = (None if rt_iface is None
                          else runtime_host_shape(rt_iface))

            if (is_written and is_host_array and rt_iface is None
                    and not options.skip_arg_checks):
                gen("if %s is None:" % arg.name)
                with Indentation(gen):
                    gen("raise RuntimeError(\"written argument '%s' has "
                            "no runtime array interface and must be "
                            'supplied")' % arg.name)
                    gen("")

            elif (is_written and rt_iface is not None and host_shape is None
                    and not options.skip_arg_checks):
                gen("if %s is None:" % arg.name)
                with Indentation(gen):
                    gen("raise RuntimeError(\"written argument '%s' has "
                            'unknown shape and must be supplied")' % arg.name)
                    gen("")

            possibly_made_by_loopy = False

            # {{{ allocate written arrays, if needed

            if arg.is_output \
                    and rt_iface is not None \
                    and host_shape is not None \
                    and all(si is not None for si in host_shape):

                if not isinstance(arg.dtype, NumpyType):
                    raise LoopyError("do not know how to pass arg of type '%s'"
                            % arg.dtype)

                possibly_made_by_loopy = True
                gen("_lpy_made_by_loopy = False")
                gen("")

                gen("if %s is None:" % arg.name)
                with Indentation(gen):
                    self.handle_alloc(
                        gen, arg, rt_iface, strify, options.skip_arg_checks)
                    gen("_lpy_made_by_loopy = True")
                    gen("")

            # }}}

            # {{{ argument checking

            if is_host_array and not options.skip_arg_checks:
                if possibly_made_by_loopy:
                    gen("if not _lpy_made_by_loopy:")
                else:
                    gen("if True:")

                with Indentation(gen):
                    gen("if %s.dtype != %s:"
                            % (arg.name, self.python_dtype_str(
                                gen, arg.dtype.numpy_dtype)))
                    with Indentation(gen):
                        gen("raise TypeError(\"dtype mismatch on argument '%s' "
                                '(got: %%s, expected: %s)" %% %s.dtype)'
                                % (arg.name, arg.dtype, arg.name))

                    # {{{ generate shape checking code

                    def strify_allowing_none(shape_axis):
                        if shape_axis is None:
                            return "None"
                        else:
                            return strify(shape_axis)

                    def strify_tuple(t: Sequence[Expression | None] | None
                                     ) -> str:
                        if t is None:
                            return "None"
                        if len(t) == 0:
                            return "()"
                        else:
                            return "(%s,)" % ", ".join(
                                    strify_allowing_none(sa)
                                    for sa in t)

                    shape_mismatch_msg = (
                            "raise ValueError(\"shape mismatch on argument '%s' "
                            '(got: %%s, expected: %%s)" '
                            "%% (%s.shape, %s))"
                            % (arg.name, arg.name, strify_tuple(host_shape)))

                    if host_shape is None:
                        # no runtime interface or unchecked shape
                        pass

                    elif any(shape_axis is None for shape_axis in host_shape):
                        gen("if len(%s.shape) != %s:"
                                % (arg.name, len(host_shape)))
                        with Indentation(gen):
                            gen(shape_mismatch_msg)

                        for i, shape_axis in enumerate(host_shape):
                            if shape_axis is None:
                                continue

                            gen("if %s.shape[%d] != %s:"
                                    % (arg.name, i, strify(shape_axis)))
                            with Indentation(gen):
                                gen(shape_mismatch_msg)

                    else:  # not None, no Nones in tuple
                        gen("if %s.shape != %s:"
                                % (arg.name, strify_tuple(host_shape)))
                        with Indentation(gen):
                            gen(shape_mismatch_msg)

                    # }}}

                    # {{{ generate stride checking code

                    assert rt_iface is None or rt_iface.strides is not None
                    if (rt_iface is not None
                            and host_shape is not None
                            and rt_iface.strides
                            and all(s_i is not auto for s_i in rt_iface.strides)):
                        itemsize = arg.dtype.numpy_dtype.itemsize
                        sym_strides = tuple(
                                itemsize*cast("Expression", s_i)
                                for s_i in rt_iface.strides)

                        ndim = len(host_shape)
                        shape = ["_lpy_shape_%d" % i for i in range(ndim)]
                        strides = ["_lpy_stride_%d" % i for i in range(ndim)]

                        gen("({},) = {}.shape".format(", ".join(shape), arg.name))
                        gen("({},) = {}.strides".format(
                            ", ".join(strides), arg.name))

                        gen("if not (%s):"
                                % self.get_strides_check_expr(
                                    shape, strides,
                                    [strify(s) for s in sym_strides]))
                        with Indentation(gen):
                            gen(f"_lpy_got = {arg.name}.strides")
                            gen(f"_lpy_expected = {strify_tuple(sym_strides)}")

                            gen('raise ValueError("strides mismatch on '
                                    "argument '%s' "
                                    '(got: %%s, expected: %%s)" '
                                    "%% (_lpy_got, _lpy_expected))"
                                    % arg.name)

                    # }}}

                    # Arrays without a runtime interface have no notion of
                    # a host offset: refuse offsets for them, too.
                    if rt_iface is None or not rt_iface.offset:
                        gen(f"if hasattr({arg.name}, 'offset') and {arg.name}.offset:")
                        with Indentation(gen):
                            gen("raise ValueError(\"Argument '%s' does not "
                                    "allow arrays with offsets. Try passing "
                                    "default_offset=loopy.auto to make_kernel()."
                                    '")' % arg.name)
                            gen("")

            # }}}

            if possibly_made_by_loopy and not options.skip_arg_checks:
                gen("del _lpy_made_by_loopy")
                gen("")

            if is_host_array:
                args.append(self.get_arg_pass(arg))
            else:
                args.append(arg.name)

            gen("")

            gen("# }}}")
            gen("")

        gen("# }}}")
        gen("")

        return args

    # }}}

    def target_specific_preamble(self, gen):
        """
        Add target specific imports to preamble
        """
        raise NotImplementedError()

    def initialize_system_args(self, gen):
        """
        Override to initialize any default system args
        """
        raise NotImplementedError()

    # {{{ generate invocation

    def generate_invocation(self, gen: CodeGenerator, kernel: LoopKernel,
            kai: KernelArgInfo, host_program_name: str, args: Sequence[str]) -> None:
        raise NotImplementedError()

    # }}}

    # {{{ output

    def generate_output_handler(self, gen: CodeGenerator,
            kernel: LoopKernel, kai: KernelArgInfo) -> None:
        raise NotImplementedError()

    # }}}

    def generate_host_code(self, gen, codegen_result):
        raise NotImplementedError

    def __call__(self, program, entrypoint, codegen_result):
        """
        Generates the wrapping python invoker for this execution target

        :arg kernel: the loopy :class:`LoopKernel`(s) to be executed
        :codegen_result: the loopy :class:`CodeGenerationResult` created
        by code generation

        :returns: A python callable that handles execution of this
            kernel
        """

        kernel = program[entrypoint]
        options = kernel.options

        from loopy.schedule.tools import get_kernel_arg_info
        kai = get_kernel_arg_info(kernel)

        gen = PythonFunctionGenerator(
                "invoke_%s_loopy_kernel" % entrypoint,
                self.system_args + [
                    "%s=None" % arg_name
                    for arg_name in kai.passed_arg_names
                    ])

        self.target_specific_preamble(gen)
        gen.add_to_preamble("")
        self.generate_host_code(gen, codegen_result)
        gen.add_to_preamble("")

        self.initialize_system_args(gen)

        self.generate_integer_arg_finding_from_array_data(
                gen, program[entrypoint], kai)
        self.generate_value_arg_check(gen, program[entrypoint], kai)
        args = self.generate_arg_setup(gen, program[entrypoint], kai)

        # FIXME: should we make this as a dict as well.
        host_program_name = codegen_result.host_programs[entrypoint].name

        self.generate_invocation(gen, program[entrypoint], kai,
                host_program_name, args)

        self.generate_output_handler(gen, program[entrypoint], kai)

        if options.write_wrapper:
            output = gen.get()
            if options.allow_terminal_colors:
                output = get_highlighted_python_code(output)

            if options.write_wrapper is True:
                print(output)
            else:
                with open(options.write_wrapper, "w", encoding="utf-8") as outf:
                    outf.write(output)

        return gen.get_picklable_function()

# }}}

# }}}


typed_and_scheduled_cache: WriteOncePersistentDict[
    tuple[str, TranslationUnit, Mapping[str, LoopyType] | None],
    TranslationUnit
] = WriteOncePersistentDict(
        "loopy-typed-and-scheduled-cache-v1-"+DATA_MODEL_VERSION,
        key_builder=LoopyKeyBuilder(),
        safe_sync=False)


caches.append(typed_and_scheduled_cache)


invoker_cache: WriteOncePersistentDict[
    tuple[str, TranslationUnit, str],
    str
] = WriteOncePersistentDict(
        "loopy-invoker-cache-v10-"+DATA_MODEL_VERSION,
        key_builder=LoopyKeyBuilder(),
        safe_sync=False)


caches.append(invoker_cache)


# {{{ kernel executor

class ExecutorBase:
    """An object allowing the execution of an entrypoint of a
    :class:`~loopy.TranslationUnit`. Create these objects using
    :meth:`loopy.TranslationUnit.executor`.

    .. automethod:: __call__
    """
    t_unit: TranslationUnit
    packing_controller: SeparateArrayPackingController | None
    entrypoint: str
    input_array_names: AbstractSet[str]
    has_runtime_typed_args: bool
    sep_objects: dict[str, tuple[tuple[tuple[int, ...], str], ...]]
    sep_object_to_parent: dict[str, str]

    def __init__(self, t_unit: TranslationUnit, entrypoint: str):
        self.t_unit = t_unit
        self.entrypoint = entrypoint

        kernel = self.t_unit[entrypoint]
        self.output_names = {arg.name for arg in kernel.args if arg.is_output}

        from loopy import ArrayArg
        self.input_array_names = {
            arg.name for arg in kernel.args
            if arg.is_input and isinstance(arg, ArrayArg) and not arg.is_image}

        self.has_runtime_typed_args = any(arg.dtype is None for arg in kernel.args)

        # Separate arrays are passed by the user either as their storage
        # objects (by name) or packed under the name of the logical array.
        # Storage objects only exist in signatures and wrappers (late
        # lowering of SeparateLayout).
        from loopy.kernel.array import (
            resolve_pending_separate_layout,
            separate_object_names,
        )
        self.sep_objects = {}
        for arg in kernel.args:
            if isinstance(arg, ArrayArg):
                objs = separate_object_names(
                        resolve_pending_separate_layout(arg))
                if objs is not None:
                    self.sep_objects[arg.name] = objs
        self.sep_object_to_parent = {
                obj_name: name
                for name, objs in self.sep_objects.items()
                for _, obj_name in objs}

        if self.sep_objects:
            self.packing_controller = SeparateArrayPackingController(
                    self.sep_objects)
        else:
            self.packing_controller = None

    def check_for_required_array_arguments(self, input_args):
        # Formerly, the first exception raised when a required argument is not
        # passed was often at type inference. This exists to raise a more meaningful
        # message in such scenarios. Since type inference precedes compilation, this
        # check cannot be deferred to the generated invoker code.
        # See discussion at
        # https://github.com/inducer/loopy/pull/160#issuecomment-867761204
        # and links therin for context.
        present = set(input_args)
        present |= {name for name, objs in self.sep_objects.items()
                    if all(obj_name in present for _, obj_name in objs)}
        if not self.input_array_names <= present:
            missing_args = self.input_array_names - present
            kernel = self.t_unit[self.entrypoint]
            raise LoopyError(
                f"Kernel {kernel.name}() missing required array input arguments: "
                f"{', '.join(missing_args)}. "
                "If this is a surprise, maybe you need to add is_input=False to "
                "your argument.")

    def get_typed_and_scheduled_translation_unit_uncached(
            self, arg_to_dtype: constantdict[str, LoopyType] | None
            ) -> TranslationUnit:
        t_unit = self.t_unit

        if arg_to_dtype:
            entry_knl = t_unit[self.entrypoint]

            from loopy.kernel.tools import add_dtypes
            t_unit = t_unit.with_kernel(add_dtypes(entry_knl, arg_to_dtype))

            from loopy.type_inference import infer_unknown_types
            t_unit = infer_unknown_types(t_unit, expect_completion=True)

        if t_unit.state < KernelState.PREPROCESSED:
            from loopy.preprocess import preprocess_program
            t_unit = preprocess_program(t_unit)

        if t_unit.state < KernelState.LINEARIZED:
            from loopy.schedule import linearize
            t_unit = linearize(t_unit)

        return t_unit

    def get_typed_and_scheduled_translation_unit(
            self, arg_to_dtype: constantdict[str, LoopyType] | None
            ) -> TranslationUnit:
        from loopy import CACHING_ENABLED

        cache_key = (type(self).__name__, self.t_unit, arg_to_dtype)

        if CACHING_ENABLED:
            try:
                return typed_and_scheduled_cache[cache_key]
            except KeyError:
                pass

        logger.debug("%s: typed-and-scheduled cache miss" %
                self.t_unit.entrypoints)

        t_unit = self.get_typed_and_scheduled_translation_unit_uncached(arg_to_dtype)

        if CACHING_ENABLED:
            typed_and_scheduled_cache.store_if_not_present(cache_key, t_unit)

        return t_unit

    def arg_to_dtype(self, kwargs) -> constantdict[str, LoopyType] | None:
        if not self.has_runtime_typed_args:
            return None

        arg_dict = self.t_unit[self.entrypoint].arg_dict
        arg_to_dtype = {}
        for arg_name, val in kwargs.items():
            # Types of storage objects of separate arrays are those of the
            # (logical) array.
            name = self.sep_object_to_parent.get(arg_name, arg_name)
            arg = arg_dict[name]

            if arg.dtype is None and val is not None:
                try:
                    dtype = val.dtype
                except AttributeError:
                    pass
                else:
                    arg_to_dtype[name] = NumpyType(dtype)

        return constantdict(arg_to_dtype)

    # {{{ debugging aids

    def get_highlighted_code(self, entrypoint, arg_to_dtype=None, code=None):
        if code is None:
            code = self.get_code(entrypoint, arg_to_dtype)
        return get_highlighted_code(code)

    def get_code(
            self, entrypoint: str,
            arg_to_dtype: constantdict[str, LoopyType] | None = None) -> str:
        kernel = self.get_typed_and_scheduled_translation_unit(arg_to_dtype)

        from loopy.codegen import generate_code_v2
        code = generate_code_v2(kernel)
        return code.device_code()

    def get_invoker_uncached(self, program, entrypoint, *args):
        raise NotImplementedError()

    def get_invoker(self, t_unit, entrypoint, *args):
        from loopy import CACHING_ENABLED

        cache_key = (self.__class__.__name__, (t_unit, entrypoint))

        if CACHING_ENABLED:
            try:
                return invoker_cache[cache_key]
            except KeyError:
                pass

        logger.debug("%s: invoker cache miss" % entrypoint)

        invoker = self.get_invoker_uncached(t_unit, entrypoint, *args)

        if CACHING_ENABLED:
            invoker_cache.store_if_not_present(cache_key, invoker)

        return invoker

    # }}}

    # {{{ call and info generator

    def __call__(self, queue, **kwargs):
        raise NotImplementedError()

    # }}}

# }}}

# {{{ code highlighters


def get_highlighted_code(text, python=False):
    try:
        from pygments import highlight
    except ImportError:
        return text
    else:
        from pygments.formatters import TerminalFormatter
        from pygments.lexers import CLexer, PythonLexer

        return highlight(text, CLexer() if not python else PythonLexer(),
                         TerminalFormatter())


def get_highlighted_python_code(text):
    return get_highlighted_code(text, True)


# }}}

# vim: foldmethod=marker
