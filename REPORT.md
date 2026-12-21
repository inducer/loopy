● I've implemented ARRAY-DESIGN.md through all four stages. The full suite gives 1288 passed, 12 skipped, 3 xfailed and 2 failed, and ruff check loopy test is clean. Nothing is committed; the whole change is also saved as
  /tmp/claude-1000/s/265226421587/scratchpad/final.patch.

  The 2 failures: both are test_collect_common_factors, one per OpenCL device. They come from the uncommitted edit in your pymbolic checkout (pymbolic/parser.py, which changes how * binds next to //). Against a copy of pymbolic's committed HEAD, both pass. That edit does fix
  a real bug the agents ran into: i*(i+1)//2 used to parse as i*((i+1)//2). So you need to decide whether to keep it and adapt that test or collect_common_factors.

  What's in place:
  - Core model: Array(shape, axis_order, layout), held by ArrayArg and TemporaryVariable. Shapes are exact named ISL sets. All six layout types exist, with lowering, pullback, allocation and the runtime interface (new modules shape.py, layout.py, array_value.py).
  - Compatibility:
    - .shape, .dim_tags, .offset and friends are now computed views.
    - copy() still accepts the old keyword arguments.
    - ImageArg and ConstantArg are factory functions now, so isinstance checks against them no longer work.
    - shape=None means a shape that isn't checked.
  - Code generation: accesses are lowered from the layout; get_access_info is gone. Generated code is unchanged across the existing tests, with one exception: an ISPC cast is now varying instead of uniform. The old output didn't compile with ISPC; the new one does.
  - Shapes and bounds: bounds checking tests each access against the exact shape set, so a point inside the bounding box but outside a triangle is caught. Inferred temporaries get their exact shape and are allocated over the bounding box, with a warning when that box is
    larger.
  - Host wrappers: argument checks, size-parameter inference and output allocation go through the runtime interface. An output whose layout has no host-array form must be passed in, otherwise you get a targeted error.
  - Callables: descriptors hold an Array. Sub-array references go through pullback, with a containment check and rejection of views that repeat elements.
  - Separate arrays stay one array until code generation. Argument names (x_s0, …) and generated code are unchanged.
  - Explicit storage instances: make_storage_instances_explicit runs at code generation. Each access to a local or private array is proven to refer to the current work group or work item. Declarations and atomics derive their address space from the storage kind.
  - Race analysis now runs an actual collision query on logical indices, so a[i % 2], a[i - i] and a[i // 2] are flagged.
  - Liveness: which temporaries are passed between generated subkernels follows from liveness, and host allocation follows live ranges. A local or private value read after a global barrier, before being rewritten, is now rejected.
  - API, docs and tests: set_array_layout, make_array and the layout factories are exported, and tag_array_axes builds layouts through them. The docs cover the new model, and there are 10 new test modules.

  Behaviour changes you'll notice:
  - New race warnings in the existing suite. test_atomic (out[i%20]) is a genuine race. test_chunk_iname is a false positive: it uses a subscript with a symbolic stride, which now draws a "may race" warning. Expect the same for flattened indexing like a[n*i + j].
  - test_callables.py::test_inline_constant_access swept past the end of its array. Such references are now errors, so I narrowed the test's domain to stay in bounds.
  - Two other fixes:
    - c(pad=N) dim tags computed the wrong stride on main as well; that's fixed.
    - vec combined with a nonzero argument offset now scales the offset by the vector size.

  Where it departs from ARRAY-DESIGN.md:
  - Storage instances are made explicit only at code generation. Checks, scheduling and save/reload still see the old form and AddressSpace. As a result, race analysis doesn't get local/private instance disjointness for free yet. The per-address-space rules sit in two
    isolated helpers, ready to delete. Moving the pass earlier would mean teaching save.py and the pre-schedule checks about instance axes.
  - ArrayArgDescriptor.address_space is still there, because descriptors are inferred before the instance pass runs.
  - Not implemented:
    - converting sequential instances (SequentialInstance), and checking that their reuse is legal;
    - passing all objects of a separate array when a call sweeps its selector (this is rejected);
    - restricting race checks to schedule-derived live ranges.
  - Smaller deviations:
    - Negative strides are allowed (for legacy callable descriptors).
    - Strides, offset and axis order may be auto until preprocessing.
    - A rectangular axis's physical extent may be unknown, but only for unchecked arrays.
    - SeparateLayout has an extra selector_extents field.
    - Separate arrays with auto strides get per-object stride and offset arguments.
  - Still conservative: accesses whose index isn't quasi-affine are skipped by bounds checking rather than rejected. Inside host loops, global temporaries stay allocated for the whole program.
