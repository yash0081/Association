# Vendoring manifest — Graphify code-structure extraction

**Status:** Phase 1 deliverable. Analysis only. No code was copied and no project code was changed.
**Reference:** `_ref/graphify` @ tag `v0.9.122` (`290cacaf`, 2026-11-28), Apache-2.0. Read-only; never imported by our code.
**How sizes were measured:** a throwaway static AST call-graph script (not committed) walked every top-level `def`/`class`/assignment in `graphify/*.py` and `graphify/extractors/*.py`, resolved `from graphify… import` edges function-by-function, and summed `end_lineno - lineno + 1` per reachable symbol. **raw** = physical lines incl. comments/blank; **SLOC** = non-blank, non-comment lines. The walk is name-based, so it over-approximates slightly (a symbol referenced anywhere in a body counts). Per-language attribution is by symbol/module name and is an estimate; totals are exact for the closure.

---

## 0. Read this first (findings that change the plan)

1. **Pin correction.** Phase 0 pinned `v1.0.0`, which is an *April 2026* commit (package `0.1.10`, 12 languages, no `graphify/extractors/`). The scope you described (33 grammars, 7 custom parsers, `extractors/*.py`) only exists on current upstream. `_ref/graphify` is now at **`v0.9.122`** and `_ref/.venv` was rebuilt from it on Python 3.13.7 (Graphify requires ≥3.11.5; the machine's 3.11.4 was too old). Verified: `extract_python` on a sample file returns nodes/edges.
2. **The ~8k target cannot hold the full scope.** Copying the 33 tree-sitter languages + 7 custom parsers with their closure is **31.8k raw / 26.5k SLOC for per-file extraction alone**, and the cross-file resolvers add **12.5k raw / 10.7k SLOC** more. Full scope ≈ **45k raw / ~38k SLOC** (§6). About **8k SLOC buys the shared core + Python + JS/TS per-file extraction and nothing else**. §6 gives a per-language cost ladder so you can pick.
3. **The cost is concentrated in one function.** `_extract_generic` (`extractors/engine.py`) is a single **5,565-line** function that every config-driven language runs through, and ~3.8k of its lines are `if config.ts_module == "tree_sitter_<lang>"` branches. Per-language pruning is therefore *editing inside that function*, not selective copying. Everything else (24 standalone modules) is cleanly separable.
4. **Graphify has no `known/unknown/ambiguous/external` vocabulary.** It emits `confidence ∈ {EXTRACTED, INFERRED}` (plus `confidence_score`) for code; `AMBIGUOUS` is emitted only by the out-of-scope Liquid extractor. "Ambiguous" in the resolvers means *skip the edge* (`_suppress_ambiguous_python_imports`, `disambiguate_ambiguous_candidates`). Our four statuses must be derived in our adapter layer: `EXTRACTED`→known, `INFERRED`→known (score-gated) or ambiguous, unresolved `raw_calls`→unknown, import/stub targets with no in-repo node→external. This is new code, not vendored code.
5. **`extract()` cannot be copied.** It is a 2,227-line orchestrator mixing the in-scope cross-file passes with cache, parallelism, manifests, warnings and id-remapping. §3 lists which line ranges to lift and which to drop.
6. **Runtime is Python.** The vendored code is Python and depends on `tree-sitter` ≥0.25 plus the grammar wheels. Our analyze package is TypeScript, so a small Python worker (JSON in/out) is implied. That is a design choice for the next phase, flagged in §7.

---

## 1. Language scope (what "33 + 7" resolves to)

**33 tree-sitter languages** (TSX counted separately from TypeScript; Pascal counted here and as a custom parser):
- Config-driven via `_extract_generic` (13 extractor fns / 15 grammars): Python, JavaScript, TypeScript, TSX, Java, Groovy, C, C++, Ruby, C#, Kotlin, Scala, PHP, Swift, Lua.
- Standalone modules (18): Go, Rust, R, Solidity, VB.NET, Zig, PowerShell, Elixir, Erlang, Objective-C, Julia, Fortran, OCaml, Common Lisp, Verilog/SV, SQL, Bash, Pascal.

**7 custom parsers:** Dart, Apex, COBOL, Razor, Blade, Pascal, Robot Framework. (Pascal uses `tree-sitter-pascal` with a regex fallback; Dart/Apex/COBOL/Razor/Blade/Robot have no grammar.)

**Excluded as non-code/data or non-installable:** JSON, YAML, HCL/Terraform, Markdown, Liquid, CSS, `.sln/.slnx/.csproj/.xaml`, DreamMaker (`dm`, only a Windows wheel), Vue/Svelte/Astro/EJS (JS-extractor wrappers), Delphi/Lazarus forms, PowerShell manifests, `.lpk`.
**Count check:** 15 config-driven grammars + 18 standalone = 33 (JS/TS/TSX are three grammars sharing one `extract_js`). Please confirm this is your intended 33 (§7 Q6).

---

## 2. Tables: what to copy

Columns: **raw** = physical lines, **SLOC** = code lines. "(+N more)" = additional private symbols of the same file/bucket.

### T0 — shared core (needed by every language)

| file | bucket | functions/classes to copy | raw | SLOC | reason |
|---|---|---|---:|---:|---|
| `extractors/engine.py` | shared:engine | `_extract_generic`, `_self_call_target`, `_lexical_call_target`, `_lexical_class_bases`, `_underscore_salted_nid`, `_build_parser` (+16 more) | 5884 | 4464 | `_extract_generic` is the single tree-sitter walker every config-driven language runs through (5,565 lines, of which ~3.8k are language-guarded branches, see §6) |
| `extractors/resolution.py` | shared:resolution | `_package_entry_candidates`, `_infer_scan_root_namespace`, `_resolve_package_import`, `_with_source_twins`, `_pascal_project_root`, `_pascal_resolve_class` (+24 more) | 451 | 405 | import-path/package helpers called by the walker (non-language-specific part) |
| `extract.py` | shared:extract | `_extract_spock_fallback`, `_emit_rescued_import`, `_import_c`, `_resolve_rescued_specifier`, `_shorten_rationale_label`, `_missing_relative_module_name` (+5 more) | 319 | 256 | import-rescue and C-style import helpers shared by several configs |
| `ids.py` | shared:ids | `DeclIdRegistry`, `normalize_id`, `_file_stem`, `make_id`, `decl_salt`, `_NONWORD_RE` (+1 more) | 185 | 155 | node-id scheme (`make_id`, `normalize_id`, `DeclIdRegistry`) every extractor emits |
| `extractors/base.py` | shared:base | `_read_source_bytes`, `_LANGUAGE_BUILTIN_GLOBALS`, `_read_source_text`, `active_scan_root`, `_ACTIVE_SCAN_ROOT`, `_make_id` (+5 more) | 117 | 102 | file read + id helpers every extractor imports |
| `extractors/models.py` | shared:models | `LanguageConfig` | 45 | 26 | `LanguageConfig` dataclass that parametrises the walker |
| **T0 subtotal** | | | **7001** | **5408** | |

### T1 — standalone extractors + 6 custom parsers (24 modules, no dependence on `_extract_generic`)

| file | bucket | functions/classes to copy | raw | SLOC | reason |
|---|---|---|---:|---:|---|
| `extractors/sql.py` | sql | `extract_sql`, `_scan_sql`, `_routine_body_refs`, `_package_members`, `_go_separators`, `_norm_ident` (+23 more) | 1225 | 971 | standalone extractor module + its private helpers; one dispatch target |
| `extractors/rust.py` | rust | `extract_rust`, `_rust_collect_type_refs`, `_rust_simple_generic_impl_key`, `_rust_macro_arg_calls`, `_rust_use_bindings`, `_RUST_BUILTIN_TYPES` (+8 more) | 1158 | 943 | standalone extractor module + its private helpers; one dispatch target |
| `extractors/solidity.py` | solidity | `extract_solidity`, `_element_type`, `_member_identity`, `_callee_text`, `_inherited_call`, `_rightmost_operand` (+14 more) | 1027 | 913 | standalone extractor module + its private helpers; one dispatch target |
| `extractors/go.py` | go | `extract_go`, `_go_receiver_type_table`, `_go_collect_type_refs`, `_go_type_param_names`, `_go_struct_field_types`, `_go_single_type_name` (+6 more) | 990 | 832 | standalone extractor module + its private helpers; one dispatch target |
| `extractors/pascal.py` | pascal | `extract_pascal`, `_extract_pascal_regex`, `_resolve_pascal_callee_factory`, `_normalize_pascal_escaped_string_literals`, `_normalize_pascal_compiler_directives`, `_pascal_parse_health` (+15 more) | 955 | 797 | standalone extractor module + its private helpers; one dispatch target |
| `extractors/objc.py` | objc | `extract_objc`, `_objc_local_var_types`, `_objc_category_base_stem`, `_objc_is_category`, `_OBJC_STEM_PART`, `_CALLABLE_CLASS` (+1 more) | 843 | 664 | standalone extractor module + its private helpers; one dispatch target |
| `extractors/bash.py` | bash | `extract_bash`, `_safe_to_probe`, `_bash_assignment_base`, `_resolve_safe`, `_bash_source_suffix`, `_within_tree` (+4 more) | 652 | 460 | standalone extractor module + its private helpers; one dispatch target |
| `extractors/dart.py` | dart | `extract_dart`, `_TYPEDEF_LINE` | 637 | 484 | custom (non-config) parser; one dispatch target |
| `extractors/commonlisp.py` | commonlisp | `extract_commonlisp`, `_CL_SPECIAL_FORMS`, `_CL_DATA_DEFINERS`, `_CL_MACRO_DEFINERS`, `_CL_NOT_DEFINERS`, `_CL_VALUE_DEFINERS` | 557 | 470 | standalone extractor module + its private helpers; one dispatch target |
| `extractors/elixir.py` | elixir | `extract_elixir`, `_ELIXIR_DEF_KEYWORDS`, `_ELIXIR_CONTAINER_KEYWORDS`, `_ELIXIR_PRIVATE_SUFFIXES` | 541 | 441 | standalone extractor module + its private helpers; one dispatch target |
| `extractors/julia.py` | julia | `extract_julia` | 494 | 400 | standalone extractor module + its private helpers; one dispatch target |
| `extractors/cobol.py` | cobol | `extract_cobol`, `_procedure_copybook_start`, `_code_lines`, `_go_to_targets`, `_STATEMENT`, `_NOT_PARAGRAPHS` (+16 more) | 466 | 393 | custom (non-config) parser; one dispatch target |
| `extractors/fortran.py` | fortran | `extract_fortran`, `_cpp_preprocess`, `_strip_include_directives`, `_FORTRAN_CPP_EXTS`, `_INCLUDE_DIRECTIVE_RE` | 436 | 349 | standalone extractor module + its private helpers; one dispatch target |
| `extractors/vbnet.py` | vbnet | `extract_vbnet`, `_flatten_multiline_strings`, `_TYPE_BLOCKS`, `_OPEN_STRING_LINE` | 432 | 393 | standalone extractor module + its private helpers; one dispatch target |
| `extractors/powershell.py` | powershell | `extract_powershell` | 432 | 341 | standalone extractor module + its private helpers; one dispatch target |
| `extractors/r.py` | r | `extract_r`, `_unquote`, `_NON_PROJECT_CALLS`, `_CLASS_CONSTRUCTORS` | 406 | 357 | standalone extractor module + its private helpers; one dispatch target |
| `extractors/verilog.py` | verilog | `extract_verilog`, `_augment_systemverilog_semantics`, `_sv_collect_type_refs`, `_sv_split_type_list`, `_sv_first_identifier`, `_sv_child` (+8 more) | 373 | 306 | standalone extractor module + its private helpers; one dispatch target |
| `extractors/ocaml.py` | ocaml | `extract_ocaml` | 358 | 274 | standalone extractor module + its private helpers; one dispatch target |
| `extractors/robot.py` | robot | `extract_robot`, `_resolve_robot_import`, `_kw_id`, `_ROBOT_STDLIBS`, `_ROBOT_VAR_RE`, `_BDD_PREFIXES` | 288 | 224 | custom (non-config) parser; one dispatch target |
| `extractors/erlang.py` | erlang | `extract_erlang`, `_atom`, `_descendants` | 286 | 263 | standalone extractor module + its private helpers; one dispatch target |
| `extractors/zig.py` | zig | `extract_zig`, `_is_tagged_union` | 240 | 194 | standalone extractor module + its private helpers; one dispatch target |
| `extractors/apex.py` | apex | `extract_apex` | 207 | 186 | custom (non-config) parser; one dispatch target |
| `extractors/razor.py` | razor | `extract_razor` | 195 | 175 | custom (non-config) parser; one dispatch target |
| `extractors/blade.py` | blade | `extract_blade` | 72 | 53 | custom (non-config) parser; one dispatch target |
| `extractors/resolution.py` | go | `_go_import_path_for_file` | 46 | 44 | Go import-path helper used by `extract_go` |
| **T1 subtotal** | | | **13316** | **10927** | |

### T2 — per-language hooks for the 12 generic-engine languages

| file | bucket | functions/classes to copy | raw | SLOC | reason |
|---|---|---|---:|---:|---|
| `extractors/engine.py` | js_ts | `_js_extra_walk`, `_ts_receiver_type_table`, `_ts_extra_walk`, `_require_imports_js`, `_scan_js_nested_function_declarations`, `_js_scan_member_assignments` (+45 more) | 2003 | 1707 | language hooks referenced by `_extract_generic` / config |
| `extractors/engine.py` | python | `_python_receiver_shadow_checker`, `_python_local_class_bindings`, `_python_pre_scan_underscore_collisions`, `_scan_python_nested_function_declarations`, `_python_property_reads`, `_python_collect_type_refs` (+31 more) | 1108 | 1032 | language hooks referenced by `_extract_generic` / config |
| `extractors/engine.py` | csharp | `_csharp_method_receiver_types`, `_csharp_pre_scan_name_collisions`, `_csharp_method_signature`, `_csharp_extra_walk`, `_csharp_collect_type_refs`, `_csharp_loop_element_types` (+28 more) | 1006 | 902 | language hooks referenced by `_extract_generic` / config |
| `extractors/engine.py` | cpp_c | `_cpp_resolution_facts`, `_cpp_collect_type_refs`, `_cpp_class_lookup_facts`, `_cpp_primary_template_function_name`, `_cpp_extra_walk`, `_cpp_member_nid` (+28 more) | 903 | 873 | language hooks referenced by `_extract_generic` / config |
| `extract.py` | js_ts | `_rescue_js_dynamic_imports`, `_import_js`, `_normalize_ts_import_types`, `_extract_js_rationale`, `_normalize_ts_tag_and_import_annotations`, `extract_js` (+17 more) | 781 | 627 | `*_CONFIG`, `_import_<lang>` handler, `extract_<lang>` wrapper + source pre-normalisers |
| `extractors/engine.py` | java | `_java_method_receiver_types`, `_java_collect_type_refs`, `_JAVA_BUILTIN_TYPES`, `_java_receiver_chain`, `_java_type_var_bounds`, `_java_lombok_getters` (+23 more) | 705 | 671 | language hooks referenced by `_extract_generic` / config |
| `extract.py` | csharp | `_blank_csharp_preprocessor`, `_csharp_broken_escape_offsets`, `_escape_csharp_contextual_names`, `_csharp_branch_member_sigs`, `_csharp_token_end`, `_normalize_csharp_verbatim_interpolation` (+14 more) | 600 | 545 | `*_CONFIG`, `_import_<lang>` handler, `extract_<lang>` wrapper + source pre-normalisers |
| `extractors/resolution.py` | js_ts | `_read_tsconfig_aliases`, `_resolve_tsconfig_alias`, `_resolve_js_import_path`, `_resolve_js_module_path`, `_resolve_js_import_target`, `_load_workspace_packages` (+17 more) | 585 | 478 | import-target resolution used while extracting (not cross-file passes) |
| `extract.py` | cpp_c | `_recover_cpp_conditional_initializers`, `_augment_cpp_string_tests`, `_cpp_conditional_groups`, `_normalize_cpp_export_macros`, `_cpp_expression_conditional_groups`, `_normalize_cpp_directive_comments` (+21 more) | 551 | 501 | `*_CONFIG`, `_import_<lang>` handler, `extract_<lang>` wrapper + source pre-normalisers |
| `extractors/engine.py` | ruby | `_ruby_external_method_owners`, `_ruby_extra_walk`, `_ruby_local_names`, `_ruby_member_nid`, `_ruby_local_class_bindings`, `_ruby_body_has_lookup_barrier` (+8 more) | 486 | 423 | language hooks referenced by `_extract_generic` / config |
| `extractors/engine.py` | kotlin | `_kotlin_receiver_type`, `_kotlin_annotation_class_literal_refs`, `_kotlin_collect_type_refs`, `_kotlin_member_nid`, `_kotlin_annotation_names`, `_kotlin_user_type_name` (+15 more) | 454 | 435 | language hooks referenced by `_extract_generic` / config |
| `extractors/engine.py` | swift | `_swift_member_nid`, `_swift_collect_type_refs`, `_swift_local_var_types`, `_swift_attribute_type_name`, `_swift_receiver_name`, `_swift_extra_walk` (+15 more) | 438 | 415 | language hooks referenced by `_extract_generic` / config |
| `extract.py` | python | `_import_python`, `_extract_python_rationale`, `_python_under_type_checking`, `_python_import_bindings`, `_is_autogenerated_python`, `_PYTHON_CONFIG` (+1 more) | 398 | 336 | `*_CONFIG`, `_import_<lang>` handler, `extract_<lang>` wrapper + source pre-normalisers |
| `extractors/engine.py` | scala | `_scala_extra_walk`, `_scala_collect_type_refs`, `_scala_member_nid`, `_scala_extension_receiver_name`, `_scala_type_parameters_in_scope`, `_scala_collect_context_bounds` (+4 more) | 285 | 257 | language hooks referenced by `_extract_generic` / config |
| `extractors/engine.py` | php | `_php_get_route_name`, `_php_receiver_type_table`, `_php_member_nid`, `_php_extra_walk`, `_php_collect_type_refs`, `_php_declared_type_name` (+6 more) | 262 | 234 | language hooks referenced by `_extract_generic` / config |
| `extractors/resolution.py` | python | `_resolve_python_module_path`, `_resolve_python_namespace_dir`, `_PYTHON_STDLIB_MODULE_NAMES`, `_probe_python_module_candidate`, `_is_python_package_dir`, `_probe_declared_python_module_candidate` | 193 | 162 | import-target resolution used while extracting (not cross-file passes) |
| `extract.py` | php | `extract_php`, `_import_php`, `_PHP_CONFIG`, `_php_mask_to_script_blocks`, `_php_blank_unparsed_casts`, `_PHP_UNPARSED_CAST_RE` (+2 more) | 182 | 145 | `*_CONFIG`, `_import_<lang>` handler, `extract_<lang>` wrapper + source pre-normalisers |
| `extractors/python_scope.py` | python | `_python_param_shadow_checker`, `_python_param_names` | 90 | 83 | Python param-shadow helper used by walker |
| `extract.py` | kotlin | `_import_kotlin`, `_KOTLIN_CONFIG`, `extract_kotlin` | 86 | 58 | `*_CONFIG`, `_import_<lang>` handler, `extract_<lang>` wrapper + source pre-normalisers |
| `extract.py` | java | `_import_java`, `_JAVA_CONFIG`, `extract_java` | 59 | 53 | `*_CONFIG`, `_import_<lang>` handler, `extract_<lang>` wrapper + source pre-normalisers |
| `extract.py` | swift | `_import_swift`, `_SWIFT_CONFIG`, `extract_swift` | 54 | 43 | `*_CONFIG`, `_import_<lang>` handler, `extract_<lang>` wrapper + source pre-normalisers |
| `extract.py` | scala | `_SCALA_CONFIG`, `_import_scala`, `extract_scala` | 52 | 35 | `*_CONFIG`, `_import_<lang>` handler, `extract_<lang>` wrapper + source pre-normalisers |
| `extract.py` | lua | `_import_lua`, `_LUA_CONFIG`, `extract_lua` | 43 | 40 | `*_CONFIG`, `_import_<lang>` handler, `extract_<lang>` wrapper + source pre-normalisers |
| `extractors/resolution.py` | lua | `_resolve_lua_import_target` | 36 | 33 | import-target resolution used while extracting (not cross-file passes) |
| `extractors/engine.py` | lua | `_lua_pre_scan_field_collisions`, `_lua_is_require_call`, `_lua_field_name`, `_lua_field_leaf` | 33 | 32 | language hooks referenced by `_extract_generic` / config |
| `extract.py` | ruby | `_RUBY_CONFIG`, `_ruby_sanitize_method_name`, `extract_ruby` | 32 | 27 | `*_CONFIG`, `_import_<lang>` handler, `extract_<lang>` wrapper + source pre-normalisers |
| `extract.py` | groovy | `_GROOVY_CONFIG`, `extract_groovy` | 24 | 20 | `*_CONFIG`, `_import_<lang>` handler, `extract_<lang>` wrapper + source pre-normalisers |
| `extractors/resolution.py` | cpp_c | `_resolve_c_include_path` | 12 | 11 | import-target resolution used while extracting (not cross-file passes) |
| `extractors/models.py` | js_ts | `_WORKSPACE_PACKAGE_CACHE`, `_JS_CACHE_BYPASS_SUFFIXES` | 2 | 2 | module constants used by JS/TS hooks |
| **T2 subtotal** | | | **11463** | **10180** | |

Notes: (a) `extractors/engine.py` rows in T2 are the helpers `_extract_generic` calls directly. If a language is dropped, its helpers go and the matching guarded branches inside `_extract_generic` must be deleted by hand. (b) `_extract_generic` itself is counted once, in T0.

---

## 3. Cross-file resolvers and what to lift from `extract()`

### 3a. Resolver passes (marginal lines over T0–T2; shared helpers are counted once, in the first group that needs them)

| group | entry functions | own raw | marginal raw | marginal SLOC | purpose / where |
|---|---|---:|---:|---:|---|
| cross-file (shared): import→symbol edges, id disambiguation | `_resolve_cross_file_imports`, `_disambiguate_colliding_node_ids`, `_augment_symbol_resolution_edges`, `_rewire_unique_stub_nodes` | 1010 | 3253 | 2781 | cross-file import → class/function edges, symbol-resolution facts, colliding-id disambiguation, stub-node rewiring (the only place a call/import is bound to a *target in another file*) <br>*where:* `extractors/resolution.py` 46, `extract.py` 9, `extractors/models.py` 8, `extractors/csharp.py` 3 |
| python | `_resolve_python_member_calls`, `_suppress_ambiguous_python_imports`, `_repoint_python_package_imports`, `_repoint_python_sibling_imports`, `_repoint_python_sys_path_imports` | 945 | 2524 | 2131 | receiver-typed `obj.method()` for Python, plus the three import "repoint" passes and ambiguous-import suppression <br>*where:* `extract.py` 48, `extractors/powershell.py` 4 |
| js/ts | `_resolve_typescript_member_calls` | 275 | 327 | 254 | receiver-typed member calls for JS/TS <br>*where:* `extract.py` 4 |
| java/kotlin | `_resolve_java_member_calls`, `_resolve_cross_file_java_imports`, `_resolve_java_type_references`, `_resolve_jvm_references`, `resolve_kotlin_interface_dispatch` | 857 | 1189 | 1039 | Java member calls, type refs, JVM reference resolution, Kotlin interface dispatch <br>*where:* `interface_dispatch.py` 9, `extract.py` 7, `extractors/resolution.py` 3, `kotlin_dispatch.py` 2 |
| c# | `_resolve_csharp_member_calls`, `_resolve_csharp_extension_calls`, `_resolve_cross_file_csharp_imports`, `_resolve_csharp_type_references`, `_merge_csharp_partial_class_nodes`, `resolve_csharp_interface_dispatch` | 1174 | 1700 | 1465 | C# member/extension calls, type refs, partial-class merge, interface dispatch <br>*where:* `extract.py` 9, `extractors/csharp.py` 8, `csharp_dispatch.py` 2 |
| c/c++/objc | `_resolve_cpp_member_calls`, `_resolve_objc_member_calls`, `_resolve_c_include_edges`, `_merge_decl_def_classes`, `_merge_cpp_forward_classes`, `_merge_cpp_member_declarations`, `_attach_cpp_out_of_line_methods` | 1077 | 1387 | 1195 | C/C++/ObjC member calls, `#include` edges, header/impl class merging <br>*where:* `extractors/resolution.py` 10, `extract.py` 5, `cpp_resolution.py` 2 |
| php | `_resolve_php_member_calls`, `_resolve_php_type_references` | 428 | 453 | 399 | PHP member calls + type refs <br>*where:* `extractors/resolution.py` 4, `extract.py` 1 |
| swift | `_resolve_swift_member_calls`, `_merge_swift_extensions`, `resolve_swift_protocol_dispatch` | 330 | 331 | 256 | Swift member calls, extension merge, protocol dispatch <br>*where:* `extract.py` 2, `swift_dispatch.py` 2 |
| go | `_resolve_go_member_calls`, `_resolve_go_type_references`, `_merge_go_package_types`, `resolve_go_interface_dispatch` | 450 | 465 | 382 | Go member calls, type refs, package-type merge, interface dispatch <br>*where:* `extractors/resolution.py` 5, `go_dispatch.py` 4, `extract.py` 1 |
| rust | `_resolve_rust_self_member_calls`, `rust_scoped_call_survivors` | 216 | 233 | 197 | Rust `self.` member calls + scoped-call survivor filter <br>*where:* `symbol_resolution.py` 2, `extract.py` 1 |
| ruby | `resolve_ruby_member_calls` | 448 | 477 | 410 | Ruby member-call resolver (`ruby_resolution.py`) <br>*where:* `ruby_resolution.py` 7 |
| bash | `resolve_bash_source_edges` | 151 | 183 | 161 | `source` edges between shell scripts <br>*where:* `symbol_resolution.py` 4 |
| **Resolver subtotal** | | | **12522** | **10670** | |

Also in scope but tiny: `resolver_registry.py` (`run_language_resolvers`, ~30 lines; the only registered resolver upstream is Markdown mentions, so **stub: call our own list**).

### 3b. `extract()` body — decision per section (approximate line ranges in `extract.py` @ v0.9.122, derived from the statement outline; boundaries may be off by a few lines)

| lines | what it does | decision |
|---|---|---|
| 12591–12631 | tree-sitter version check, recursion limit, cache clears, root inference | **stub** (we pass root; keep version check) |
| 12669–12760 | language overrides, content-hash cache lookup, parallel/sequential extract | **remove** cache + `ProcessPoolExecutor`; **copy** `_extract_sequential` (35) + `_get_extractor` (67, rewritten to our 40-entry dispatch) |
| 12760–13000 | failed/empty/syntax-error/symbol-less warnings, manifest stamping | **remove** (keep only the per-file `error`/parse-error fields in the result) |
| 13002–13045 | Terraform prepare, C++ reconciliation, incremental-corpus additions | **remove** (terraform out of scope; incremental corpus handled by our own cache) |
| 13046–13075 | callable-id index; merge decl/def classes; merge Go package types | **lift** (call functions listed in §3a) |
| 13075–13600 | id remap / prefix remap / stem forms / out-of-root relativisation | **keep (decided, §8 D3)**: rewrites ids to `{parent_dir}_{stem}`; resolvers key on the remapped ids. Lift as a function (~0.4k SLOC est.) |
| 13596–13740 | Python repoint passes, Swift ext merge, id disambiguation, C# partial merge, `_resolve_cross_file_imports` and per-language type-ref passes | **lift** (§3a) |
| 13740–13890 | Bash `source`, C includes, JVM refs, `run_language_resolvers` | **lift** (bash, c include, jvm) / **stub** registry |
| **14010–14444** | **shared direct-call pass over `all_raw_calls` (435 lines)** — binds `raw_calls` to nodes in other files; assigns `INFERRED` + `confidence_score` | **lift into a function** (core of edge resolution) |
| 14461–14480 | Go package-file handling | **lift** with Go |
| 14496–14735 | pytest-fixture stamp, C++ condition provenance, out-of-root path portability, ext-id remap | **remove** except `_stamp_cpp_condition_provenance` if C++ kept |
| 14737–14754 | `return {nodes, edges, …}` | **replace** with our adapter output |
| 14765–14829 | `collect_files` | **remove** (files come from the git diff) |

Inline lifts total ≈ **0.7–1.1k raw** (dominated by the 435-line call pass).

---

## 4. Out-of-scope imports — decision table

| imported from (module → symbols) | used by | decision | reason |
|---|---|---|---|
| `graphify.cache` → `load_cached`, `save_cached` | `extract()` | **remove** | caching out of scope; we cache by content hash in SQLite |
| `graphify.detect` → `collect_files` deps: `_is_ignored`, `_load_graphifyignore`, `_is_noise_dir`, `_resolves_under_root`, `_is_installed_graphify_file`, `CODE_EXTENSIONS`, `_shebang_interpreter` | `collect_files`, `_get_extractor`, warnings | **remove** | file discovery comes from our git diff; shebang detection not needed |
| `graphify.detect` → `_find_vcs_root` (14 lines) | `_find_js_project_anchor` (`resolution.py`) | **stub** | return project root we are given |
| `graphify.paths` → `take_preread_bytes` (6) | `base._read_source_bytes` | **stub** | read the file directly |
| `graphify.paths` → `disambiguate_ambiguous_candidates` (58, closure 175) | direct-call pass, `symbol_resolution` | **copy** | decides unique vs ambiguous target; core to resolution |
| `graphify.paths` → everything else (graph.json IO, `os_long_path`, networkx loaders) | — | **remove** | output plumbing |
| `graphify.rcfile` → `effective_suffix` (12), `get_language_overrides` (2), `activate_language_overrides`, `cache_salt`, `set_language_overrides` | resolution, robot, csharp, ocaml, interface_dispatch | **stub** | `effective_suffix = path.suffix.lower()`, overrides = `{}`, rest no-op |
| `graphify.security` → `sanitize_metadata` (20), `redact_secrets` (10) | razor, commonlisp, engine, objc, bash | **stub** | label/secret scrubbing for LLM output; identity or control-char strip |
| `graphify.build` → `_is_file_node_label` (12) | `ruby_resolution` | **copy** | 12-line predicate; drop the rest of `build.py` (3,684 lines) |
| `graphify.cargo_introspect` → `package_name` (21) | Rust crate lookup, `extract.py` L5121 | **copy (optional)** | only if Rust cross-crate resolution is kept; else remove |
| `graphify.mcp_ingest`, `manifest_ingest` | `extract()` dispatch for MCP/package manifests | **remove** | manifests are parsed by our own stage (spec: manifests + config) |
| `graphify.markdown_resolution`, `extractors.markdown`, `extractors.liquid`, `extractors.css`, `extractors.shopify_theme_json` | `extract()` dispatch | **remove** | docs / web assets out of scope |
| `graphify.extractors.json_config`, `yaml_config`, `sln`, `terraform`, `dm`, `pascal_forms`; `dfm_resolution`; `extract_slnx/csproj/xaml/lpk/vue/svelte/astro/ejs` | `extract()` dispatch | **remove** | config/data/form files out of scope; shrink `_DISPATCH` from 58 to ~40 entries |
| `graphify.google_workspace` | `detect` | **remove** | not reachable once `detect` is gone |
| `graphify.symbol_resolution` → `resolve_bash_source_edges`, `rust_scoped_call_survivors` | `extract()` | **copy** those two only | in-scope resolvers (accounted in §3a) |
| `graphify.symbol_resolution` → `resolve_cross_file_raw_calls`, `resolve_python_import_guided_calls`, `build_label_index`, … | nothing in `extract()` | **remove** | not on the extraction path (dead for our entry points) |
| `graphify.cluster`, `analyze`, `export`, `wiki`, `serve`, `cli`, `llm`, `watch`, `report`, `hooks`, `install`, `dedup`, … | not imported by the closure | **remove** | verified unreachable from the 40 extractor entry points |
| `networkx`, `numpy`, `rapidfuzz`, `pyyaml` (declared deps) | not imported by any in-scope module | **remove** | not needed at runtime for extraction |

From the per-file extractors the closure crosses the out-of-scope boundary at **only six small symbols** (`_find_vcs_root`, `take_preread_bytes`, `effective_suffix`, `get_language_overrides`, `redact_secrets`, `sanitize_metadata`); the resolvers add three more (`disambiguate_ambiguous_candidates`, `package_name`, `_is_file_node_label`). That is why stubbing is cheap.

---

## 5. Third-party packages required

Runtime (all Python; versions are upstream's constraints at v0.9.122):

| package | covers |
|---|---|
| `tree-sitter` `>=0.25,<0.26` | parser runtime |
| `tree-sitter-python`, `-javascript`, `-typescript` (also provides TSX), `-go`, `-rust`, `-java`, `-groovy`, `-c`, `-cpp`, `-ruby`, `-c-sharp`, `-kotlin`, `-scala`, `-php`, `-swift`, `-lua`, `-zig`, `-powershell`, `-elixir`, `-objc`, `-julia`, `-verilog`, `-fortran`, `-bash` | core grammars (pins as upstream) |
| `tree-sitter-pascal`, `-ocaml`, `-commonlisp`, `-sql`, `-vb-dotnet==0.3.0`, `-solidity==1.2.13` | extra-only grammars |
| `tree-sitter-language-pack==0.11.0` | R and Erlang grammars |
| `robotframework>=4.0` | Robot Framework parser (`robot.api`) |

**Not required** (declared by Graphify but not imported by in-scope code): `networkx`, `numpy`, `rapidfuzz`, `pyyaml`, `tree-sitter-json`, `tree-sitter-hcl`, `tree-sitter-dm`, `graspologic`, and all LLM/MCP/viz extras. Python **≥3.11.5**. Apache-2.0 requires keeping upstream `LICENSE`/`NOTICE` with vendored files.

---

## 6. Totals and the 8k budget

| piece | raw | SLOC |
|---|---:|---:|
| T0 shared core (incl. all 5,565 lines of `_extract_generic`) | 7,001 | 5,408 |
| T1 standalone + custom (24 modules) | 13,316 | 10,927 |
| T2 generic-language hooks (12 languages) | 11,463 | 10,180 |
| **Per-file extraction subtotal** | **31,780** | **26,515** |
| Cross-file resolver groups (§3a) | 12,522 | 10,670 |
| `extract()` inline lifts (§3b) | ~900 | ~800 |
| **Full scope total** | **≈45,200** | **≈38,000** |

Inside T0, `_extract_generic` splits into ≈**1.7k language-agnostic** lines and ≈**3.8k language-guarded** lines (estimate). Language-agnostic shared core ≈ **3.2k raw (≈2.6k SLOC)** once the guarded branches are removed.

### Per-language cost ladder (raw lines; cost of adding that language)

`hooks/extractor` = its T1/T2 rows; `engine branch` = estimated guarded lines inside `_extract_generic` (generic langs only); `resolver` = §3a group (Java and Kotlin share one group; Swift/Go/Rust etc. as listed). `total` = hooks/extractor + engine branch (resolvers excluded).

| language | hooks / extractor raw | SLOC | engine branch (est.) | resolver raw | total (excl. resolver) |
|---|---:|---:|---:|---:|---:|
| js_ts | 3371 | 2814 | 172 | 327 | 3543 |
| python | 1789 | 1613 | 871 | 2524 | 2660 |
| csharp | 1606 | 1447 | 511 | 1700 | 2117 |
| cpp_c | 1466 | 1385 | 275 | 1387 | 1741 |
| swift | 492 | 458 | 794 | 331 | 1286 |
| sql | 1225 | 971 | – | – | 1225 |
| rust | 1158 | 943 | – | 233 | 1158 |
| java | 764 | 724 | 282 | 1189 | 1046 |
| go | 1036 | 876 | – | 465 | 1036 |
| solidity | 1027 | 913 | – | – | 1027 |
| pascal | 955 | 797 | – | – | 955 |
| kotlin | 540 | 493 | 324 | – | 864 |
| objc | 843 | 664 | – | – | 843 |
| ruby | 518 | 450 | 209 | 477 | 727 |
| bash | 652 | 460 | – | 183 | 652 |
| dart | 637 | 484 | – | – | 637 |
| php | 444 | 379 | 178 | 453 | 622 |
| commonlisp | 557 | 470 | – | – | 557 |
| elixir | 541 | 441 | – | – | 541 |
| scala | 337 | 292 | 201 | – | 538 |
| julia | 494 | 400 | – | – | 494 |
| cobol | 466 | 393 | – | – | 466 |
| fortran | 436 | 349 | – | – | 436 |
| vbnet | 432 | 393 | – | – | 432 |
| powershell | 432 | 341 | – | – | 432 |
| r | 406 | 357 | – | – | 406 |
| verilog | 373 | 306 | – | – | 373 |
| ocaml | 358 | 274 | – | – | 358 |
| robot | 288 | 224 | – | – | 288 |
| erlang | 286 | 263 | – | – | 286 |
| zig | 240 | 194 | – | – | 240 |
| apex | 207 | 186 | – | – | 207 |
| razor | 195 | 175 | – | – | 195 |
| lua | 112 | 105 | 24 | – | 136 |
| blade | 72 | 53 | – | – | 72 |
| groovy | 24 | 20 | 0 | – | 24 |

Reading it: **~8k SLOC ≈ shared core (~2.6k) + Python (~2.3k) + JS/TS (~3.0k)**, per-file extraction only, no cross-file resolvers. Adding resolvers for those two roughly doubles it (Python 2.5k + JS/TS 0.3k + shared cross-file 3.3k raw). The 24 standalone/custom modules together cost **10.9k SLOC** and do not need the engine at all.

Possible waves (cumulative SLOC, approximate; engine branch lines converted at ~0.76 SLOC/raw): **A** core + Python + JS/TS ≈ 7.8k → **B** + Go, Rust, Java ≈ 10.6k → **C** + C/C++, C#, Ruby, PHP, Kotlin, Swift, Scala (and Lua/Groovy, ~0.2k) ≈ 17.4k → **D** + the 22 remaining standalone/custom modules ≈ 26.5k → **E** + cross-file resolvers and `extract()` lifts ≈ 38k.

---

## 7. Open questions (need your decision before copying)

1. **Budget vs scope.** The ~8k target and "all 33 + 7" are incompatible (≈38k SLOC full). Do you want (a) waves as above starting with A, (b) a higher ceiling (e.g. ~20k), or (c) a different first language set?
2. **Are resolvers required for v1?** Per-file extraction already yields intra-file edges and unresolved `raw_calls`; cross-file binding (the 12.5k raw) is what produces `known` links to other files. Spec §"Use graphify resolver for edges" implies yes. Confirm, and whether all languages need them or only the first wave.
3. **Id remapping.** Upstream remaps node ids to `{parent_dir}_{stem}` before resolvers run (≈480 lines, §3b). I propose dropping it and passing repo-relative paths. Confirm, or ask me to verify equivalence on a fixture first.
4. **Status vocabulary.** I propose the §0.4 mapping (EXTRACTED→known, INFERRED→known/ambiguous by score, unresolved→unknown, no-node import→external) implemented in our adapter, not in vendored code. OK?
5. **Runtime.** Vendored code is Python 3.11.5+. Do you accept a Python worker process called from the TypeScript analyze package, or do you want this scoped differently?
6. **Language set.** Confirm the 33-language list in §1 (notably: DM excluded as Windows-only; JSON/HCL/YAML excluded as config; TSX counted separately).
7. **Pruning vs verbatim.** Keeping `_extract_generic` verbatim is the safest for parity testing against `_ref/.venv`, but costs +3.8k raw for languages you may not ship. Prune guarded branches per wave (edit) or keep verbatim?

---

## 8. Decisions (answers to §7, 2026-11-28)

| # | decision |
|---|---|
| D1 | **First wave = core + Python + JS/TS (incl. TSX).** Condition: the language set must cover our own repo. Checked: the repo is TypeScript (25 `.ts`) plus JSON/Markdown/`.scm`, which JS/TS covers. Python is in the wave by choice, not because our code needs it. |
| D2 | **Cross-file resolvers are required** (Python + JS/TS groups, plus the shared cross-file group). |
| D3 | **Keep Graphify's id remapping** (answer "no" to dropping it). Interpreted as: do not drop the remap pass; keep it, and do not rely on repo-relative paths alone. |
| D4 | **Status vocabulary derived in our adapter** (EXTRACTED→known, INFERRED→known/ambiguous by score, unresolved→unknown, no-node import→external). |
| D5 | **Python runtime**: no decision yet (asked for clarification). Default if unchanged: a small Python worker process that the TypeScript package calls with JSON in/out. |
| D6 | **Language list in §1 confirmed** (33 grammars; DM, JSON, YAML, HCL excluded). |
| D7 | **Prune** the language-guarded branches in `_extract_generic` for languages we do not ship, rather than keeping it verbatim. |

### Revised wave-A estimate (SLOC, approximate)

| piece | SLOC |
|---|---:|
| Shared core, language-agnostic (§6) | ~2.6k |
| Python hooks + pruned engine branches | ~2.3k |
| JS/TS hooks + pruned engine branches | ~2.9k |
| **Per-file extraction (old "wave A")** | **~7.8k** |
| Resolvers: shared cross-file group (2.8k) + Python (2.1k) + JS/TS (0.25k) | ~5.2k |
| `extract()` inline lifts (direct-call pass etc.) | ~0.8k |
| Id remapping (D3) | ~0.4k |
| **Wave A total with resolvers** | **~14k** |

So D1 + D2 + D3 together exceed the original ~8k target by roughly 6k SLOC. Per-file extraction alone still fits. The shared cross-file group (2.8k SLOC) is the largest single resolver cost; it includes the symbol-resolution fact machinery for JS/Python imports. Whether part of it can be trimmed is a question for the copy phase, not this manifest.

### Still open
- **D5** (see above).
- Whether ~14k SLOC for wave A is acceptable, given D2 and D3.

## 9. Local changes to vendored code (after Phase 2)

Every one is marked `LOCAL CHANGE` in the source; upstream `nodes`/`edges` output is unchanged (golden parity test).

| Phase | File | Change |
|---|---|---|
| 5 | `vendor/graphify_core/pipeline.py` | `extract()` no longer discards unresolved raw calls: it returns an extra `unresolved_calls` list (caller, callee, receiver, line, `status` = `ambiguous`/`unresolved`, `reason`, `candidates`). Two `continue` sites record why (`ambiguous_name`, `no_import_evidence`). Calls Graphify drops by design (builtins, parameters, local data) are still not reported. |
