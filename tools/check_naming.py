#!/usr/bin/env python3
"""Check the C++ naming rule of CONTRIBUTING.md.

    python tools/check_naming.py

Types and enum values are PascalCase. Every other name (functions, fields, parameters,
locals) is snake_case: lowercase words joined by underscores (rest_strain, newton_tol,
set_external_wrench). A math symbol keeps its own case, as in the papers (q, qd, Phi, Omega,
J, dR, xi_star, Phi_Z1, dID_dq, Omega_hat_p2, Adjoint_SE3, co_Adjoint_SE3), and may be glued to its
decorations (compute_gTTd, Omegad). An acronym keeps its capitals (compute_ID_jacobians).
A count is n_ and a name (n_dof), and its accessor num_ (num_joints()); constants and
macros are ALL_CAPS; a private field may end in _. The check: no capitalized word inside a
name (computePose, newtonTol), num_ only on a function (num_joints, not a field num_driven),
no integer named as a glued or spelled-out count (ndof, step_count, number_of_samples:
n_dof, n_steps, n_samples), and no parameter ending in _ (only a field may). Names from
other libraries (std, Eigen, Coal, nanobind, ImGui, ...) and string literals (Python names,
command-line keys, file elements) are not checked.

Scans include/, src/, apps/, bindings/, tests/, benchmarks/ and examples/; prints each
offending name with its first location and exits with 1 if there is any.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIRS = ("include", "src", "apps", "bindings", "tests", "benchmarks", "examples")
SUFFIXES = (".hpp", ".cpp", ".h")

# Symbols and acronyms written with capitals inside a name; they keep their case.
SYMBOLS = {"Omega", "Omegad", "Omegadd", "Phi", "PHI", "Sigma", "Upsilon", "Delta",
           "Psi", "Mbar", "Hff", "Jbase", "Rdiag", "Tneg", "Tpos", "GREta", "AinvJ", "Ainv", "Qd", "Qdd",
           "Jcw", "Jc", "Gw", "Vd", "Ma", "Ad", "Mtz", "Adjoint", "Rinv", "Yu", "Eq", "Td", "Itheta", "Rbot"}
# Capital symbols that may start a name (a matrix over time, a capital Greek letter).
START_SYMBOLS = SYMBOLS | {"Lambda", "Gamma", "Theta", "Xi"}
ACRONYMS = {"ID", "FD", "FEM", "DAE", "IK", "CS", "SE3", "LLT", "LU", "QR", "NCP", "ICF", "ADMM", "IMEX", "GL",
            "VP", "AABB", "GJK", "EPA", "CSV", "PNG", "HURDF", "URDF", "SDF", "XML", "RGB", "RGBA", "UI", "MP",
            "STL", "OpenMP", "CPU", "GPU", "API", "FK", "TDCR", "DOF", "EE", "COM"}
WORD = re.compile(r"[A-Z][a-z]{2,}[a-z0-9]*|(?:At|By|In|Of|To|On|Or|No|Us|Ms|Lu|Up|Is|Ok|If|As|Vs|Lo|Hi)(?![a-z])")
KEEP = sorted(SYMBOLS | ACRONYMS, key=len, reverse=True)


def _split(part: str) -> list:
    """Split an underscore-free part at capitalized words; words lowercased, symbols kept."""
    chunks, cur, j = [], "", 0
    while j < len(part):
        sym = next((a for a in KEEP if part.startswith(a, j) and j > 0 and not re.fullmatch(r"d\d?", cur)
                    and (part[j - 1].islower() or part[j - 1].isdigit())
                    and (j + len(a) == len(part) or not part[j + len(a)].islower() or a in SYMBOLS)), None)
        if sym:
            if cur: chunks.append(cur)
            chunks.append(sym); cur = ""; j += len(sym); continue
        m = WORD.match(part, j)
        if m and j > 0 and not any(part.startswith(g, j) and (j + len(g) == len(part) or not part[j + len(g)].islower())
                                   for g in KEEP):
            if cur: chunks.append(cur)
            chunks.append(m.group(0).lower()); cur = ""; j = m.end(); continue
        # a word glued to a capital symbol (icfVc, ncpMu_roll) needs an underscore: icf_vc;
        # so does a symbol glued to its index (gA, yN -> g_A, y_N), but not d of a
        # derivative (dR, dID_dq) or the g of compute_gT
        if part[j].isupper() and (re.fullmatch(r"[a-z]{2,}", cur)
                                  or (j == 1 and cur.islower() and cur != "d" and not part.startswith("gT"))):
            chunks.append(cur); cur = ""
        cur += part[j]; j += 1
    if cur: chunks.append(cur)
    return chunks


def convert(name: str) -> str:
    """The snake_case name the rule asks for."""
    if re.fullmatch(r"[A-Z0-9_]+", name):
        return name
    lead = name[: len(name) - len(name.lstrip("_"))]
    trail = name[len(name.rstrip("_")):]
    out = []
    for k, part in enumerate(p for p in name.strip("_").split("_") if p):
        chunks = _split(part)
        # a later part that starts with a capitalized word (rest_strain_Fn) is a word, not a symbol
        if k > 0 and chunks and re.fullmatch(r"[A-Z][a-z]+[a-z0-9]*", chunks[0]) and chunks[0] not in START_SYMBOLS:
            chunks[0] = chunks[0].lower()
        out.extend(chunks)
    return lead + "_".join(out) + trail


def is_symbol(word: str) -> bool:
    return re.fullmatch(r"[A-Za-z]\d*", word) is not None or word in SYMBOLS


def allowed(name: str, external: set) -> bool:
    if name in external or name.startswith(EXTERNAL_PREFIXES) or EXTERNAL_RE.fullmatch(name):
        return True
    return convert(name) == name


camel = convert  # kept for scripts that import it

# Names of other libraries and of the language that are not qualified where they are used.
EXTERNAL = set("""
static_cast dynamic_cast const_cast reinterpret_cast thread_local wchar_t char8_t char16_t char32_t
size_t ptrdiff_t time_t uintmax_t intmax_t uintptr_t intptr_t nullptr_t align_val_t nothrow_t
int8_t int16_t int32_t int64_t uint8_t uint16_t uint32_t uint64_t maybe_unused
push_back pop_back emplace_back emplace_front push_front try_emplace c_str to_string has_value value_or
find_if find_first_of any_of all_of none_of for_each copy_n max_element min_element upper_bound lower_bound
fetch_add fetch_sub memory_order_relaxed memory_order_acquire memory_order_release get_id this_thread
time_since_epoch duration_cast steady_clock high_resolution_clock system_clock time_point
error_code copy_options overwrite_existing is_directory is_regular_file create_directories remove_all
temp_directory_path read_symlink file_size lexically_normal weakly_canonical replace_extension
replace_filename generic_string recursive_directory_iterator directory_iterator istreambuf_iterator
sregex_iterator uniform_real_distribution uniform_int_distribution numeric_limits quiet_NaN
unique_ptr shared_ptr weak_ptr make_unique make_shared make_tuple aligned_allocator enable_if_t
is_base_of is_same_v type_traits invalid_argument runtime_error logic_error out_of_range bad_alloc
localtime_s localtime_r aligned_alloc _aligned_malloc _aligned_free __builtin_return_address
Dl_info dli_fname dladdr
property_tree ptree_error xml_parser read_xml get_child get_child_optional get_optional get_value add_child
def_ro def_rw def_prop_ro def_prop_rw def_static def_submodule kw_only rv_policy reference_internal keep_alive
gil_scoped_release gil_scoped_acquire python_error type_error c_contig
PyErr_CheckSignals PyErr_SetString PyErr_WarnEx PyExc_FileNotFoundError PyExc_UserWarning
security_margin penetration_depth enable_contact num_max_contacts cached_gjk_guess
cached_support_func_guess gjk_initial_guess nearest_points contact_patch aabb_local collision_object
BVH_model mesh_loader default_preallocated_size BVHModelPtr_t num_vertices num_points
Zero Identity Ones Random Constant Unit UnitX UnitY UnitZ LinSpaced set_is_malloc_allowed
parent_path trim_whitespace root_path relative_path has_filename has_extension has_parent_path
Eigen Assimp Quaterniond Matrix2d MatrixBase Lower StrictlyUpper Upper lpNorm bottomRows topRows triangularView
Get Release Size Pos GetModuleFileNameW AngleAxisd GetCenter HasVertexColors AddFontFromFileTTF
WorkPos WorkSize AddRectFilledMultiColor SetValue setZero allFinite cwiseAbs setConstant solveInPlace
computeLocalAABB halfLength radiusTop radiusBottom
omp_get_max_threads omp_get_num_procs omp_set_num_threads omp_get_thread_num omp_get_num_threads
""".split())
EXTERNAL_PREFIXES = ("ImGui", "aiProcess_", "Py", "omp_", "GL_", "GLFW", "glfw", "__", "_NS", "GLAD", "GLsize")
# OpenGL, glad, Assimp, ImGui and Win32 names
EXTERNAL_RE = re.compile(r"(gl|glad)[A-Z]\w*|GL[a-z]\w*|ai[A-Z]\w*|Im[A-Z][a-z]\w*|SH[A-Z]\w*|I[A-Z][a-z]+Store|m[A-Z]\w*")
EXTERNAL_NAMESPACES = {"std", "Eigen", "boost", "pt", "nb", "coal", "fs", "chrono", "filesystem",
                       "ImGui", "Assimp", "this_thread", "property_tree"}

TOKEN = re.compile(r'//[^\n]*|/\*.*?\*/|R"(\w*)\(.*?\)\1"|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\''
                   r'|^[ \t]*#[^\n]*|\b[A-Za-z_]\w*\b|::|->|\S', re.S | re.M)
IDENT = re.compile(r"[A-Za-z_]\w*$")


def source_files():
    return sorted(p for d in DIRS for p in (ROOT / d).rglob("*") if p.suffix in SUFFIXES)


def tokens(text: str):
    """(kind, text, start) with kind 'code', 'comment', 'string' or 'pre'."""
    for m in TOKEN.finditer(text):
        t = m.group(0)
        if t.startswith(("//", "/*")):
            yield "comment", t, m.start()
        elif t.startswith(('"', "'", 'R"')):
            yield "string", t, m.start()
        elif t.lstrip().startswith("#"):
            yield "pre", t, m.start()
        else:
            yield "code", t, m.start()


def scan():
    """{name: (file, line)} of every name that breaks the rule, and the set of external names."""
    texts = {p: p.read_text(encoding="utf-8", errors="replace") for p in source_files()}
    external = set(EXTERNAL)
    for text in texts.values():  # anything qualified by another library's namespace
        prev2 = prev = ""
        for kind, t, _ in tokens(text):
            if kind != "code":
                continue
            if IDENT.match(t) and prev == "::" and prev2 in EXTERNAL_NAMESPACES:
                external.add(t)
            prev2, prev = prev, t
    # a name used only after . -> or :: (never declared or used bare here) belongs to another library
    bare, member = set(), set()
    for text in texts.values():
        toks = [t for k, t, _ in tokens(text) if k == "code"]
        for i, t in enumerate(toks):
            if IDENT.match(t):
                (member if i and toks[i - 1] in (".", "->", "::") else bare).add(t)
    external |= member - bare
    types, enumerators = set(), set()  # our own types and enum values
    code = {p: [(t, s) for k, t, s in tokens(text) if k == "code"] for p, text in texts.items()}
    for toks in code.values():
        words = [t for t, _ in toks]
        for i, t in enumerate(words[:-2]):
            if t in ("class", "struct", "enum", "union"):
                types.add(words[i + 2] if words[i + 1] in ("class", "struct") else words[i + 1])
            elif t == "using" and words[i + 2] == "=":
                types.add(words[i + 1])
            elif t in ("typename",) or (t == "class" and i and words[i - 1] in ("<", ",")):
                types.add(words[i + 1])
            elif t == "typedef":
                k = i
                while k < len(words) and words[k] != ";":
                    k += 1
                types.add(words[k - 1])
            if t == "enum":
                k = i + 1
                while k < len(words) and words[k] != "{" and words[k] != ";":
                    k += 1
                depth, expect, k = 1, True, k + 1
                while k < len(words) and depth and words[k - 1] != ";":
                    w = words[k]
                    if w == "{": depth += 1
                    elif w == "}": depth -= 1
                    elif w == ",": expect = True
                    elif expect and IDENT.match(w): enumerators.add(w); expect = False
                    k += 1
    functions = {t for toks in code.values() for (t, _), (n, _) in zip(toks, toks[1:]) if n == "("}
    bad = {}
    for path, toks in code.items():
        text = texts[path]
        counts = integer_names([t for t, _ in toks])
        depth = 0
        for i, (t, start) in enumerate(toks):
            depth += (t == "(") - (t == ")")
            if not IDENT.match(t) or t in bad:
                continue
            if t in types or t in enumerators:
                continue
            if (not allowed(t, external) or (t.startswith("num_") and t not in functions and t not in external)
                    or (t in counts and t not in functions and t not in WORDS and GLUED_COUNT.fullmatch(t))
                    or underscore_parameter(toks, i, depth)):
                bad[t] = (path, text.count("\n", 0, start) + 1)
    return bad, external


def underscore_parameter(toks, i, depth) -> bool:
    """A parameter (or a for-loop variable) ending in _: only a field may (Type name_, / Type name_)."""
    t = toks[i][0]
    if depth <= 0 or not t.endswith("_") or t.startswith("_") or i + 1 >= len(toks):
        return False
    prev, nxt = toks[i - 1][0], toks[i + 1][0]
    if nxt not in (",", ")", "="):
        return False
    if prev in ("&", "*"):  # Type& name_ (a declaration), not f(a, &x_) or dt * x_
        before = toks[i - 2][0]
        return before == ">" or (IDENT.match(before) is not None and (before[0].isupper() or before in BUILTIN_TYPES))
    return IDENT.match(prev) is not None and (prev[0].isupper() or prev in BUILTIN_TYPES)


BUILTIN_TYPES = {"int", "double", "float", "bool", "char", "auto", "long", "unsigned", "short", "size_t", "Index"}


INTEGER_TYPES = {"int", "Index", "size_t", "long", "unsigned", "short", "int64_t", "uint64_t", "int32_t", "uint32_t"}
# an integer named as a count glued to n (ndof, nele) or spelled out (step_count, number_of_samples);
# the rule is n_dof, n_ele, n_steps, n_samples. English words are not counts.
GLUED_COUNT = re.compile(r"n[a-z]{1,4}\d*|\w*count\w*|number_of_\w+")
WORDS = {"next", "node", "none", "near", "norm", "null", "name", "note", "need", "new"}


def integer_names(words) -> set:
    """Names declared with an integer type (each declarator of int a = 1, b = 2; and parameters)."""
    names, i = set(), 0
    while i < len(words):
        if words[i] not in INTEGER_TYPES:
            i += 1
            continue
        j = i + 1
        while j < len(words) and words[j] in INTEGER_TYPES | {"const", "&", "*"}:
            j += 1
        while j < len(words) and IDENT.match(words[j]):
            if j + 1 < len(words) and words[j + 1] in ("(", "::"):
                j += 1  # a function (or Class::function): go on into its parameters
                break
            names.add(words[j])
            depth, j = 0, j + 1
            while j < len(words):  # to the next declarator, or the end of the declaration
                w = words[j]
                if w in "([{": depth += 1
                elif w in ")]}":
                    if depth == 0: break
                    depth -= 1
                elif depth == 0 and w in ",;": break
                j += 1
            if j < len(words) and words[j] == ",":
                j += 1
                while j < len(words) and words[j] in ("&", "*"):
                    j += 1
                if j + 1 < len(words) and (words[j] in INTEGER_TYPES or IDENT.match(words[j + 1])
                                           or words[j + 1] in ("&", "*", "::", "<")):
                    break  # the next parameter, with its own type
            else:
                break
        i = j
    return names


BUILTIN_RETURN = {"void", "bool", "int", "double", "float", "auto", "char"}


def pascal_function(toks, i, types, external, header) -> bool:
    """A function declared (in a header) or defined (Class::Name) with a PascalCase name."""
    name = toks[i][0]
    if not re.fullmatch(r"[A-Z][a-z0-9]+[A-Za-z0-9]*", name) or name in types or name in external:
        return False
    if name.startswith(EXTERNAL_PREFIXES) or name.endswith("SE3") or is_symbol(name):
        return False
    if i + 2 >= len(toks) or toks[i + 1][0] != "(":
        return False
    word = [t for t, _ in toks[max(0, i - 4):i]]
    if len(word) >= 3 and word[-1] == "::":  # Ret Class::Name( : a definition
        return word[-2] in types and (word[-3] in BUILTIN_RETURN or word[-3] in ("&", "*") or word[-3] in types)
    prev = word[-1] if word else ""
    if prev in BUILTIN_RETURN:
        return True
    if header and prev in ("&", "*") and len(word) >= 2:
        return word[-2] in types
    return header and prev in types


def main() -> int:
    bad, _ = scan()
    for name, (path, line) in sorted(bad.items(), key=lambda kv: (str(kv[1][0]), kv[1][1])):
        fix = convert(name)
        if fix == name and name.endswith("_") and not name.startswith("num_"):  # a parameter: only a field ends in _
            fix = name.rstrip("_")
        elif fix == name:  # a count: n_ and the name
            fix = "n_" + re.sub(r"^num_|^number_of_|^n(?=[a-z])|_?count_?", "", name)
        print(f"{path.relative_to(ROOT)}:{line}: {name} -> {fix}")
    print(f"{len(bad)} names break the naming rule" if bad else "naming: ok")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
