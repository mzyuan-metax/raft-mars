#!/usr/bin/env python
"""dump_api_surface_raft.py — raft-mars API 支持率对拍（installed vs 上游声明面）。

Python 面：pylibraft/libraft 安装树 introspection vs 上游包声明（__all__ +
  模块级公开符号 + .pxd 导出）；C++ 面：头文件模块普查（公开函数声明计数，
  grep 口径——近似值，记录于 COVERAGE.md 方法节）。
输出：JSON（机器可读）+ 人读表。
"""
import ast
import json
import os
import re
import sys

def py_surface(pkg_dir, pkg_name):
    """Walk installed package: public modules, classes, functions."""
    surface = {"modules": [], "classes": {}, "functions": {}, "constants": {}}
    for root, dirs, files in os.walk(pkg_dir):
        dirs[:] = [d for d in dirs if not d.startswith("__")]
        for f in sorted(files):
            if not f.endswith((".py", ".pyx")):
                continue
            if f.startswith("_") and f != "_version.py":
                continue
            path = os.path.join(root, f)
            rel = os.path.relpath(path, pkg_dir)
            mod = rel[:-3].replace(os.sep, ".")
            if mod.endswith(".__init__"):
                mod = mod[: -len(".__init__")]
            surface["modules"].append(mod)
            try:
                src = open(path, encoding="utf-8", errors="replace").read()
            except OSError:
                continue
            # .pyx: scan cdef class / def / cpdef (Cython syntax)
            for m in re.finditer(r"^(?:cdef|cpdef|def)\s+(?:class\s+)?(\w+)", src, re.M):
                name = m.group(1)
                line = src[src.rfind("\n", 0, m.start()) + 1 : src.find("\n", m.start())]
                if re.match(r"^(cdef|cpdef)\s+class\s+", line):
                    surface["classes"].setdefault(name, []).append(mod)
                elif "def " in line and not line.strip().startswith("#"):
                    surface["functions"].setdefault(name, []).append(mod)
            # .py: ast-based
            if f.endswith(".py"):
                try:
                    tree = ast.parse(src)
                except SyntaxError:
                    continue
                for node in tree.body:
                    if isinstance(node, (ast.ClassDef,)) and not node.name.startswith("_"):
                        surface["classes"].setdefault(node.name, []).append(mod)
                    elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
                        surface["functions"].setdefault(node.name, []).append(mod)
                    elif isinstance(node, ast.Assign):
                        for t in node.targets:
                            if isinstance(t, ast.Name) and t.id.isupper():
                                surface["constants"][t.id] = mod
    return surface

def upstream_py_surface(src_root, pkg_rel):
    """Upstream declared surface: __all__ lists + module defs (same walker on
    upstream tree)."""
    pkg_dir = os.path.join(src_root, pkg_rel)
    return py_surface(pkg_dir, pkg_rel)

def cpp_census(include_dir):
    """C++ header census: per-module public function declaration counts."""
    census = {}
    for root, dirs, files in os.walk(include_dir):
        for f in sorted(files):
            if not f.endswith((".hpp", ".cuh", ".h")):
                continue
            path = os.path.join(root, f)
            rel = os.path.relpath(path, include_dir)
            module = rel.split(os.sep)[0]
            try:
                src = open(path, encoding="utf-8", errors="replace").read()
            except OSError:
                continue
            # public free function declarations (non-template-detail heuristic:
            # lines starting with return type at column 0 inside namespace raft)
            n = len(re.findall(r"^(?:RAFT_EXPORT\s+)?(?:inline\s+|constexpr\s+|template<[^\n]*>\s*\n)?\s*(?:\w+::)?[\w:<>,\s\*&]+?\s+(\w+)\s*\(", src, re.M))
            census.setdefault(module, {"files": 0, "func_decls_approx": 0})
            census[module]["files"] += 1
            census[module]["func_decls_approx"] += n
    return census

def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "installed"
    out = {}
    if mode == "installed":
        import pylibraft, libraft
        pl_dir = os.path.dirname(pylibraft.__file__)
        lr_dir = os.path.dirname(libraft.__file__)
        out["pylibraft_installed"] = py_surface(pl_dir, "pylibraft")
        # libraft wheel: python surface is minimal (load.py); headers live in include/
        lr_py = {k: v for k, v in py_surface(lr_dir, "libraft").items() if k != "modules"}
        out["libraft_python"] = lr_py
        inc = os.path.join(lr_dir, "include")
        if os.path.isdir(inc):
            out["cpp_census_installed"] = cpp_census(inc)
        out["counts"] = {
            "pylibraft_classes": len(out["pylibraft_installed"]["classes"]),
            "pylibraft_functions": len(out["pylibraft_installed"]["functions"]),
            "pylibraft_constants": len(out["pylibraft_installed"]["constants"]),
            "pylibraft_modules": len(out["pylibraft_installed"]["modules"]),
        }
    elif mode == "upstream":
        root = sys.argv[2]  # raft source tree root
        out["pylibraft_upstream"] = upstream_py_surface(root, "python/pylibraft/pylibraft")
        out["counts"] = {
            "pylibraft_classes": len(out["pylibraft_upstream"]["classes"]),
            "pylibraft_functions": len(out["pylibraft_upstream"]["functions"]),
            "pylibraft_constants": len(out["pylibraft_upstream"]["constants"]),
            "pylibraft_modules": len(out["pylibraft_upstream"]["modules"]),
        }
    json.dump(out, sys.stdout, indent=1, sort_keys=True)
    print()

if __name__ == "__main__":
    main()