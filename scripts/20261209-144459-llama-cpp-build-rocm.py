# llama-cpp-build-rocm.py
#
# Joe Link job: RX 5700 XT (gfx1010 / RDNA1) rolling
# queue, item 10 -- llama.cpp FROM-SOURCE BUILD,
# ROCm/HIP backend.
#
# WHY: items 3b/3c are blocked on the lemonade-b1392
# prebuilt llama.cpp, whose llama-speculative
# access-violates (rc 3221225477) in its draft-mtp
# init path even with a verified official MTP
# sidecar. The pivot is a from-source upstream
# llama.cpp build on Cory's PC. The toolchain check
# (job 20261209-125346-llama-cpp-toolchain-check)
# established: Vulkan build NOT READY (no Vulkan
# SDK, no glslc/glslangValidator); ROCm build READY
# (git 2.52.0, cmake present, Ninja 1.13.2 + Visual
# Studio generator available, cl.exe/MSBuild
# present, system hipcc on PATH whose --version
# runs rc=0 with HIP 7.2.26024, 24 cores, D: has
# 610 GB free), and NO existing llama.cpp checkout
# in the searched locations.
#
# WHAT THIS JOB DOES (build + verify ONLY; it runs
# no bench and no MTP test):
#   Stage 0: fail-closed LM Studio gate (copied
#     from mtp-sidecar-bench.py's fixed version),
#     environment header, GPU clock/power sample.
#   Stage 1: clone upstream llama.cpp
#     (https://github.com/ggml-org/llama.cpp) with
#     git --depth 1 into the NEW build area
#     D:\YourProject\llama-cpp-build\src; record the
#     exact commit (git rev-parse HEAD). If the
#     folder already exists WITH a .git, verify its
#     origin remote is that repo and REUSE it
#     without pulling or overwriting (record the
#     commit); if it exists WITHOUT a .git, fail
#     closed -- nothing is deleted or overwritten.
#   Stage 2: configure + build the HIP/ROCm backend
#     with cmake: generator Ninja (verified present
#     at runtime, else fail closed with the reason),
#     -DGGML_HIP=ON, targets llama-cli,
#     llama-speculative, llama-server, llama-bench,
#     parallel -j with the CPU core count. The HIP
#     architecture flag is NOT a guessed list: the
#     gfx targets are derived from the display
#     adapters present BY NAME (9070 XT -> gfx1201,
#     5700 XT -> gfx1010) and whatever is passed is
#     logged; CMAKE_HIP_ARCHITECTURES / offload-arch
#     evidence is also read back from the configure
#     output and CMakeCache.txt and recorded.
#     Before configure, a bounded locator finds the
#     HIP CMake package config (attempt 3, job
#     20261209-133142: configure failed at
#     ggml-hip/CMakeLists.txt find_package(hip)
#     because CMake was never told where
#     hipConfig.cmake lives; attempt 4, job
#     20261209-133700: the first locator found no
#     config in any of its roots). Candidate roots
#     are derived ONLY from the hipcc path / its
#     --version InstalledDir, the HIP_PATH /
#     ROCM_PATH environment variables, the system
#     HIP SDK under C:\Program Files\AMD\ROCm, the
#     Python312 site-packages _rocm_sdk_* trees,
#     and the project venvs' _rocm_sdk_core trees;
#     each root is checked at lib/cmake/hip,
#     lib/cmake, share/hip/cmake and cmake, then
#     by ONE capped recursive sweep (max depth 5,
#     max 20,000 entries per root), for
#     hipConfig.cmake / hip-config.cmake /
#     hip.cps. A .cmake find passes
#     -Dhip_DIR=<config dir> and
#     -DCMAKE_PREFIX_PATH=<candidate SDK root>; a
#     CPS-only find passes CMAKE_PREFIX_PATH only
#     (no hip_DIR is invented for a .cps file); no
#     find fails stage 2 closed BEFORE configure
#     with every searched location recorded in
#     res["hip_cmake"] (no guessed paths).
#   Stage 2b: ROCm SDK package inventory (attempt
#     6 research stage; runs ONLY when the stage 2
#     locator finds no config, and only when at
#     least 900 s remain under the soft deadline).
#     RESEARCH (Dec 9, 2026; sources below): the
#     config ggml-hip needs is provided by the
#     TheRock pip package rocm-sdk-devel (installed
#     tree _rocm_sdk_devel; the devel root is the
#     ROCM_PATH of a pip SDK install and the config
#     is expected at <devel root>/lib/cmake/hip/
#     hipConfig.cmake). ROUTE A (pip --target of
#     that package into the build root) was NOT
#     implemented, because the research does not
#     confirm it can work as specified: (1) the
#     exact version match is unverifiable from the
#     evidence on hand -- hipcc reports the HIP
#     build stamp 7.2.26024, while published
#     Windows flows cite rocm_sdk_devel 7.2.0.dev0
#     (CTranslate2 guide; AMD HIP SDK for Windows
#     release 7.2.0) and 7.2.1 (bitsandbytes
#     install docs), and the installed
#     rocm-sdk-core wheel version was never
#     recorded; (2) the devel wheel does not
#     materialize its tree on pip install alone --
#     TheRock packaging stores link records in
#     .devel_links/devel.json and the tree is
#     initialized/expanded by the rocm-sdk tool
#     (rocm-sdk init; the Windows flows also
#     install a companion rocm-<version>.tar.gz
#     that init expands), and that tool operates
#     on the environment it is installed into,
#     not on an arbitrary pip --target directory.
#     ROUTE B was also rejected: upstream
#     ggml-hip/CMakeLists.txt (master) supports
#     only the ROCM_PATH environment variable,
#     appended to CMAKE_PREFIX_PATH, before an
#     unconditional find_package(hip / hipblas /
#     rocblas REQUIRED) -- there is no HIP_PATH
#     bypass or module-mode fallback, and that
#     route still requires the config file to
#     exist somewhere. So this stage is
#     INVENTORY ONLY: a read-only, single-level
#     listing of every _rocm_sdk_* tree and every
#     rocm* distribution (name + version from its
#     .dist-info METADATA) in the Python312
#     site-packages and the project venvs'
#     site-packages, recorded in
#     res["rocm_sdk_inventory"], with the
#     conclusion stated plainly (the
#     config-providing package rocm-sdk-devel /
#     _rocm_sdk_devel is absent wherever the
#     inventory finds it absent). Stage 2 still
#     fails closed before configure. Sources:
#     ROCm/TheRock docs/packaging/
#     python_packaging.md (devel package is the
#     catch-all; .devel_links/devel.json; init
#     via the rocm-sdk tool; rocm[libraries,devel]
#     installs it); AMD ROCm install docs
#     (rocm[devel] extra = compilers, CMake
#     configuration, headers); CTranslate2
#     "Building with ROCm on Windows" (7.2.0.dev0
#     core/devel/libraries wheels + rocm-sdk
#     init); bitsandbytes installation docs
#     (7.2.1 wheels + rocm tarball + rocm-sdk init
#     "Expand the devel tarball"); Docker Hub
#     ROCm image env (ROCM_PATH and
#     ROCM_CMAKE_PREFIX point into
#     _rocm_sdk_devel and its lib/cmake);
#     ggml-org/llama.cpp ggml/src/ggml-hip/
#     CMakeLists.txt at master (ROCM_PATH env ->
#     CMAKE_PREFIX_PATH; find_package REQUIRED).
#   Stage 2c: rocm-sdk init attempt (attempt 7;
#     runs ONLY on the stage 2 not-found path,
#     after the stage 2b inventory, and only when
#     at least 1800 s remain under the soft
#     deadline). RESEARCH (Dec 9, 2026; sources
#     below): the rocm-sdk tool is provided by the
#     rocm selector package and operates on the
#     environment it is installed into -- there is
#     no target-directory argument; "It is
#     expected that all packages are installed in
#     the same site-packages" (TheRock
#     python_packaging.md). `rocm-sdk init`
#     initializes the installed devel package IN
#     PLACE: it expands the link records stored
#     in _rocm_sdk_devel/.devel_links/devel.json
#     (file links are created as hardlinks to
#     files already present in the sibling
#     runtime packages of the SAME site-packages;
#     directory links remain symlinks) and
#     hardlinks the installed rocm-sdk-device-*
#     wheels' device files from
#     _rocm_sdk_libraries into the devel tree,
#     recording them in those wheels' RECORD
#     files. No download is documented for this
#     link expansion: every payload init
#     materializes comes from wheels already
#     installed in that environment. (The older
#     Windows 7.2 flows that speak of "expanding
#     the devel tarball" pip-install that
#     companion tarball in the same step, BEFORE
#     init runs; init itself only extracts/links
#     what is already installed. The run here is
#     additionally bounded by a 600 s timeout.)
#     WHICH ENVIRONMENT: the stage 2b inventory
#     (attempt 6, job 20261209-134803) showed
#     Python312 has the rocm-sdk-devel
#     DISTRIBUTION (7.2.0.dev0) but NO
#     _rocm_sdk_devel tree at all, so there are
#     no link records there for init to expand;
#     venv-gfx1010 / venv-igpu likewise have the
#     dist but no devel tree. Exactly ONE
#     inventoried environment has BOTH the devel
#     dist and the _rocm_sdk_devel tree:
#     venv-rocm10 (rocm-sdk-devel
#     10.3.0a20261123). So this stage selects its
#     environment BY RULE at runtime -- the
#     unique inventoried site-packages with both
#     the _rocm_sdk_devel tree and the
#     rocm-sdk-devel distribution (zero or
#     several matches = no attempt, recorded) --
#     and runs THAT environment's own
#     Scripts\rocm-sdk.exe with the single
#     argument "init", via run_capture
#     (argv-form, DEVNULL stdin, 600 s timeout,
#     counted inside the 6000 s soft deadline).
#     That is the one sanctioned write outside
#     the build area: init writes inside the
#     chosen environment's own _rocm_sdk_devel
#     tree (and the device wheels' RECORD files),
#     which is the tool's documented purpose; no
#     other environment is touched, nothing is
#     pip-installed, and this script downloads
#     nothing. After a rc=0 init the build
#     SWITCHES to the chosen environment
#     consistently: the HIP compiler used for
#     configure must be that environment's own
#     hipcc (its Scripts\hipcc.exe, or the
#     initialized devel tree's bin\hipcc.exe),
#     verified on disk (is_file) and by a bounded
#     --version run whose text replaces the
#     Python312 evidence for configure, and the
#     stage 2 locator is re-run with the chosen
#     environment's SDK trees as extra candidate
#     roots (recorded in
#     res["hip_cmake_after_init"]). Configure
#     proceeds ONLY if a config is now found and
#     verified on disk by the locator AND a
#     consistent chosen-env hipcc was verified --
#     the Python312 hipcc (HIP 7.2) is never
#     mixed with the chosen env's SDK prefix. Any
#     other outcome (no unique env, no
#     rocm-sdk.exe at the documented location,
#     init rc != 0 / timeout, no config after
#     init, no chosen-env hipcc) fails stage 2
#     closed BEFORE configure, with the whole
#     attempt recorded in res["rocm_sdk_init"].
#     Sources: ROCm/TheRock docs/packaging/
#     python_packaging.md (the rocm package
#     provides the rocm-sdk tool; devel links in
#     .devel_links/devel.json are expanded during
#     initialization as hardlinks; init also runs
#     on first use of a devel tool such as hipcc;
#     init hardlinks device-wheel files into the
#     devel tree; packages expected in the same
#     site-packages; ROCM_PATH = the devel root;
#     rocm-sdk path --root / --cmake); AMD ROCm
#     install docs (the rocm[devel] extra, then
#     `rocm-sdk init` run inside the venv it was
#     installed into); CTranslate2 "Building with
#     ROCm on Windows" (7.2.0.dev0 wheels plus the
#     companion tarball installed first, then
#     rocm-sdk init extracts the devel payload;
#     devel root via rocm_sdk._devel.
#     get_devel_root()); bitsandbytes install
#     docs (rocm-sdk init: "Expand the devel
#     tarball and link the installed device
#     files"; ROCM_PATH from rocm-sdk path
#     --root).
#   Attempt 8 (job 20261209-135453 evidence):
#     attempt 7's post-init locator found hip, the
#     build switched to venv-rocm10, and configure
#     RAN, then failed at ggml-hip/CMakeLists.txt:47
#     find_package(hipblas): CMAKE_PREFIX_PATH held
#     ONLY hip's sdk root, so hipblas's config was
#     never in scope. The locator is now a
#     MULTI-PACKAGE locator: upstream ggml-hip
#     (fetched 2026-12-09 from
#     https://raw.githubusercontent.com/ggml-org/
#     llama.cpp/master/ggml/src/ggml-hip/
#     CMakeLists.txt, branch master; the GitHub
#     commits API returned 403 on fetch, so no
#     commit hash is claimed) calls, unconditionally,
#     find_package(hip REQUIRED),
#     find_package(hipblas REQUIRED) and
#     find_package(rocblas REQUIRED); rccl is
#     REQUIRED only under GGML_HIP_RCCL, which this
#     build never sets, so the required set here is
#     exactly [hip, hipblas, rocblas]. For EACH
#     package the locator searches the same
#     candidate roots (plus, on the post-init
#     re-run, the chosen env's _rocm_sdk_devel,
#     _rocm_sdk_libraries,
#     _rocm_sdk_libraries_custom and
#     _rocm_sdk_core trees) at lib/cmake/<pkg>,
#     lib/cmake, share/<pkg>/cmake and cmake, then
#     one capped sweep per root, for
#     <pkg>Config.cmake / <pkg>-config.cmake /
#     <pkg>.cps. Results land in
#     res["cmake_packages"] (per package: found,
#     form, file). Configure passes -D<pkg>_DIR for
#     each cmake-form package (CPS-only: prefix
#     only, no invented _DIR) and
#     CMAKE_PREFIX_PATH = the UNION (';'-joined,
#     de-duplicated, stable order) of all found
#     packages' sdk roots. If ANY required package
#     is missing, stage 2 fails closed BEFORE
#     configure naming the missing packages (the
#     stage 2b/2c flow still runs first, as before).
#     An offline synthetic test,
#     synthetic_package_locator_test(), proves the
#     union/_DIR wiring, the missing-package
#     fail-closed naming, and the CPS-only rule on
#     fake temp trees; it runs only when called
#     explicitly, never during a build.
#   Attempt 9 (job 20261209-140125 evidence):
#     attempt 8's multi-package locator FOUND hip,
#     hipblas and rocblas configs (all under
#     venv-rocm10 _rocm_sdk_devel lib/cmake/<pkg>/),
#     configure RAN, and failed rc=1 only on a
#     TRANSITIVE dependency: hipblas-config.cmake
#     line 92 calls find_dependency(hipblas-common)
#     and no hipblas-common config was on
#     CMAKE_PREFIX_PATH / no hipblas-common_DIR was
#     passed. The locator now computes the
#     DEPENDENCY CLOSURE, generically: each located
#     package's *-config.cmake / *Config.cmake is
#     read bounded (<=256 KiB, read-only) for
#     find_dependency(<name> ...) calls (and
#     find_package(<name> ...) calls in those
#     config files); every dependency name not
#     already located is located with the SAME
#     bounded locator over the SAME roots, added
#     to the configure inputs exactly like a direct
#     package (-D<name>_DIR for cmake form only,
#     CPS-only = prefix only, and its prefix in the
#     ONE union CMAKE_PREFIX_PATH), and its own
#     config is parsed in turn -- iterated to
#     closure, bounded at depth 3 and 16 total
#     packages, every step recorded. A dependency
#     that cannot be located fails stage 2 closed
#     BEFORE configure, naming the missing
#     dependency and the package that required it.
#     The closure is recorded in RESULT_JSON under
#     res["cmake_packages"] (per package:
#     required_by / via, found path/form, _DIR
#     passed or prefix-only; plus
#     cmake_package_deps, closure_steps and
#     missing_dependencies). The synthetic test is
#     extended to prove: a transitive dep two
#     levels deep is found (hipblas ->
#     hipblas-common -> a deeper dep, modelled on
#     the real layout), a missing transitive dep
#     fails closed naming it and its requirer, and
#     a CPS-only dep gets no invented _DIR.
#     Attempt 9 delta (delta-review fix): a
#     dependency blocked by the 16-package cap is
#     now registered as a not-found package (named
#     in missing and missing_dependencies with its
#     requirer) instead of leaving all_found True;
#     depth-3 frontier configs ARE parsed
#     (parse-but-do-not-locate beyond depth 3), so
#     deeper dependencies are named in
#     missing_dependencies and fail stage 2 closed;
#     a config truncated by the 256 KiB read cap
#     aggregates into closure_truncated, whose
#     dependency set is unknown, and any non-empty
#     missing_dependencies or closure_truncated
#     forces all_found False -- stage 2 fails
#     closed BEFORE configure on an incomplete
#     closure, never proceeds on one.
#   Attempt 10 (attempt 9, job 20261209-141203
#     evidence): the dependency closure WORKED and
#     configure SUCCEEDED ("Configuring done",
#     "HIP and hipBLAS found", ggml 1.2.0), but the
#     BUILD failed rc=2: MSVC cl.exe compiled the
#     ggml-cuda HIP sources (vendors/hip.h,
#     common.cuh) as plain C++ -- C2109 in hip.h,
#     C3861 for __builtin_amdgcn_perm /
#     __ballot_sync / __popc / __hmax / __low2half,
#     unknown pragma 'unroll'. The HIP device code
#     was fed to MSVC instead of a HIP-capable
#     compiler. RESEARCH (Dec 9, 2026; upstream
#     sources actually read, master branch):
#     (1) ggml-org/llama.cpp docs/build.md, HIP
#     section, Windows route: from an x64 Native
#     Tools Command Prompt for VS, with
#     PATH=%HIP_PATH%\bin;%PATH% --
#     cmake -S . -B build -G Ninja
#     -DGPU_TARGETS=gfx1100 -DGGML_HIP=ON
#     -DCMAKE_C_COMPILER=clang
#     -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_
#     TYPE=Release. The C/C++ compilers on the
#     Windows HIP route are clang / clang++ (the
#     ROCm LLVM clang, resolved via the HIP bin
#     dir on PATH), NOT cl.exe. The Linux line in
#     the same section likewise names clang as
#     the HIP compiler: HIPCXX="$(hipconfig
#     -l)/clang".
#     (2) ggml-org/llama.cpp ggml/src/ggml-hip/
#     CMakeLists.txt (master): "# CMake on
#     Windows doesn't support the HIP language
#     yet" -- if (WIN32) set(CXX_IS_HIPCC TRUE)
#     unconditionally; in that branch the HIP
#     sources get set_source_files_properties
#     (... PROPERTIES LANGUAGE CXX) and link
#     hip::device. enable_language(HIP) happens
#     ONLY in the non-Windows branch. So on
#     Windows the HIP device sources are compiled
#     through CMAKE_CXX_COMPILER, and
#     CMAKE_HIP_COMPILER / hipcc is never used by
#     this backend on Windows -- attempt 9's
#     -DCMAKE_HIP_COMPILER=<hipcc> was inert and
#     its -DCMAKE_CXX_COMPILER=<cl.exe> is
#     exactly what fed device code to MSVC.
#     FIX: CMAKE_C_COMPILER / CMAKE_CXX_COMPILER
#     are the ROCm clang.exe / clang++.exe from
#     the SAME SDK environment the build already
#     switches to wholesale (the stage 2c chosen
#     env's materialized _rocm_sdk_devel tree;
#     on the direct-find path, the SDK root the
#     package locator found hip under) -- never a
#     different SDK, never a bare PATH guess.
#     Candidate dirs under each candidate root,
#     in order: lib/llvm/bin, then bin (attempt 9
#     evidence: the chosen env's hipcc
#     InstalledDir was <devel>/lib/llvm/bin, and
#     its hipcc at <devel>/bin/hipcc.exe). A
#     candidate counts ONLY as a verified PAIR:
#     clang.exe AND clang++.exe present in the
#     SAME directory and BOTH answering --version
#     rc=0 via run_capture; every candidate and
#     probe is recorded in res["hip_compiler"].
#     No verified pair = stage 2 fails closed
#     BEFORE configure. CMAKE_HIP_COMPILER is
#     passed as the verified clang++ path (the
#     ROCm CMake guidance names ROCm clang, not
#     hipcc, for that variable; on the Windows
#     branch ggml-hip ignores it, but no wrong
#     value is recorded in the cache). GPU_TARGETS
#     is ALSO passed, exactly as the docs/build.md
#     Windows example spells it, alongside the
#     existing CMAKE_HIP_ARCHITECTURES. MSVC is
#     still located and probed, and build_dev_env
#     still builds the vcvars-equivalent env from
#     it (INCLUDE / LIB / rc.exe / mt.exe): the
#     docs route runs inside the VS Native Tools
#     environment, and clang needs those headers
#     and libraries for the host parts -- cl.exe
#     is just no longer the compiler CMake is
#     told to use.
#     BUILD TREE: the existing build-rocm tree
#     holds a CMake cache configured with cl.exe
#     as C/CXX compiler; reconfiguring it with
#     clang would error or silently keep the bad
#     config, and the no-delete discipline
#     stands, so configure now goes into a NEW
#     tree, build-rocm-hip (recorded in
#     RESULT_JSON as build_dir; the old tree is
#     recorded as build_dir_legacy and left
#     untouched). If build-rocm-hip already has a
#     CMakeCache.txt (a previous attempt-10 run),
#     it is reused ONLY when its cached
#     CMAKE_CXX_COMPILER matches the verified
#     clang++ path (case-insensitive, slash-
#     normalized); a mismatch fails stage 2
#     closed with the reason -- nothing is wiped.
#     An offline synthetic test,
#     synthetic_hip_compiler_test(), proves the
#     pair selection, the missing-pair fail, and
#     the build-dir fresh/reuse/fail decisions on
#     fake temp trees with an injected probe; it
#     runs only when called explicitly, never
#     during a build.
#
#   Attempt 11 (attempt 10, job 20261209-141727
#     evidence): the clang routing WORKED
#     (configure reported Clang 24.0.0 and archs
#     gfx1201;gfx1010) but configure FAILED rc=1:
#     CMakeFiles/4.4.4/CMakeCCompiler.cmake choked
#     parsing the CMAKE_MT string
#     "C:\Program Files (x86)\Windows Kits\10\bin\
#     10.0.28000.0\x64\mt.exe" -- Invalid character
#     escape '\P'. The raw-backslash path from the
#     attempt-3 dev-env work landed unescaped in a
#     generated .cmake file. FIX: every path-valued
#     CMake -D argument is normalized to forward-
#     slash form (CMake accepts forward slashes in
#     Windows paths) at the configure-argv
#     construction sites, via cmake_define_arg() /
#     normalize_cmake_define_arg() below. Audited
#     -D arguments -- NORMALIZED (path-valued):
#     CMAKE_MT, CMAKE_RC_COMPILER,
#     CMAKE_C_COMPILER, CMAKE_CXX_COMPILER,
#     CMAKE_HIP_COMPILER, HIP_COMPILER (not passed
#     by this script today; normalized by the same
#     helper if ever added), hip_DIR and every
#     per-package <pkg>_DIR (any *_DIR name, direct
#     and transitive-closure packages), and
#     CMAKE_PREFIX_PATH (each ';'-separated entry
#     normalized individually). EXEMPT (not paths,
#     left byte-for-byte unchanged, documented
#     here): GGML_HIP=ON, CMAKE_BUILD_TYPE=Release,
#     LLAMA_CURL=OFF, GPU_TARGETS and
#     CMAKE_HIP_ARCHITECTURES (';'-joined gfx arch
#     names, no path characters). The -S/-B/-G
#     arguments are not -D defines and are not
#     touched. Normalization is applied in BOTH
#     argv-construction sites -- package_
#     configure_args() and the stage_build cfg_args
#     block -- and stage_build is the single
#     configure invocation, reached identically by
#     the direct-found path and by the stage 2c
#     post-init switch (both only replace pkg_info
#     / compiler selection BEFORE that block), so
#     both paths get the normalization.
#     BUILD-DIR DECISION (route chosen, stated
#     plainly): FAIL CLOSED on a poisoned cache --
#     no fresh directory name is invented and
#     nothing is deleted or wiped. hip_build_dir_
#     decision() now also compares the cache's
#     stored CMAKE_MT and CMAKE_RC_COMPILER (read
#     from CMakeCache.txt and from the generated
#     CMakeFiles/*/CMake*Compiler.cmake, where the
#     attempt-10 poison actually landed) against
#     the exact forward-slash forms this run would
#     pass: a stored value that is not exactly
#     that forward-slash form (a raw-backslash
#     value counts, even though it would compare
#     equal after slash normalization), or a
#     missing stored value when one is expected,
#     is a mismatch -> ("fail", ...), stage 2
#     fails closed BEFORE configure. The compared
#     cached/expected values are logged in
#     res["build_dir_decision"] as before, now
#     including the MT/RC pairs. The synthetic
#     test (synthetic_hip_compiler_test, extended)
#     proves the backslash+space normalization for
#     MT/RC and the other normalized args, and the
#     build-dir decision for a cache with a
#     backslash MT entry; it runs only when called
#     explicitly, never during a build.
#
#   Attempt 12 (attempt 11, job 20261209-142408
#     evidence): the extended reuse decision worked
#     exactly as designed -- the attempt-10 cache
#     in build-rocm-hip records CMAKE_MT with raw
#     backslashes, so stage 2 failed closed BEFORE
#     configure with 'HIP build tree cache
#     mismatch' and nothing was deleted. That
#     fail-closed outcome was expected, and the
#     recorded follow-up was a FRESH build
#     directory. FIX (supersedes the attempt-11
#     build-dir route only; the per-directory
#     reuse/mismatch test itself is unchanged): a
#     cache mismatch no longer fails the build
#     closed. hip_build_dir_selection() walks a
#     deterministic candidate sequence --
#     build-rocm-hip, then build-rocm-hip-fwd1,
#     -fwd2, ... up to -fwd7 (8 candidates total)
#     -- applying hip_build_dir_decision() to each
#     candidate in order: the first candidate with
#     no cache is configured FRESH there, the
#     first candidate whose cache fully matches
#     (verified clang++ plus the exact forward-
#     slash CMAKE_MT / CMAKE_RC_COMPILER forms) is
#     REUSED, and a mismatching candidate is
#     SKIPPED (never deleted, wiped, or
#     reconfigured) with its reason recorded. The
#     build fails closed ONLY when all 8
#     candidates are exhausted, and the failure
#     names every candidate tried and why. The
#     full decision -- chosen dir, fresh vs reuse,
#     candidates skipped + reasons -- is recorded
#     in res["build_dir_decision"] and logged, and
#     res["build_dir"] / the configure -B arg /
#     the build --build arg / the post-build
#     binary scan / the cache-arch read / stage 3
#     all use the CHOSEN directory. The synthetic
#     test is extended again: poisoned
#     build-rocm-hip -> a fresh dir is chosen; a
#     fresh-sequence dir whose cache already fully
#     matches -> reuse; all candidates poisoned ->
#     fail closed. It runs only when called
#     explicitly, never during a build.
#
#   Attempt 13 (attempt 12, job
#     20261209-142910 evidence): the BUILD
#     SUCCEEDED in the fresh build-rocm-hip-fwd1
#     tree (configure rc=0, all 353 targets,
#     llama-cli / llama-speculative / llama-server
#     / llama-bench all linked), but stage 3
#     FAILED: --help returned rc=None for ALL FOUR
#     binaries, with devices {} and spec_flags {}
#     empty. ROOT CAUSE (from the code): stage 3
#     called run_capture WITHOUT env=, so the
#     freshly built exes were launched with the
#     Joe Link agent's inherited environment --
#     NOT the constructed dev env, and with NO
#     ROCm SDK bin directory on PATH. The built
#     exes load HIP/ROCm runtime DLLs (amdhip64,
#     rocblas, hipblas and friends) that live in
#     the venv-rocm10 _rocm_sdk_* trees, not in
#     the build bin dir; the dev env itself was
#     also never reachable from stage 3 (stage 2
#     kept the env dict in a local and recorded
#     only its info dict in res["dev_env"]). And
#     because run_capture collapses timeout and
#     spawn error into the same rc=None, and
#     stage 3 discarded the captured output
#     entirely, the run produced NO evidence of
#     WHY each binary failed -- timeout (a hang,
#     e.g. in first-run HIP init / device
#     enumeration against a runtime it could not
#     fully load) vs a spawn/loader error were
#     indistinguishable. FIX: stage 3 now (a)
#     builds a verify env (build_verify_env)
#     from the evidence stage 2 already recorded
#     -- build bin dir first, then the verified
#     HIP compiler dir, each recorded SDK root's
#     bin and lib/llvm/bin, the sibling
#     _rocm_sdk_core / _rocm_sdk_libraries /
#     _rocm_sdk_libraries_custom / _rocm_sdk_devel
#     bin dirs beside those roots, and the dev
#     env's recorded PATH prepend -- existence-
#     checked, de-duplicated, recorded in
#     res["verify"]["verify_env"], with HIP_PATH
#     / ROCM_PATH set to the primary SDK root --
#     and passes env= to EVERY stage 3 probe;
#     (b) probes each binary through run_probe(),
#     which records PER ATTEMPT: rc, timed_out
#     (distinct from spawn_error), the effective
#     timeout, elapsed time, output length and a
#     bounded output tail, in
#     res["verify"]["probes"]; and (c) falls back
#     in order --help -> --version ->
#     --list-devices (the last only for llama-cli
#     / llama-bench), stopping at the first rc=0
#     probe per binary, then runs a dedicated
#     --list-devices probe (llama-cli, then
#     llama-bench) if no chain produced one.
#     The gate is NOT weakened to file existence:
#     a binary with no rc=0 probe still fails
#     verification (see the Stage 3 / VERDICT
#     notes below). TIME: the nominal probe
#     timeouts (help 45 s, version 20 s, list-
#     devices 45 s; nominal chain worst case
#     110 + 65 + 65 + 110 = 350 s) are hard-
#     capped by a stage-3 budget of
#     VERIFY_RESERVE_S = 300 s -- each probe's
#     effective timeout is min(nominal, budget
#     remaining) and probes are recorded as
#     skipped once the budget is spent -- so the
#     stage 3 worst case stays 300 s and the
#     overall worst case is unchanged:
#     6000 + 300 + 120 = 6420 s < 7200 s. An
#     offline synthetic test,
#     synthetic_verify_test(), proves the verify
#     env construction, the probe plan order, and
#     the gate decisions on fake temp trees; it
#     runs only when called explicitly, never
#     during a build.
#
#   Stage 3: verify the built binaries: each
#     binary must produce at least one successful
#     RUN probe rc=0 (probe chain in the Attempt
#     13 note above; --help is tried first and
#     its rc is still recorded in help_rc for
#     comparability with earlier attempts); a
#     --list-devices run must name BOTH cards
#     (9070 XT and 5700 XT) -- the device mapping
#     is recorded by name, indexes are never
#     assumed. The llama-speculative --help
#     spellings for --spec-type / draft-mtp /
#     --model-draft (and the other bench flags)
#     are checked with token-boundary matching
#     and RECORDED when a --help run produced
#     text -- that record is the evidence the
#     blocked MTP retry item (3b/3c) needs. The
#     MTP bench itself is NOT run here.
#
# TIME BUDGETS: clone timeout 1200 s; configure
# timeout 900 s; build timeout ~4200 s, further
# capped so the build ends no later than the soft
# overall deadline of 6000 s elapsed
# (build_timeout = min(4200, 6000 - elapsed)).
# That soft deadline is re-checked between
# stages: after clone, after configure, and after
# the build / before stage 3. If it is hit after
# the build, verification is skipped and the
# result reports partial-with-binaries instead.
# The 6000 s cap reserves time past it for stage
# 3 + finish under the 7200 s Joe Link agent hard
# cap: stage 3 worst case is 300 s (attempt 13:
# the per-probe nominal timeouts are hard-capped
# by the VERIFY_RESERVE_S = 300 s stage-3 budget;
# see the Attempt 13 note) and the end GPU
# sample in finish() is aggregate-bounded to
# 120 s (see log_gpu_state), so the worst case is
# 6000 + 300 + 120 = 6420 s, leaving margin for
# RESULT_JSON emission before 7200 s. If the
# build times out, the result reports partial
# progress honestly -- which target binaries exist
# -- and never claims success.
#
# VERDICT: "built + verified" ONLY if all 4
# binaries exist, EVERY binary produces at least
# one successful run probe rc=0 (attempt 13 probe
# chain: --help, then --version, then
# --list-devices where the binary supports it --
# mere file existence NEVER passes), and a
# --list-devices run names both cards. Anything
# less is reported as partial / not-built with
# the missing piece named, including per-probe
# rc / timed_out / output-tail evidence.
#
# House rules: subprocess.run ONLY (no Popen, no
# kill/terminate anywhere; a timeout is
# subprocess.run's own, applied only to children
# this script spawned); argv-form; stdin DEVNULL
# for every child; PROGRESS lines
# (label/done/total/value); stdlib only; ASCII
# only; RESULT_JSON on every exit path; writes
# ONLY inside the build area on D: (the clone and
# the cmake build tree), with ONE documented
# exception: stage 2c's `rocm-sdk init` writes
# inside the single SDK environment it selects,
# in that environment's own _rocm_sdk_devel tree
# (see the Stage 2c note) -- this script writes
# no other files; no process killing; LM Studio /
# Unsloth state is never touched (the gate is a
# read-only check; nothing is unloaded); devices
# are verified by name before any claim.
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path, PureWindowsPath

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

LM_BASE = "http://127.0.0.1:1298"

REPO_URL = "https://github.com/ggml-org/llama.cpp"
BUILD_ROOT = Path(r"D:\YourProject\llama-cpp-build")
SRC_DIR = BUILD_ROOT / "src"
BUILD_DIR = BUILD_ROOT / "build-rocm"
# Attempt 10: build-rocm holds the attempt <=9
# CMake cache configured with MSVC cl.exe as the
# C/CXX compiler (the misroute that fed HIP device
# code to MSVC). It is NEVER deleted or
# reconfigured; the clang-routed build configures
# into this NEW tree instead. BUILD_DIR above is
# kept only as the recorded legacy tree.
BUILD_DIR_HIP = BUILD_ROOT / "build-rocm-hip"
# Attempt 12: deterministic fresh-directory
# sequence used when a candidate's cache
# mismatches (see hip_build_dir_selection):
# build-rocm-hip, build-rocm-hip-fwd1, ...,
# build-rocm-hip-fwd7 -- 8 candidates total, then
# the build fails closed. No candidate is ever
# deleted or wiped.
HIP_BUILD_DIR_MAX_CANDIDATES = 8

TARGETS = ["llama-cli", "llama-speculative",
           "llama-server", "llama-bench"]

# Display-adapter name needle -> gfx arch. Used ONLY
# to derive the HIP architecture flag from the
# devices actually present on this PC (by name,
# from the registry adapter list in the env header);
# it is never passed for a card that is not present.
ARCH_BY_CARD_NEEDLE = [("9070", "gfx1201"),
                       ("5700", "gfx1010")]

CLONE_TIMEOUT_S = 1200
CONFIGURE_TIMEOUT_S = 900
BUILD_TIMEOUT_S = 4200
TOOL_TIMEOUT_S = 120
HELP_TIMEOUT_S = 60
# Soft overall deadline (elapsed s): the build is
# capped to end by this bound (see TIME BUDGETS in
# the header) and deadline_hit() is re-checked
# between stages, including after the build /
# before stage 3. 6000 + VERIFY_RESERVE_S +
# GPU_STATE_BUDGET_S = 6420 s < the 7200 s agent
# hard cap, so a build ending at the deadline
# still leaves room for stage 3, the bounded end
# GPU sample, and RESULT_JSON emission.
SOFT_DEADLINE_S = 6000
# Attempt 13 stage 3 probe timeouts (nominal, per
# probe; see the Attempt 13 header note): --help
# gets the longest first-run allowance (HIP init
# + device enumeration happen before help text on
# some of these binaries), --version is a cheap
# fallback, --list-devices enumerates the GPUs.
VERIFY_HELP_TIMEOUT_S = 45
VERIFY_VERSION_TIMEOUT_S = 20
VERIFY_LIST_DEVICES_TIMEOUT_S = 45
# Stage 3 hard budget: the nominal chain worst
# case is (45+20+45) + (45+20) + (45+20) +
# (45+20+45) = 350 s, which would break the
# reserve arithmetic below, so every probe's
# effective timeout is min(nominal, budget
# remaining) and the stage never exceeds this
# budget. Stage 3 worst case stays 300 s:
# 6000 + 300 + 120 = 6420 s < 7200 s.
VERIFY_RESERVE_S = 300
# Aggregate bound for ONE log_gpu_state() call
# (start or end sample): all of its subcommands
# together may take at most this long, however
# many smi executables are found.
GPU_STATE_BUDGET_S = 120
GPU_STATE_CMD_TIMEOUT_S = 60
START = time.time()

TOTAL_STEPS = 6  # gate, env, clone, configure,
                 # build, verify

# Candidate venvs (context for the ROCm/torch lines
# of the env header; same list the toolchain check
# used).
BASE = Path(r"D:\YourProject\gpu-driver-research\windows")
CANDIDATE_VENVS = [
    BASE / "venv-rocm10",
    BASE / "gfx1010-test" / "venv-gfx1010",
    BASE / "igpu-test" / "venv-igpu",
]

# llama-speculative flag spellings stage 3 records
# for the MTP retry item. Token-boundary matched
# against the binary's own --help, never assumed.
SPEC_FLAG_CANDIDATES = {
    "spec_type": ["--spec-type"],
    "spec_type_value_draft_mtp": ["draft-mtp"],
    "model_draft_long": ["--model-draft"],
    "model_draft_short": ["-md"],
    "model": ["-m", "--model"],
    "device": ["-dev", "--device"],
    "device_draft": ["--device-draft", "-devd",
                     "--draft-device",
                     "--spec-draft-device",
                     "--spec-device-draft"],
    "n_predict": ["-n", "--n-predict", "--predict"],
    "gpu_layers": ["-ngl", "--gpu-layers",
                   "--n-gpu-layers"],
    "ctx_size": ["-c", "--ctx-size"],
    "split_mode": ["-sm", "--split-mode"],
}


def log(msg=""):
    print(msg, flush=True)


def progress(label, done, total, value):
    print("PROGRESS label=%s done=%d total=%d value=%s"
          % (label, done, total, value), flush=True)


def elapsed():
    return time.time() - START


def deadline_hit():
    return elapsed() > SOFT_DEADLINE_S


def file_size_or_none(path):
    try:
        return Path(path).stat().st_size
    except Exception:
        return None


# ---------------- subprocess helper ----------------

def run_capture(exe, args, timeout_s, cwd=None,
                env=None):
    """Run one child process this script spawned and
    capture combined output. subprocess.run's timeout
    applies only to that child -- nothing else on the
    machine is ever touched. stdin is DEVNULL for
    every child, so no child can block on console
    input. Returns (rc, output); rc is None on
    timeout or spawn error. `env` is optional: when
    None (the default) subprocess.run inherits this
    process's environment exactly as before; when a
    dict is passed it is used as the child's complete
    environment."""
    try:
        p = subprocess.run([str(exe)] + list(args),
                           capture_output=True, text=True,
                           stdin=subprocess.DEVNULL,
                           timeout=timeout_s,
                           env=env,
                           cwd=str(cwd) if cwd else None)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired as e:
        out = ""
        if e.stdout:
            out += e.stdout.decode("utf-8", "replace") \
                if isinstance(e.stdout, bytes) else e.stdout
        if e.stderr:
            out += e.stderr.decode("utf-8", "replace") \
                if isinstance(e.stderr, bytes) else e.stderr
        return None, out + "\n[TIMEOUT after %ds]" % timeout_s
    except Exception as e:
        return None, "ERROR: %r" % (e,)


def run_probe(exe, args, timeout_s, cwd=None,
              env=None):
    """Attempt 13: run one verification probe and
    return an evidence dict, NOT a bare (rc, out):
    {rc, timed_out, spawn_error, timeout_s,
    elapsed_s, output, output_chars}. rc is None
    on timeout or spawn error, exactly as in
    run_capture, but timed_out / spawn_error now
    say WHICH -- attempt 12's stage 3 could not
    distinguish a hang from a loader/spawn
    failure because both collapsed to rc=None and
    the output was discarded. subprocess.run ONLY
    (its own timeout, this child only), argv-form,
    stdin DEVNULL, same as run_capture."""
    started = time.time()
    rec = {"rc": None, "timed_out": False,
           "spawn_error": None,
           "timeout_s": timeout_s,
           "elapsed_s": 0.0, "output": "",
           "output_chars": 0}
    try:
        p = subprocess.run([str(exe)] + list(args),
                           capture_output=True,
                           text=True,
                           stdin=subprocess.DEVNULL,
                           timeout=timeout_s,
                           env=env,
                           cwd=str(cwd) if cwd
                           else None)
        rec["rc"] = p.returncode
        rec["output"] = (p.stdout or "") \
            + (p.stderr or "")
    except subprocess.TimeoutExpired as e:
        out = ""
        if e.stdout:
            out += e.stdout.decode("utf-8", "replace") \
                if isinstance(e.stdout, bytes) \
                else e.stdout
        if e.stderr:
            out += e.stderr.decode("utf-8", "replace") \
                if isinstance(e.stderr, bytes) \
                else e.stderr
        rec["timed_out"] = True
        rec["output"] = (out
                         + "\n[TIMEOUT after %ds]"
                         % timeout_s)
    except Exception as e:
        rec["spawn_error"] = "%r" % (e,)
        rec["output"] = "ERROR: %r" % (e,)
    rec["elapsed_s"] = round(time.time() - started, 2)
    rec["output_chars"] = len(rec["output"])
    return rec


def first_line(text, limit=300):
    for ln in (text or "").splitlines():
        if ln.strip():
            return ln.strip()[:limit]
    return ""


def log_tail(out, n=40):
    for line in (out or "").strip().splitlines()[-n:]:
        log("    %s" % line.rstrip())


def tail_text(out, n=4000):
    text = out or ""
    return text[-n:] if len(text) > n else text


# ---------------- LM Studio gate ----------------
# Copied from mtp-sidecar-bench.py's fixed version:
# clear ONLY on a well-formed 200 listing no loaded
# model, or a definitive connection-refused on
# 127.0.0.1:1298; every other outcome is
# "indeterminate" and callers MUST abort on it.

def lm_loaded_models():
    """Fail-closed LM Studio gate check.

    Returns (status, detail) where status is one of:
      "loaded"       -- positively established that a
                        model is loaded; detail is the
                        list of loaded model ids.
      "clear"        -- positively established that no
                        model is loaded (a well-formed
                        response listing no loaded
                        model, or LM Studio definitively
                        not running; see below).
      "indeterminate" -- the check cannot establish
                        the state; detail is the reason.
                        Callers MUST abort on this.

    A connection-refused error on the LM Studio port
    counts as "clear" (not running): LM Studio serves
    its API from that exact loopback port, so a
    refusal means no process is listening there at
    all, hence no LM Studio model can be loaded and
    competing for VRAM. Every other failure -- any
    HTTP error status, a timeout, a malformed or
    structurally unexpected response, or any other
    exception -- is ambiguous (the server might be
    running with a model loaded) and is therefore
    "indeterminate", never "clear".
    """
    import errno
    import socket
    try:
        req = urllib.request.Request(
            LM_BASE + "/api/v0/models",
            headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as r:
            status_code = getattr(r, "status", None)
            if status_code is not None \
                    and status_code != 200:
                return "indeterminate", (
                    "LM Studio API returned HTTP %s"
                    % status_code)
            raw = r.read().decode("utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict) \
                or not isinstance(data.get("data"), list):
            return "indeterminate", (
                "LM Studio API response malformed: "
                "expected an object with a 'data' list")
        loaded = []
        for m in data["data"]:
            if not isinstance(m, dict):
                return "indeterminate", (
                    "LM Studio API response malformed: "
                    "model entry is not an object")
            if m.get("state") == "loaded":
                loaded.append(m.get("id"))
        if loaded:
            return "loaded", loaded
        return "clear", []
    except urllib.error.HTTPError as e:
        # The server answered but with an error status:
        # its model state is unknown, not "clear".
        log("  LM Studio API check failed: %r" % (e,))
        return "indeterminate", (
            "LM Studio API HTTP error: %r" % (e,))
    except urllib.error.URLError as e:
        reason = getattr(e, "reason", None)
        # Definitive connection-refused only: see the
        # docstring justification above.
        if isinstance(reason, ConnectionRefusedError) \
                or getattr(reason, "errno", None) in (
                    errno.ECONNREFUSED, 10061):
            log("  LM Studio API unreachable "
                "(connection refused): LM Studio is "
                "not running on %s" % LM_BASE)
            return "clear", []
        log("  LM Studio API check failed: %r" % (e,))
        return "indeterminate", (
            "LM Studio API unreachable, state unknown: "
            "%r" % (e,))
    except (TimeoutError, socket.timeout) as e:
        log("  LM Studio API check failed: %r" % (e,))
        return "indeterminate", (
            "LM Studio API timed out: %r" % (e,))
    except Exception as e:
        log("  LM Studio API check failed: %r" % (e,))
        return "indeterminate", (
            "LM Studio API check failed: %r" % (e,))


# ---------------- environment header ----------------

def registry_display_adapters():
    adapters = []
    try:
        import winreg
    except Exception as e:
        log("  registry adapters: winreg unavailable: %r"
            % (e,))
        return adapters
    try:
        base = winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"SYSTEM\CurrentControlSet\Control\Class"
            r"\{4d36e968-e325-11ce-bfc1-08002be10318}")
    except Exception as e:
        log("  registry adapters: class key unavailable: "
            "%r" % (e,))
        return adapters
    i = 0
    try:
        while len(adapters) < 32:
            try:
                sub = winreg.EnumKey(base, i)
            except OSError:
                break
            i += 1
            try:
                sk = winreg.OpenKey(base, sub)
                try:
                    desc = winreg.QueryValueEx(
                        sk, "DriverDesc")[0]
                    ver = winreg.QueryValueEx(
                        sk, "DriverVersion")[0]
                finally:
                    winreg.CloseKey(sk)
            except Exception:
                continue
            adapters.append({"name": str(desc),
                             "driver": str(ver)})
    finally:
        try:
            winreg.CloseKey(base)
        except Exception:
            pass
    return adapters


def driver_via_cim():
    ps = ("Get-CimInstance Win32_VideoController | "
          "Select-Object Name,DriverVersion,"
          "AdapterRAM,VideoProcessor | Format-List")
    rc, out = run_capture("powershell",
                          ["-NoProfile", "-Command", ps],
                          60)
    body = (out or "").strip()
    if rc is None or not body or body.startswith("ERROR"):
        return [], ("unavailable (rc=%s): %s"
                    % (rc, body[:200] if body
                       else "no output"))
    return [ln.rstrip() for ln in body.splitlines()
            if ln.strip()], "ok"


def torch_probe_for(python_exe, label):
    """Bounded torch/ROCm version probe for one
    interpreter. Returns a dict; absence of torch is
    recorded, never treated as an error."""
    if python_exe is None or not Path(python_exe).is_file():
        return {"label": label, "python": None,
                "torch": None, "hip": None,
                "detail": "interpreter not present"}
    rc, out = run_capture(
        python_exe,
        ["-c",
         "import torch; print(torch.__version__); "
         "print(getattr(torch.version, 'hip', None)); "
         "print(torch.cuda.is_available() "
         "if hasattr(torch, 'cuda') else 'n/a')"],
        TOOL_TIMEOUT_S)
    lines = [ln.strip() for ln in (out or "").splitlines()
             if ln.strip()]
    if rc == 0 and lines:
        return {"label": label, "python": str(python_exe),
                "torch": lines[0],
                "hip": lines[1] if len(lines) > 1 else None,
                "detail": "ok (rc=0)"}
    return {"label": label, "python": str(python_exe),
            "torch": None, "hip": None,
            "detail": ("unavailable (rc=%s): %s"
                       % (rc, (out or "").strip()[:200]))}


def print_env_header(adapters):
    log("=== ENVIRONMENT ===")
    log("  os: %s" % platform.platform())
    try:
        log("  win32_ver: %s" % (platform.win32_ver(),))
    except Exception as e:
        log("  win32_ver: unavailable: %r" % (e,))
    log("  python (this script, stdlib only): %s (%s)"
        % (sys.version.split()[0], sys.executable))
    log("  script (input file): %s (%s bytes)"
        % (os.path.abspath(__file__),
           file_size_or_none(__file__)))
    log("  HIP_PATH env: %s" % os.environ.get("HIP_PATH"))
    log("  ROCM_PATH env: %s" % os.environ.get("ROCM_PATH"))
    hipcc_path = shutil.which("hipcc")
    log("  hipcc on PATH: %s" % hipcc_path)
    hipcc_info = {"path": hipcc_path, "rc": None,
                  "version_head": None}
    if hipcc_path:
        rc, out = run_capture(hipcc_path, ["--version"],
                              TOOL_TIMEOUT_S)
        hipcc_info["rc"] = rc
        hipcc_info["version_head"] = (out or "").strip()[:500]
        log("  hipcc --version (rc=%s): %s"
            % (rc, first_line(out)))
    log("  candidate venvs:")
    torch_probes = []
    for v in CANDIDATE_VENVS:
        py = v / "Scripts" / "python.exe"
        log("    venv: %s (present=%s)"
            % (v, v.is_dir()))
        probe = torch_probe_for(
            py if py.is_file() else None, str(v))
        torch_probes.append(probe)
        log("    torch probe [%s]: torch=%s hip=%s (%s)"
            % (probe["label"], probe["torch"],
               probe["hip"], probe["detail"]))
    self_probe = torch_probe_for(sys.executable,
                                 "this interpreter")
    torch_probes.append(self_probe)
    log("    torch probe [this interpreter]: torch=%s "
        "hip=%s (%s)" % (self_probe["torch"],
                         self_probe["hip"],
                         self_probe["detail"]))
    if adapters:
        for a in adapters:
            log("  driver (registry): %s | driver %s"
                % (a["name"], a["driver"]))
    else:
        log("  driver (registry): no adapters read")
    cim_lines, cim_detail = driver_via_cim()
    if cim_lines:
        for ln in cim_lines:
            log("  driver (CIM): %s" % ln)
    else:
        log("  driver (CIM): %s" % cim_detail)
    try:
        usage = shutil.disk_usage("D:\\")
        log("  disk D:: %.1f GB free of %.1f GB"
            % (usage.free / 1e9, usage.total / 1e9))
        disk_free_gb = usage.free / 1e9
    except Exception as e:
        log("  disk D:: unavailable: %r" % (e,))
        disk_free_gb = None
    log("  CPU logical cores (os.cpu_count): %s"
        % os.cpu_count())
    return {"hipcc": hipcc_info,
            "torch_probes": torch_probes,
            "cim_lines": cim_lines,
            "disk_free_gb": disk_free_gb,
            "cpu_cores": os.cpu_count()}


# ---------------- GPU clock / power ----------------
# Same bounded attempt as the toolchain check: the
# project venvs' amdsmi/rocm-smi if present, else an
# in-band "unavailable" (the standing result on this
# PC -- reported, never faked).

def find_smi_exes():
    found = []
    for root in [str(v) for v in CANDIDATE_VENVS]:
        for rel in (r"Lib\site-packages\_rocm_sdk_core"
                    r"\bin\amdsmi.exe",
                    r"Lib\site-packages\_rocm_sdk_core"
                    r"\bin\rocm-smi.exe",
                    r"Scripts\amdsmi.exe",
                    r"Scripts\rocm-smi.exe"):
            p = os.path.join(root, rel)
            if os.path.exists(p):
                found.append(p)
    return found


def log_gpu_state(tag):
    log("--- GPU clock/power state (%s) ---" % tag)
    exes = find_smi_exes()
    if not exes:
        msg = ("unavailable: no amdsmi/rocm-smi "
               "executable found in the project venvs; "
               "clock + power state cannot be sampled "
               "on this run")
        log("  GPU clock/power: %s" % msg)
        return msg
    captured = []
    # Aggregate time bound: every subcommand in
    # this call shares the GPU_STATE_BUDGET_S
    # budget, so the end sample in finish() can
    # never eat the margin reserved for emitting
    # RESULT_JSON before the 7200 s agent cap.
    sample_start = time.time()
    budget_spent = False
    for exe in exes:
        if budget_spent:
            break
        for sub in ("showclocks", "metric"):
            remaining = GPU_STATE_BUDGET_S - (
                time.time() - sample_start)
            if remaining < 1:
                log("  GPU clock/power: aggregate "
                    "budget %ds exhausted; remaining "
                    "samples skipped"
                    % GPU_STATE_BUDGET_S)
                budget_spent = True
                break
            rc, out = run_capture(
                exe, [sub],
                int(min(GPU_STATE_CMD_TIMEOUT_S,
                        remaining)))
            body = (out or "").strip()
            log("  [%s %s rc=%s]" % (exe, sub, rc))
            if body:
                for ln in body.splitlines()[:40]:
                    log("    %s" % ln.rstrip())
                captured.append("%s %s" % (exe, sub))
            else:
                log("    (no output)")
    if captured:
        return "captured via " + "; ".join(captured)
    msg = ("unavailable: amdsmi/rocm-smi executables "
           "were found but produced no clock/power "
           "output")
    log("  GPU clock/power: %s" % msg)
    return msg


# ---------------- result emission ----------------

def emit_result(summary):
    """Emit RESULT_JSON; on serialise failure fall
    back to a minimal line so this job never dies
    silently."""
    try:
        log("RESULT_JSON " + json.dumps(summary))
        return
    except Exception as e:
        log("  emit_result: full summary failed to "
            "serialise: %r" % (e,))
    try:
        log("RESULT_JSON " + json.dumps({
            "item": "10-llama-cpp-build-rocm",
            "status": "blocked",
            "verdict": ("not-built: RESULT_JSON "
                        "serialise error in parent")}))
    except Exception:
        print("RESULT_JSON status=blocked "
              "verdict=not-built: emit_result failed",
              flush=True)


def finish(summary, gpu_start):
    """Sample the end GPU state, attach timing, emit
    RESULT_JSON, and return 0. Every exit path after
    stage 0 goes through here so the end sample and
    the RESULT_JSON are never skipped. The end
    sample is aggregate-bounded by
    GPU_STATE_BUDGET_S (see log_gpu_state), so it
    cannot push emission past the agent hard cap."""
    summary["gpu_state_start"] = gpu_start
    summary["gpu_state_end"] = log_gpu_state("end")
    summary["elapsed_s"] = round(elapsed(), 1)
    emit_result(summary)
    log("=== LLAMA.CPP ROCM BUILD DONE (verdict: %s) ==="
        % summary.get("verdict"))
    return 0


# ---------------- stage 1: clone / reuse ----------------

def normalize_remote(url):
    u = (url or "").strip().lower()
    if u.endswith("/"):
        u = u[:-1]
    if u.endswith(".git"):
        u = u[:-4]
    return u


def git_head_commit(git_exe):
    rc, out = run_capture(
        git_exe, ["-C", str(SRC_DIR), "rev-parse", "HEAD"],
        TOOL_TIMEOUT_S)
    if rc == 0:
        commit = (out or "").strip().splitlines()
        if commit and re.fullmatch(r"[0-9a-f]{7,64}",
                                   commit[0].strip()):
            return commit[0].strip()
    return None


def stage_clone(git_exe):
    """Returns (ok, detail_dict). Reuse rules are
    fail-closed: an existing src folder is reused
    ONLY when it carries a .git whose origin remote
    is the upstream repo; an existing folder without
    a .git (or with a different origin) aborts the
    job -- nothing is deleted, pulled, or
    overwritten."""
    log("=== STAGE 1: clone upstream llama.cpp ===")
    info = {"src_dir": str(SRC_DIR), "reused": False,
            "commit": None, "origin": None}
    try:
        BUILD_ROOT.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        info["detail"] = ("cannot create build root "
                          "%s: %r" % (BUILD_ROOT, e))
        log("  %s" % info["detail"])
        return False, info
    if SRC_DIR.exists() and not SRC_DIR.is_dir():
        info["detail"] = ("%s exists and is not a "
                          "directory; failing closed"
                          % SRC_DIR)
        log("  %s" % info["detail"])
        return False, info
    if SRC_DIR.is_dir():
        if not (SRC_DIR / ".git").exists():
            info["detail"] = (
                "%s already exists WITHOUT a .git; "
                "failing closed (nothing overwritten "
                "or deleted)" % SRC_DIR)
            log("  %s" % info["detail"])
            return False, info
        rc, out = run_capture(
            git_exe, ["-C", str(SRC_DIR), "remote",
                      "get-url", "origin"], TOOL_TIMEOUT_S)
        origin = (out or "").strip() if rc == 0 else None
        info["origin"] = origin
        log("  existing checkout origin: %s (rc=%s)"
            % (origin, rc))
        if normalize_remote(origin) != normalize_remote(REPO_URL):
            info["detail"] = (
                "existing checkout at %s has origin "
                "%r, not %s; failing closed (not our "
                "clone to reuse)" % (SRC_DIR, origin,
                                     REPO_URL))
            log("  %s" % info["detail"])
            return False, info
        commit = git_head_commit(git_exe)
        info["commit"] = commit
        info["reused"] = True
        if commit is None:
            info["detail"] = (
                "existing checkout verified as %s but "
                "git rev-parse HEAD gave no commit; "
                "failing closed" % REPO_URL)
            log("  %s" % info["detail"])
            return False, info
        info["detail"] = ("existing upstream checkout "
                          "reused WITHOUT pulling: "
                          "commit %s" % commit)
        log("  %s" % info["detail"])
        return True, info
    progress("clone", 0, 2, "git-clone-depth-1")
    rc, out = run_capture(
        git_exe, ["clone", "--depth", "1", REPO_URL,
                  str(SRC_DIR)], CLONE_TIMEOUT_S)
    log("  git clone rc=%s" % rc)
    log_tail(out, 20)
    if rc != 0:
        info["detail"] = ("git clone failed (rc=%s); "
                          "see log tail above" % rc)
        info["clone_output_tail"] = tail_text(out)
        return False, info
    progress("clone", 1, 2, "rev-parse")
    commit = git_head_commit(git_exe)
    info["commit"] = commit
    if commit is None:
        info["detail"] = ("clone completed but git "
                          "rev-parse HEAD gave no "
                          "commit; failing closed")
        return False, info
    info["detail"] = ("cloned upstream llama.cpp "
                      "(--depth 1) at commit %s"
                      % commit)
    log("  %s" % info["detail"])
    progress("clone", 2, 2, "ok")
    return True, info


# ---------------- stage 2: configure + build ----------------

def derive_hip_archs(adapters):
    """Derive gfx targets from the display adapters
    present BY NAME. Returns (archs, evidence): one
    arch per known card needle found in an adapter
    name, in ARCH_BY_CARD_NEEDLE order."""
    archs = []
    evidence = []
    names = [a.get("name", "") for a in adapters]
    for needle, arch in ARCH_BY_CARD_NEEDLE:
        hit = next((n for n in names if needle in n),
                   None)
        if hit is not None:
            archs.append(arch)
            evidence.append("%s -> %s (adapter: %s)"
                            % (needle, arch, hit))
    return archs, evidence


def arch_evidence_from(text, label):
    """Collect arch-bearing lines from a build log:
    any line mentioning CMAKE_HIP_ARCHITECTURES,
    AMDGPU_TARGETS, offload-arch, or a gfx target.
    Bounded to the first 40 matching lines."""
    hits = []
    for ln in (text or "").splitlines():
        low = ln.lower()
        if ("cmake_hip_architectures" in low
                or "amdgpu_targets" in low
                or "offload-arch" in low
                or "gfx1" in low or "gfx9" in low):
            hits.append(ln.strip()[:300])
        if len(hits) >= 40:
            break
    if hits:
        log("  arch evidence (%s):" % label)
        for h in hits:
            log("    %s" % h)
    return hits


def read_cmake_cache_archs(build_dir=None):
    """Read the arch lines out of CMakeCache.txt in
    the build tree (a file inside this job's own
    build area). Returns the matching lines."""
    if build_dir is None:
        build_dir = BUILD_DIR_HIP
    cache = build_dir / "CMakeCache.txt"
    hits = []
    try:
        text = cache.read_text(encoding="utf-8",
                               errors="replace")
    except Exception as e:
        log("  CMakeCache.txt unreadable: %r" % (e,))
        return hits
    for ln in text.splitlines():
        low = ln.lower()
        if ("hip_architectures" in low
                or "amdgpu_targets" in low
                or "gpu_targets" in low):
            hits.append(ln.strip()[:300])
    if hits:
        log("  arch evidence (CMakeCache.txt):")
        for h in hits:
            log("    %s" % h)
    return hits


def find_binary(name, build_dir=None):
    """Locate one built binary: llama.cpp puts its
    executables in <build>/bin, with <build> itself
    as the fallback. Returns a Path or None."""
    if build_dir is None:
        build_dir = BUILD_DIR_HIP
    for cand in (build_dir / "bin" / (name + ".exe"),
                 build_dir / (name + ".exe")):
        if cand.is_file():
            return cand
    return None


def existing_targets(build_dir=None):
    return {t: (str(find_binary(t, build_dir))
                if find_binary(t, build_dir) else None)
            for t in TARGETS}


VSWHERE = Path(r"C:\Program Files (x86)\Microsoft "
               r"Visual Studio\Installer\vswhere.exe")


def vs_installations():
    """Visual Studio installs via vswhere (if
    present): all installs, and the subset carrying
    the VC C++ tools component. Adapted from
    llama-cpp-toolchain-check.py's proven search.
    Returns (present, all_paths, vc_tool_paths)."""
    if not VSWHERE.is_file():
        log("  vswhere: NOT FOUND at %s" % VSWHERE)
        return False, [], []
    log("  vswhere: %s" % VSWHERE)
    rc, out = run_capture(
        VSWHERE, ["-all", "-property",
                  "installationPath"], TOOL_TIMEOUT_S)
    all_paths = [ln.strip()
                 for ln in (out or "").splitlines()
                 if ln.strip()]
    log("    all installs (rc=%s): %s" % (rc, all_paths))
    rc2, out2 = run_capture(
        VSWHERE, ["-products", "*", "-requires",
                  "Microsoft.VisualStudio.Component."
                  "VC.Tools.x86.x64",
                  "-property", "installationPath"],
        TOOL_TIMEOUT_S)
    vc_paths = [ln.strip()
                for ln in (out2 or "").splitlines()
                if ln.strip()]
    log("    installs with VC Tools x86.x64 (rc=%s): "
        "%s" % (rc2, vc_paths))
    return True, all_paths, vc_paths


def cl_under_vs(vs_paths):
    """Bounded cl.exe search under VS installs:
    <install>/VC/Tools/MSVC/<ver>/bin/Hostx64/x64/
    cl.exe preferred (plus Hostx64/x86 / Hostx86/x64
    / Hostx86/x86). The MSVC version level is one
    capped listing. Same pattern as the toolchain
    check."""
    hits = []
    for vs in vs_paths:
        msvc_root = Path(vs) / "VC" / "Tools" / "MSVC"
        if not msvc_root.is_dir():
            log("    no VC Tools MSVC dir under %s" % vs)
            continue
        try:
            vers = sorted(msvc_root.iterdir(),
                          key=lambda e: e.name)
        except Exception as e:
            log("    MSVC listing failed under %s: %r"
                % (vs, e))
            continue
        for ver in vers[:8]:
            for host in (r"bin\Hostx64\x64",
                         r"bin\Hostx64\x86",
                         r"bin\Hostx86\x64",
                         r"bin\Hostx86\x86"):
                p = ver / host / "cl.exe"
                if p.is_file():
                    hits.append(str(p))
                    log("    cl.exe candidate: %s" % p)
    return hits


def locate_probed_cl():
    """Locate AND probe an MSVC cl.exe: vswhere
    finds the VS installs, the MSVC Tools tree
    under them yields cl.exe candidates
    (Hostx64/x64 first), and each candidate is run
    with no args so its rc + banner are recorded --
    exactly the probe the toolchain check ran on
    the under-VS cl (banner, rc=0). Returns
    (cl_path, probe) where probe carries the
    winning candidate's rc + banner line, or
    (None, probe) with every candidate's probe
    recorded when none qualifies. A candidate
    counts ONLY on probe evidence: rc == 0 AND a
    non-empty banner line; mere presence on disk
    does not count."""
    _present, vs_all, vs_vc = vs_installations()
    hits = cl_under_vs(vs_vc or vs_all)
    probe = {"candidates": [], "rc": None,
             "banner": None, "searched_installs":
             vs_vc or vs_all}
    for cand in hits:
        rc, out = run_capture(cand, [], TOOL_TIMEOUT_S)
        banner = first_line(out)
        log("    cl probe: %s -> rc=%s, banner: %s"
            % (cand, rc, banner))
        probe["candidates"].append(
            {"path": cand, "rc": rc, "banner": banner})
        if rc == 0 and banner:
            probe["rc"] = rc
            probe["banner"] = banner
            return cand, probe
    return None, probe


WINDOWS_SDK_ROOT = Path(r"C:\Program Files (x86)"
                        r"\Windows Kits\10")


def _version_key(name):
    """Sort key for a dotted version folder name:
    numeric components compare numerically, anything
    else sorts as -1 in its slot. Used ONLY to pick
    the highest Windows SDK version folder."""
    parts = []
    for piece in str(name).split("."):
        try:
            parts.append(int(piece))
        except Exception:
            parts.append(-1)
    return parts


def locate_windows_sdk():
    """Locate the Windows SDK: under
    <SDK root>/bin, pick the highest versioned
    subfolder containing BOTH x64/rc.exe and
    x64/mt.exe. Returns (info, error): on success
    info carries version, bin_x64, rc_exe, mt_exe and
    the SDK root; on failure info is the partial
    record and error names what was not found."""
    info = {"sdk_root": str(WINDOWS_SDK_ROOT),
            "bin_root": str(WINDOWS_SDK_ROOT / "bin"),
            "version": None, "bin_x64": None,
            "rc_exe": None, "mt_exe": None,
            "candidates_seen": []}
    bin_root = WINDOWS_SDK_ROOT / "bin"
    if not bin_root.is_dir():
        return info, ("Windows SDK bin root NOT FOUND: "
                      "%s" % bin_root)
    try:
        entries = sorted(bin_root.iterdir(),
                         key=lambda e: _version_key(e.name),
                         reverse=True)
    except Exception as e:
        return info, ("Windows SDK bin root listing "
                      "failed (%s): %r" % (bin_root, e))
    for entry in entries:
        if not entry.is_dir():
            continue
        rc_exe = entry / "x64" / "rc.exe"
        mt_exe = entry / "x64" / "mt.exe"
        has_both = rc_exe.is_file() and mt_exe.is_file()
        info["candidates_seen"].append(
            {"version": entry.name,
             "rc_exe": str(rc_exe),
             "rc_present": rc_exe.is_file(),
             "mt_exe": str(mt_exe),
             "mt_present": mt_exe.is_file()})
        log("    SDK bin candidate %s: rc.exe=%s "
            "mt.exe=%s" % (entry.name, rc_exe.is_file(),
                           mt_exe.is_file()))
        if has_both and info["version"] is None:
            info["version"] = entry.name
            info["bin_x64"] = str(entry / "x64")
            info["rc_exe"] = str(rc_exe)
            info["mt_exe"] = str(mt_exe)
    if info["version"] is None:
        return info, (
            "no Windows SDK version folder under %s "
            "contains BOTH x64/rc.exe and x64/mt.exe "
            "(candidates seen: %s)"
            % (bin_root, info["candidates_seen"]))
    log("  Windows SDK: version %s, bin x64: %s"
        % (info["version"], info["bin_x64"]))
    log("  Windows SDK rc.exe: %s" % info["rc_exe"])
    log("  Windows SDK mt.exe: %s" % info["mt_exe"])
    return info, None


def derive_msvc_paths(cl_path):
    """Derive the MSVC install layout from the
    already-probed cl.exe path. cl lives at
    <VS>/VC/Tools/MSVC/<ver>/bin/Hostx64/x64/cl.exe:
    the MSVC <ver> root is four levels up from the
    cl bin dir (../../.. from bin/Hostx64/x64 reaches
    <ver> via bin -> Hostx64's parent chain; here
    computed by anchoring on the 'MSVC' path
    component so a layout surprise fails loudly
    instead of silently producing wrong paths), and
    the VS install root is the parent of the VC
    folder. Returns (info, error)."""
    info = {"cl_path": str(cl_path),
            "cl_bin_dir": str(Path(cl_path).parent),
            "msvc_root": None, "msvc_version": None,
            "vs_root": None, "msvc_include": None,
            "msvc_lib_x64": None}
    parts = Path(cl_path).parts
    # Anchor on the VC/Tools/MSVC component triple.
    anchor = None
    for i in range(len(parts) - 2):
        if (parts[i].lower() == "vc"
                and parts[i + 1].lower() == "tools"
                and parts[i + 2].lower() == "msvc"):
            anchor = i
            break
    if anchor is None or anchor + 3 >= len(parts):
        return info, (
            "cannot derive MSVC root from cl path %s: "
            "no VC/Tools/MSVC/<ver> components found"
            % cl_path)
    msvc_root = Path(*parts[:anchor + 4])
    vs_root = Path(*parts[:anchor])
    info["msvc_root"] = str(msvc_root)
    info["msvc_version"] = parts[anchor + 3]
    info["vs_root"] = str(vs_root)
    info["msvc_include"] = str(msvc_root / "include")
    info["msvc_lib_x64"] = str(msvc_root / "lib" / "x64")
    log("  MSVC root (derived from cl path): %s "
        "(version %s)" % (msvc_root, parts[anchor + 3]))
    log("  VS install root (derived): %s" % vs_root)
    return info, None


def build_dev_env(cl_path):
    """Build the developer environment vcvars would
    normally provide, deterministically and WITHOUT
    invoking vcvars or any cmd wrapper (attempt 2,
    job 20261209-132158: configure found MSVC but the
    test LINK failed because CMake's vs_link_exe
    invoked `rc` -- the Windows resource compiler --
    which lives in the Windows SDK and is only on
    PATH under vcvars; CMAKE_MT was likewise
    NOTFOUND. The same gap threatens INCLUDE/LIB for
    real compiles). Returns (env, info, error):
    every component path is existence-checked and
    logged; ANY missing component returns error
    naming it and env=None -- no partial env is ever
    handed to a child silently."""
    info = {"sdk": None, "msvc": None,
            "components": {}, "path_prepend": [],
            "include": None, "lib": None}
    sdk, err = locate_windows_sdk()
    info["sdk"] = sdk
    if err:
        return None, info, err
    msvc, err = derive_msvc_paths(cl_path)
    info["msvc"] = msvc
    if err:
        return None, info, err
    ver = sdk["version"]
    sdk_inc = WINDOWS_SDK_ROOT / "Include" / ver
    sdk_lib = WINDOWS_SDK_ROOT / "Lib" / ver
    components = {
        "cl_bin_dir (Hostx64/x64)": Path(cl_path).parent,
        "sdk_bin_x64": Path(sdk["bin_x64"]),
        "rc_exe": Path(sdk["rc_exe"]),
        "mt_exe": Path(sdk["mt_exe"]),
        "msvc_include": Path(msvc["msvc_include"]),
        "msvc_lib_x64": Path(msvc["msvc_lib_x64"]),
        "sdk_include_ucrt": sdk_inc / "ucrt",
        "sdk_include_um": sdk_inc / "um",
        "sdk_include_shared": sdk_inc / "shared",
        "sdk_lib_ucrt_x64": sdk_lib / "ucrt" / "x64",
        "sdk_lib_um_x64": sdk_lib / "um" / "x64",
    }
    for label, path in components.items():
        present = path.is_dir() if label.endswith(
            ("bin_dir (Hostx64/x64)", "sdk_bin_x64",
             "msvc_include", "msvc_lib_x64",
             "sdk_include_ucrt", "sdk_include_um",
             "sdk_include_shared", "sdk_lib_ucrt_x64",
             "sdk_lib_um_x64")) else path.is_file()
        info["components"][label] = {
            "path": str(path), "present": bool(present)}
        log("  dev env component %-24s %s (present=%s)"
            % (label, path, present))
        if not present:
            return None, info, (
                "developer environment component "
                "MISSING: %s = %s; failing stage 2 "
                "closed (no partial env passed)"
                % (label, path))
    path_prepend = [str(Path(cl_path).parent),
                    sdk["bin_x64"]]
    include_dirs = [msvc["msvc_include"],
                    str(sdk_inc / "ucrt"),
                    str(sdk_inc / "um"),
                    str(sdk_inc / "shared")]
    lib_dirs = [msvc["msvc_lib_x64"],
                str(sdk_lib / "ucrt" / "x64"),
                str(sdk_lib / "um" / "x64")]
    env = dict(os.environ)
    old_path = env.get("PATH", "")
    env["PATH"] = ";".join(
        path_prepend + ([old_path] if old_path else []))
    env["INCLUDE"] = ";".join(include_dirs)
    env["LIB"] = ";".join(lib_dirs)
    info["path_prepend"] = path_prepend
    info["include"] = env["INCLUDE"]
    info["lib"] = env["LIB"]
    log("  dev env PATH prepend: %s" % path_prepend)
    log("  dev env INCLUDE: %s" % env["INCLUDE"])
    log("  dev env LIB: %s" % env["LIB"])
    return env, info, None


def probe_toolchain(cl_path, dev_env, build_dir=None):
    """Pre-configure toolchain probe: compile+link a
    trivial C file with the located cl.exe under the
    constructed env, inside the build tree (this
    job's own build area). Proves the env end-to-end
    -- headers, libs, and the rc/mt-adjacent link
    step CMake's test compile needs -- BEFORE cmake
    runs. Returns (ok, info): ok only on rc=0 AND
    the probe exe existing on disk."""
    info = {"src": None, "exe": None, "rc": None,
            "output_tail": None}
    if build_dir is None:
        build_dir = BUILD_DIR_HIP
    probe_src = build_dir / "toolchain-probe.c"
    probe_exe = build_dir / "toolchain-probe.exe"
    probe_obj = build_dir / "toolchain-probe.obj"
    info["src"] = str(probe_src)
    info["exe"] = str(probe_exe)
    try:
        probe_src.write_text(
            "int main(void) { return 0; }\n",
            encoding="ascii")
    except Exception as e:
        info["output_tail"] = ("cannot write probe "
                               "source %s: %r"
                               % (probe_src, e))
        log("  toolchain probe: %s" % info["output_tail"])
        return False, info
    for stale in (probe_exe, probe_obj):
        try:
            if stale.is_file():
                stale.unlink()
        except Exception as e:
            log("  toolchain probe: stale %s not "
                "removable: %r (continuing; the exe "
                "existence check below uses a fresh "
                "link)" % (stale, e))
    log("  toolchain probe: %s /nologo %s "
        "/Fe:%s (cwd=%s)"
        % (cl_path, probe_src.name, probe_exe.name,
           build_dir))
    rc, out = run_capture(
        cl_path, ["/nologo", probe_src.name,
                  "/Fe:" + probe_exe.name],
        TOOL_TIMEOUT_S, cwd=build_dir, env=dev_env)
    info["rc"] = rc
    info["output_tail"] = tail_text(out)
    log("  toolchain probe rc=%s" % rc)
    log_tail(out, 20)
    exe_ok = probe_exe.is_file()
    log("  toolchain probe exe produced: %s (%s)"
        % (exe_ok, probe_exe))
    if rc != 0 or not exe_ok:
        return False, info
    return True, info


# ---------------- HIP CMake package config ----------------
# Attempt 3 (job 20261209-133142): the dev-env fix
# worked (all 11 components present, toolchain
# probe compile+LINK PASS) but cmake configure
# failed rc=1 at ggml/src/ggml-hip/CMakeLists.txt:46
# find_package(hip): no hipConfig.cmake /
# hip-config.cmake / hip.cps found -- CMake was
# never told where the HIP package config lives.
# The hipcc on this PC is a TheRock pip-SDK wrapper
# at <Python312>\Scripts\hipcc.EXE whose --version
# output reports an InstalledDir under
# <Python312>\Lib\site-packages\_rocm_sdk_core\
# lib\llvm\bin. Attempt 4 (job 20261209-133700)
# searched all of those roots' fixed relative
# dirs and found NO config anywhere, so the
# locator below is widened -- still bounded,
# read-only, and fail-closed: HIP_PATH / ROCM_PATH
# environment roots, the system HIP SDK under
# C:\Program Files\AMD\ROCm (single-level listing,
# each version dir a root), system-SDK roots
# implied by a hipcc found on PATH, the hip.cps
# filename form CMake also sought in attempt 3,
# and one capped recursive sweep per root (max
# depth 5 below the root, max 20,000 entries
# visited per root). Every searched location and
# every root's sweep outcome is recorded.

HIP_CMAKE_REL_DIRS = [Path("lib") / "cmake" / "hip",
                      Path("lib") / "cmake",
                      Path("share") / "hip" / "cmake",
                      Path("cmake")]
HIP_CMAKE_FILENAMES = ["hipConfig.cmake",
                       "hip-config.cmake"]
HIP_CPS_FILENAME = "hip.cps"
HIP_ALL_FILENAMES = HIP_CMAKE_FILENAMES + [
    HIP_CPS_FILENAME]
# Bounded recursive sweep caps (per candidate
# root): never descend deeper than this many
# levels below the root, and never visit more
# than this many entries (files + directories).
HIP_SWEEP_MAX_DEPTH = 5
HIP_SWEEP_MAX_ENTRIES = 20000
ROCM_SDK_PACKAGES = ["_rocm_sdk_core",
                     "_rocm_sdk_devel",
                     "_rocm_sdk_libraries"]
# System HIP SDK install root (bounded
# single-level listing only; see
# system_rocm_roots()).
SYSTEM_ROCM_ROOT = Path(r"C:\Program Files\AMD\ROCm")


def parse_installed_dir(version_text):
    """Extract the InstalledDir reported by
    hipcc --version, if any. Accepts
    'InstalledDir: <path>' / 'InstalledDir=<path>';
    returns the path string trimmed of surrounding
    quotes/whitespace, or None."""
    for ln in (version_text or "").splitlines():
        if "InstalledDir" not in ln:
            continue
        m = re.search(r"InstalledDir\s*[:=]\s*(.+)$",
                      ln.strip())
        if m:
            val = m.group(1).strip().strip('"').strip()
            if val:
                return val
    return None


def _add_hip_candidate(candidates, seen, root,
                       origin):
    """Append one (root, origin) candidate,
    de-duplicated case-insensitively (Windows
    paths), preserving first-seen order."""
    if root is None:
        return
    text = str(root).strip()
    if not text:
        return
    key = text.lower()
    if key in seen:
        return
    seen.add(key)
    candidates.append({"root": text, "origin": origin})


def _truncate_at_part(root, part_name):
    """If `part_name` is a component of `root`,
    return the path truncated to include that
    component (e.g. the _rocm_sdk_core root inside
    an InstalledDir); else None. Parsed as a
    PureWindowsPath: the evidence paths are
    Windows paths, so their components must split
    on backslashes regardless of parser."""
    parts = PureWindowsPath(root).parts
    for i, part in enumerate(parts):
        if part.lower() == part_name.lower():
            return PureWindowsPath(*parts[:i + 1])
    return None


def _truncate_after_part(root, part_name, extra=0):
    """If `part_name` is a component of `root`,
    return the path truncated to include that
    component plus `extra` following components
    (e.g. the <version> dir after a 'ROCm'
    component in a system SDK path:
    C:\\Program Files\\AMD\\ROCm\\<version>); else
    None. PureWindowsPath parsing, as in
    _truncate_at_part."""
    parts = PureWindowsPath(root).parts
    for i, part in enumerate(parts):
        if part.lower() == part_name.lower():
            end = i + 1 + extra
            if end <= len(parts):
                return PureWindowsPath(*parts[:end])
            return None
    return None


def system_rocm_roots():
    """Bounded single-level listing of the system
    HIP SDK root C:\\Program Files\\AMD\\ROCm:
    the root itself plus each immediate version
    subdirectory as a candidate root. Returns
    (roots, note): roots is a list of path
    strings (possibly just the root itself, or
    empty when the root does not exist); note
    records what the listing found or why it
    could not run, for res["hip_cmake"]. No
    deeper listing happens here -- the per-root
    capped sweep does the deeper looking."""
    note = {"system_rocm_root": str(SYSTEM_ROCM_ROOT),
            "exists": False, "version_dirs": [],
            "error": None}
    roots = []
    try:
        exists = SYSTEM_ROCM_ROOT.is_dir()
    except Exception as e:
        note["error"] = "is_dir check failed: %r" % (e,)
        return roots, note
    note["exists"] = bool(exists)
    if not exists:
        note["error"] = "system ROCm root not present"
        return roots, note
    roots.append(str(SYSTEM_ROCM_ROOT))
    try:
        entries = sorted(SYSTEM_ROCM_ROOT.iterdir(),
                         key=lambda e: e.name)
    except Exception as e:
        note["error"] = ("single-level listing "
                          "failed: %r" % (e,))
        return roots, note
    for entry in entries[:64]:
        try:
            if entry.is_dir():
                note["version_dirs"].append(entry.name)
                roots.append(str(entry))
        except Exception:
            continue
    return roots, note


def hip_cmake_candidates(hipcc_path,
                         hipcc_version_text,
                         extra_roots=None):
    """Derive the bounded candidate SDK roots for
    the HIP CMake package config, each labeled
    with its origin. Sources, in order:
      (a) the HIP_PATH and ROCM_PATH environment
          variables, when set;
      (b) the system HIP SDK: C:\\Program
          Files\\AMD\\ROCm itself plus each
          immediate version subdirectory (bounded
          single-level listing; see
          system_rocm_roots());
      (c) the hipcc path and the InstalledDir
          parsed from its --version output (the
          InstalledDir itself, its first 4
          ancestors, and its _rocm_sdk_core
          truncation) -- including, for a hipcc
          found on PATH, the system SDK root its
          resolved path implies (its first 4
          ancestors and the ROCm\\<version>
          truncation of its path or of the
          InstalledDir);
      (d) the Python312 site-packages
          _rocm_sdk_core / _rocm_sdk_devel /
          _rocm_sdk_libraries trees -- the
          Python312 root is derived from the
          hipcc path (<Python312>/Scripts/hipcc)
          and, as a fallback root, the default
          per-user Python312 install under the
          current user's home;
      (e) the project venvs' _rocm_sdk_core
          trees (CANDIDATE_VENVS, the same list
          the env header probes);
      (f) caller-supplied extra roots
          (extra_roots: (root, origin) pairs) --
          used only by stage 2c, which passes the
          chosen SDK environment's trees after a
          rocm-sdk init there.
    No other roots are searched: no guessing and
    no invented paths. Returns (candidates,
    installed_dir, notes): notes records the
    env-var values seen and the system ROCm
    listing outcome for res["hip_cmake"]."""
    candidates = []
    seen = set()
    notes = {"hip_path_env": os.environ.get("HIP_PATH"),
             "rocm_path_env": os.environ.get("ROCM_PATH"),
             "hipcc_on_path": None,
             "system_rocm": None}
    installed_dir = parse_installed_dir(
        hipcc_version_text)
    # (a) HIP_PATH / ROCM_PATH environment roots.
    for var in ("HIP_PATH", "ROCM_PATH"):
        val = os.environ.get(var)
        if val and val.strip():
            _add_hip_candidate(
                candidates, seen, val.strip(),
                "env:" + var)
    # (b) System HIP SDK roots.
    sys_roots, sys_note = system_rocm_roots()
    notes["system_rocm"] = sys_note
    for root in sys_roots:
        origin = ("system-rocm-root"
                  if root == str(SYSTEM_ROCM_ROOT)
                  else "system-rocm-version-dir")
        _add_hip_candidate(candidates, seen, root,
                           origin)
    # (c) hipcc path / InstalledDir evidence.
    # Parsed as PureWindowsPaths (see
    # _truncate_at_part): these are Windows paths
    # by construction. A hipcc found on PATH whose
    # resolved path sits inside a system SDK
    # implies that SDK's root the same way the
    # InstalledDir does.
    if not hipcc_path:
        hipcc_path = shutil.which("hipcc")
        notes["hipcc_on_path"] = hipcc_path
    if installed_dir:
        inst = PureWindowsPath(installed_dir)
        _add_hip_candidate(
            candidates, seen, inst,
            "hipcc-installed-dir")
        for anc in list(inst.parents)[:4]:
            _add_hip_candidate(
                candidates, seen, anc,
                "hipcc-installed-dir-ancestor")
        core = _truncate_at_part(installed_dir,
                                 "_rocm_sdk_core")
        if core is not None:
            _add_hip_candidate(
                candidates, seen, core,
                "hipcc-installed-dir-sdk-core-root")
        sdk = _truncate_after_part(installed_dir,
                                   "ROCm", extra=1)
        if sdk is not None:
            _add_hip_candidate(
                candidates, seen, sdk,
                "hipcc-installed-dir-system-sdk-root")
    python_roots = []
    if hipcc_path:
        hipcc_p = PureWindowsPath(hipcc_path)
        _add_hip_candidate(
            candidates, seen, hipcc_p.parent,
            "hipcc-dir")
        for anc in list(hipcc_p.parents)[:4]:
            _add_hip_candidate(
                candidates, seen, anc,
                "hipcc-path-ancestor")
        sdk = _truncate_after_part(hipcc_path,
                                   "ROCm", extra=1)
        if sdk is not None:
            _add_hip_candidate(
                candidates, seen, sdk,
                "hipcc-path-system-sdk-root")
        if hipcc_p.parent.name.lower() == "scripts":
            python_roots.append(
                str(hipcc_p.parent.parent))
            _add_hip_candidate(
                candidates, seen, hipcc_p.parent.parent,
                "hipcc-python-root")
    # (d) Python312 site-packages SDK trees.
    default_py = PureWindowsPath(
        str(Path.home())) / "AppData" / "Local" \
        / "Programs" / "Python" / "Python312"
    if all(str(r).lower() != str(default_py).lower()
           for r in python_roots):
        python_roots.append(str(default_py))
    for py_root in python_roots:
        site = PureWindowsPath(py_root) / "Lib" \
            / "site-packages"
        for pkg in ROCM_SDK_PACKAGES:
            _add_hip_candidate(
                candidates, seen, site / pkg,
                "python312-site-packages:" + pkg)
    # (e) Project venvs' _rocm_sdk_core trees.
    for venv in CANDIDATE_VENVS:
        _add_hip_candidate(
            candidates, seen,
            venv / "Lib" / "site-packages"
            / "_rocm_sdk_core",
            "project-venv:" + str(venv))
    # (f) Caller-supplied extra roots (stage 2c).
    for root, origin in (extra_roots or []):
        _add_hip_candidate(candidates, seen, root,
                           origin)
    return candidates, installed_dir, notes


def _record_hip_hit(info, cand, fpath, form):
    """Record a verified locator hit in info.
    form is 'cmake' (hipConfig.cmake /
    hip-config.cmake: hip_dir is the directory
    containing it) or 'cps' (hip.cps only: NO
    hip_dir is recorded -- a .cps file is not a
    .cmake config dir, and none is invented; the
    caller passes CMAKE_PREFIX_PATH=<sdk root>
    alone). Returns (hip_dir, sdk_root): hip_dir
    is None for a CPS hit."""
    info["found"] = True
    info["found_form"] = form
    info["found_file"] = str(fpath)
    info["sdk_root"] = cand["root"]
    info["cmake_prefix_path"] = cand["root"]
    if form == "cmake":
        info["hip_dir"] = str(Path(fpath).parent)
        log("  HIP CMake config FOUND: %s "
            "(origin: %s)" % (fpath, cand["origin"]))
        log("  hip_DIR=%s" % info["hip_dir"])
        log("  CMAKE_PREFIX_PATH=%s" % cand["root"])
        return info["hip_dir"], cand["root"]
    log("  HIP CPS config FOUND: %s (origin: %s) "
        "-- CPS form (hip.cps) only; NO hip_DIR "
        "will be passed, CMAKE_PREFIX_PATH=%s "
        "only" % (fpath, cand["origin"],
                  cand["root"]))
    return None, cand["root"]


def _sweep_hip_root(root, cand):
    """ONE bounded recursive sweep of one
    candidate root looking for exactly
    HIP_ALL_FILENAMES. Caps: max depth
    HIP_SWEEP_MAX_DEPTH below the root, max
    HIP_SWEEP_MAX_ENTRIES entries visited.
    Read-only (os.walk; errors go through
    onerror and are recorded, bounded to the
    first 10). No other filenames are collected.
    Returns (hit_path, hit_form, sweep_record):
    hit_path/hit_form are None when the sweep
    found nothing; sweep_record carries the
    outcome ('hit' / 'none' / 'truncated'),
    entries visited, and any walk errors."""
    record = {"root": cand["root"],
              "origin": cand["origin"],
              "outcome": "none",
              "entries_visited": 0,
              "max_depth": HIP_SWEEP_MAX_DEPTH,
              "max_entries": HIP_SWEEP_MAX_ENTRIES,
              "hit_file": None, "errors": []}
    root_str = str(root)
    if not root.is_dir():
        record["outcome"] = "none"
        record["errors"].append(
            "root not a directory (or missing): %s"
            % root_str)
        return None, None, record

    def _onerror(err):
        if len(record["errors"]) < 10:
            record["errors"].append(
                "walk error: %r" % (err,))

    wanted = {name.lower(): name
              for name in HIP_ALL_FILENAMES}
    visited = 0
    truncated = False
    for dirpath, dirnames, filenames in os.walk(
            root_str, onerror=_onerror):
        rel = os.path.relpath(dirpath, root_str)
        depth = 0 if rel == "." else len(
            PureWindowsPath(rel).parts) \
            if os.sep == "\\" else rel.count(os.sep) + 1
        # Prune descent past the depth cap.
        if depth >= HIP_SWEEP_MAX_DEPTH:
            dirnames[:] = []
        # Scan this directory's own files BEFORE
        # the entry cap is applied, so a hit in a
        # directory already reached is never
        # skipped by the cap.
        for fname in filenames:
            if fname.lower() in wanted:
                hit = Path(dirpath) / fname
                try:
                    verified = hit.is_file()
                except Exception:
                    verified = False
                if verified:
                    form = ("cps" if fname.lower()
                            == HIP_CPS_FILENAME
                            else "cmake")
                    record["outcome"] = "hit"
                    record["entries_visited"] = \
                        visited + len(dirnames) \
                        + len(filenames)
                    record["hit_file"] = str(hit)
                    return hit, form, record
        visited += len(dirnames) + len(filenames)
        if visited > HIP_SWEEP_MAX_ENTRIES:
            truncated = True
            break
    record["entries_visited"] = visited
    if truncated:
        record["outcome"] = "truncated"
    return None, None, record


def locate_hip_cmake(hipcc_path,
                     hipcc_version_text,
                     extra_roots=None):
    """Bounded search for hipConfig.cmake /
    hip-config.cmake / hip.cps. Per candidate
    root, in order: the fixed relative dirs
    HIP_CMAKE_REL_DIRS first, then ONE capped
    recursive sweep of that root (max depth
    HIP_SWEEP_MAX_DEPTH, max
    HIP_SWEEP_MAX_ENTRIES entries; see
    _sweep_hip_root). Returns (info, hip_dir,
    sdk_root): info records EVERY location
    searched, every root's sweep outcome, and
    what was found (it lands in RESULT_JSON as
    res["hip_cmake"]); hip_dir is the directory
    containing a found .cmake config (the
    -Dhip_DIR value) and sdk_root is the
    candidate root it was found under (the
    CMAKE_PREFIX_PATH prefix). For a CPS-only
    find hip_dir is None while sdk_root is set
    and info["found_form"] == 'cps'. Both are
    None when nothing is found. The search
    stops at the first verified find; locations
    after it are not searched and so are not
    recorded as searched."""
    candidates, installed_dir, notes = \
        hip_cmake_candidates(hipcc_path,
                             hipcc_version_text,
                             extra_roots=extra_roots)
    info = {"hipcc_path": hipcc_path,
            "installed_dir": installed_dir,
            "candidate_notes": notes,
            "candidate_roots": candidates,
            "rel_dirs_checked": [str(d)
                                 for d in
                                 HIP_CMAKE_REL_DIRS],
            "filenames_checked": list(
                HIP_ALL_FILENAMES),
            "sweep": {"max_depth":
                      HIP_SWEEP_MAX_DEPTH,
                      "max_entries_per_root":
                      HIP_SWEEP_MAX_ENTRIES},
            "searched": [], "sweeps": [],
            "found": False, "found_form": None,
            "found_file": None,
            "hip_dir": None, "sdk_root": None,
            "cmake_prefix_path": None}
    log("  HIP CMake config locator: %d candidate "
        "root(s)" % len(candidates))
    for cand in candidates:
        log("    candidate root [%s]: %s"
            % (cand["origin"], cand["root"]))
    for cand in candidates:
        root = Path(cand["root"])
        for rel in HIP_CMAKE_REL_DIRS:
            check_dir = root / rel
            for fname in HIP_ALL_FILENAMES:
                fpath = check_dir / fname
                present = fpath.is_file()
                info["searched"].append(
                    {"root": cand["root"],
                     "origin": cand["origin"],
                     "dir": str(check_dir),
                     "file": str(fpath),
                     "present": bool(present)})
                if present:
                    form = ("cps" if fname
                            == HIP_CPS_FILENAME
                            else "cmake")
                    return (info,) + _record_hip_hit(
                        info, cand, fpath, form)
        hit, form, record = _sweep_hip_root(root,
                                            cand)
        info["sweeps"].append(record)
        log("    sweep [%s] %s: outcome=%s "
            "entries=%d"
            % (cand["origin"], cand["root"],
               record["outcome"],
               record["entries_visited"]))
        if hit is not None:
            return (info,) + _record_hip_hit(
                info, cand, hit, form)
    log("  HIP CMake config: NOT FOUND in any of "
        "%d fixed location(s) or %d root sweep(s)"
        % (len(info["searched"]), len(info["sweeps"])))
    return info, None, None



# ---------------- CMake path normalization (attempt 11) ----
# See the Attempt 11 header note: a raw-backslash
# CMAKE_MT value broke the generated
# CMakeCCompiler.cmake. Every path-valued -D is
# built ONLY through cmake_define_arg() below.
CMAKE_PATH_VALUED_VARS = {
    "CMAKE_MT", "CMAKE_RC_COMPILER",
    "CMAKE_C_COMPILER", "CMAKE_CXX_COMPILER",
    "CMAKE_HIP_COMPILER", "HIP_COMPILER",
    "CMAKE_PREFIX_PATH"}


def cmake_fwd_path(text):
    """One Windows path in forward-slash form
    (backslashes -> '/'); spaces are preserved
    (argv-form passing needs no quoting)."""
    return (text or "").replace("\\", "/")


def cmake_fwd_prefix(text):
    """A ';'-separated CMAKE_PREFIX_PATH value
    with EACH entry in forward-slash form."""
    return ";".join(cmake_fwd_path(e)
                    for e in (text or "").split(";"))


def cmake_define_arg(name, value):
    """Build one -D<name>=<value> argument,
    normalizing path-valued values to forward
    slashes. Path-valued: CMAKE_PREFIX_PATH (per
    entry), any name in CMAKE_PATH_VALUED_VARS,
    and any *_DIR name (hip_DIR, <pkg>_DIR).
    All other names are returned unchanged
    (exempt non-path scalars; see header)."""
    text = "" if value is None else str(value)
    if name == "CMAKE_PREFIX_PATH":
        text = cmake_fwd_prefix(text)
    elif name in CMAKE_PATH_VALUED_VARS \
            or name.endswith("_DIR"):
        text = cmake_fwd_path(text)
    return "-D%s=%s" % (name, text)


def normalize_cmake_define_arg(arg):
    """Normalize one already-built -D argument
    in place-form (returns it unchanged when it
    is not a -D<name>=<value> argument)."""
    if not arg.startswith("-D") or "=" not in arg:
        return arg
    name, _eq, value = arg[2:].partition("=")
    return cmake_define_arg(name, value)


# ---------------- multi-package locator (attempt 8) ----
# Required packages: see the Attempt 8 header note.
# Source: ggml-org/llama.cpp ggml/src/ggml-hip/
# CMakeLists.txt, master, fetched 2026-12-09 from
# https://raw.githubusercontent.com/ggml-org/
# llama.cpp/master/ggml/src/ggml-hip/CMakeLists.txt
# -- unconditional find_package calls are exactly:
# hip, hipblas, rocblas (all REQUIRED). rccl is
# conditional on GGML_HIP_RCCL (not set here).
GGML_HIP_REQUIRED_PACKAGES = ["hip", "hipblas",
                              "rocblas"]
POST_INIT_SDK_TREES = ["_rocm_sdk_devel",
                       "_rocm_sdk_libraries",
                       "_rocm_sdk_libraries_custom",
                       "_rocm_sdk_core"]


def pkg_cmake_filenames(pkg):
    return [pkg + "Config.cmake",
            pkg + "-config.cmake"]
def pkg_all_filenames(pkg):
    return pkg_cmake_filenames(pkg) + [pkg + ".cps"]
def pkg_rel_dirs(pkg):
    return [Path("lib") / "cmake" / pkg,
            Path("lib") / "cmake",
            Path("share") / pkg / "cmake",
            Path("cmake")]


def _record_pkg_hit(entry, cand, fpath, form):
    entry["found"] = True
    entry["found_form"] = form
    entry["found_file"] = str(fpath)
    entry["sdk_root"] = cand["root"]
    entry["cmake_prefix_path"] = cand["root"]
    if form == "cmake":
        entry["pkg_dir"] = str(Path(fpath).parent)
    log("  package %s FOUND (%s): %s (root %s)"
        % (entry["package"], form, fpath,
           cand["root"]))
    return entry


def _sweep_root_multi(root, cand, pending):
    """ONE capped sweep of one root for every
    still-pending package's filenames (same caps
    as _sweep_hip_root). Returns (hits, record):
    hits maps pkg -> (path, form)."""
    record = {"root": cand["root"],
              "origin": cand["origin"],
              "outcome": "none",
              "entries_visited": 0,
              "max_depth": HIP_SWEEP_MAX_DEPTH,
              "max_entries": HIP_SWEEP_MAX_ENTRIES,
              "hit_files": {}, "errors": []}
    root_str = str(root)
    if not root.is_dir():
        record["errors"].append(
            "root not a directory (or missing): %s"
            % root_str)
        return {}, record
    def _onerror(err):
        if len(record["errors"]) < 10:
            record["errors"].append(
                "walk error: %r" % (err,))
    wanted = {}
    for pkg in pending:
        for name in pkg_all_filenames(pkg):
            wanted[name.lower()] = pkg
    hits = {}
    visited = 0
    truncated = False
    for dirpath, dirnames, filenames in os.walk(
            root_str, onerror=_onerror):
        rel = os.path.relpath(dirpath, root_str)
        if rel == ".":
            depth = 0
        elif os.sep == "\\":
            depth = len(PureWindowsPath(rel).parts)
        else:
            depth = rel.count(os.sep) + 1
        if depth >= HIP_SWEEP_MAX_DEPTH:
            dirnames[:] = []
        for fname in filenames:
            pkg = wanted.get(fname.lower())
            if pkg is None or pkg in hits:
                continue
            hit = Path(dirpath) / fname
            try:
                verified = hit.is_file()
            except Exception:
                verified = False
            if verified:
                form = ("cps" if fname.lower()
                        == (pkg + ".cps") else "cmake")
                hits[pkg] = (hit, form)
                record["hit_files"][pkg] = str(hit)
        visited += len(dirnames) + len(filenames)
        if len(hits) == len(pending):
            break
        if visited > HIP_SWEEP_MAX_ENTRIES:
            truncated = True
            break
    record["entries_visited"] = visited
    if hits:
        record["outcome"] = "hit"
    elif truncated:
        record["outcome"] = "truncated"
    return hits, record


DEP_CLOSURE_MAX_DEPTH = 3
DEP_CLOSURE_MAX_PACKAGES = 16
CONFIG_READ_MAX_BYTES = 256 * 1024


def parse_config_dependencies(found_file, pkg):
    """Parse one located package config for the
    package names it requires. Bounded read-only
    read (at most CONFIG_READ_MAX_BYTES bytes) of
    a *-config.cmake / *Config.cmake file;
    collects find_dependency(<name> ...) calls
    and find_package(<name> ...) calls appearing
    in that config file, in first-seen order,
    excluding the package itself. CPS files are
    not parsed (they are not .cmake configs; a
    CPS-only package records no parsed deps here).
    Returns (deps, record): record carries the
    file, bytes read, truncation and any error."""
    record = {"package": pkg, "file": found_file,
              "bytes_read": 0, "truncated": False,
              "dependencies": [], "error": None}
    deps = []
    if not found_file:
        record["error"] = "no found_file to parse"
        return deps, record
    if str(found_file).lower().endswith(".cps"):
        record["error"] = ("cps form: not a .cmake "
                           "config, not parsed")
        return deps, record
    try:
        with open(found_file, "rb") as fh:
            raw = fh.read(CONFIG_READ_MAX_BYTES + 1)
    except Exception as e:
        record["error"] = "read failed: %r" % (e,)
        return deps, record
    record["bytes_read"] = min(len(raw),
                               CONFIG_READ_MAX_BYTES)
    if len(raw) > CONFIG_READ_MAX_BYTES:
        record["truncated"] = True
        raw = raw[:CONFIG_READ_MAX_BYTES]
    text = raw.decode("utf-8", "replace")
    seen = set()
    pattern = (r"(?:find_dependency|find_package)"
               r"\s*\(\s*([A-Za-z0-9_]"
               r"[A-Za-z0-9_.\-]*)")
    for m in re.finditer(pattern, text):
        name = m.group(1)
        low = name.lower()
        if low == str(pkg).lower() or low in seen:
            continue
        seen.add(low)
        deps.append(name)
    record["dependencies"] = deps
    return deps, record


def _locate_packages_core(candidates,
                          packages=None):
    """Bounded multi-package locator over an
    explicit candidate-root list (each a dict
    with root/origin, as hip_cmake_candidates
    returns). For each root, in order: fixed
    relative dirs per pending package, then ONE
    capped sweep. Returns an info dict with
    per-package found/form/file/pkg_dir/sdk_root
    plus the union prefix list, the missing list
    and all_found. pkg_dir is None for CPS-only
    finds (no _DIR is invented for .cps). This is
    the core locator; locate_cmake_packages wraps
    it with the dependency-closure pass."""
    pkgs = list(packages or
                GGML_HIP_REQUIRED_PACKAGES)
    entries = {}
    for pkg in pkgs:
        entries[pkg] = {
            "package": pkg, "found": False,
            "found_form": None, "found_file": None,
            "pkg_dir": None, "sdk_root": None,
            "cmake_prefix_path": None,
            "rel_dirs_checked": [str(d) for d in
                                 pkg_rel_dirs(pkg)],
            "filenames_checked":
                pkg_all_filenames(pkg),
            "searched": [], "sweeps": []}
    log("  multi-package locator: %d package(s) "
        "over %d candidate root(s)"
        % (len(pkgs), len(candidates)))
    for cand in candidates:
        pending = [pk for pk in pkgs
                   if not entries[pk]["found"]]
        if not pending:
            break
        root = Path(cand["root"])
        for pkg in list(pending):
            entry = entries[pkg]
            for rel in pkg_rel_dirs(pkg):
                check_dir = root / rel
                for fname in pkg_all_filenames(pkg):
                    fpath = check_dir / fname
                    present = fpath.is_file()
                    entry["searched"].append(
                        {"root": cand["root"],
                         "origin": cand["origin"],
                         "dir": str(check_dir),
                         "file": str(fpath),
                         "present": bool(present)})
                    if present:
                        form = ("cps" if fname
                                == pkg + ".cps"
                                else "cmake")
                        _record_pkg_hit(entry, cand,
                                        fpath, form)
                        break
                if entry["found"]:
                    break
        pending = [pk for pk in pkgs
                   if not entries[pk]["found"]]
        if not pending:
            break
        hits, record = _sweep_root_multi(root, cand,
                                         pending)
        for pkg in pending:
            entries[pkg]["sweeps"].append(record)
        for pkg, (hit, form) in hits.items():
            _record_pkg_hit(entries[pkg], cand,
                            hit, form)
    prefixes = []
    seen = set()
    for pkg in pkgs:
        root = entries[pkg]["sdk_root"]
        if root and root.lower() not in seen:
            seen.add(root.lower())
            prefixes.append(root)
    missing = [pk for pk in pkgs
               if not entries[pk]["found"]]
    info = {"packages": entries,
            "required_packages": pkgs,
            "candidate_roots": candidates,
            "all_found": not missing,
            "missing": missing,
            "prefixes": prefixes,
            "cmake_prefix_path":
                ";".join(prefixes) if prefixes
                else None,
            "sweep": {"max_depth":
                      HIP_SWEEP_MAX_DEPTH,
                      "max_entries_per_root":
                      HIP_SWEEP_MAX_ENTRIES}}
    log("  multi-package locator: found=%s "
        "missing=%s prefixes=%s"
        % ([pk for pk in pkgs
            if entries[pk]["found"]], missing,
           prefixes))
    return info


def locate_cmake_packages(candidates,
                          packages=None):
    """Core locator + dependency closure
    (attempt 9). Locates the direct packages,
    then iterates to closure: each located
    package's .cmake config is parsed (bounded)
    for find_dependency / find_package names;
    each new dependency is located with the SAME
    core locator over the SAME candidate roots
    and merged in exactly like a direct package.
    Bounds: depth DEP_CLOSURE_MAX_DEPTH, total
    packages DEP_CLOSURE_MAX_PACKAGES; every step
    is recorded in info["closure_steps"]. An
    unlocatable dependency is recorded in
    info["missing_dependencies"] (package +
    required_by), added to info["missing"], and
    makes all_found False, so stage 2 fails
    closed BEFORE configure naming it and its
    requirer. The same fail-closed rule covers
    every incomplete closure: a dependency blocked
    by the package cap is registered as a
    not-found entry in all_packages (so it too is
    named in missing and missing_dependencies);
    depth-limit frontier (depth == max depth)
    packages have their configs parsed but their
    dependencies are NOT located beyond the
    limit -- each such deeper dependency is
    registered as a not-found entry and named in
    missing_dependencies; and any config whose
    bounded read was truncated aggregates into
    info["closure_truncated"], because its
    dependency set is then unknown. Formally,
    all_found is True ONLY when missing,
    missing_dependencies and closure_truncated
    are all empty/False. Each entry gains required_by/via
    ('direct: ggml-hip CMakeLists' for direct
    packages) and cmake_dir_arg (the -D<name>_DIR
    string for cmake-form finds, else None --
    CPS-only is prefix-only, no invented _DIR).
    info["cmake_package_deps"] mirrors the full
    ordered package set for RESULT_JSON."""
    direct = list(packages or
                  GGML_HIP_REQUIRED_PACKAGES)
    info = _locate_packages_core(candidates, direct)
    entries = info["packages"]
    all_packages = list(direct)
    for pkg in direct:
        entries[pkg]["required_by"] = \
            "direct: ggml-hip CMakeLists"
        entries[pkg]["via"] = \
            "direct: ggml-hip CMakeLists"
        entries[pkg]["closure_depth"] = 0
    closure_steps = []
    missing_deps = []
    truncated = False
    parsed = set()

    def _add_missing_dep(dep, requirer, reason):
        # Dedupe by (package, required_by): the
        # same limit-dropped dependency can be
        # required by two frontier packages in one
        # iteration and must be recorded once.
        for d in missing_deps:
            if d["package"].lower() == dep.lower() \
                    and str(d["required_by"]).lower() \
                    == str(requirer).lower():
                return
        missing_deps.append(
            {"package": dep, "required_by": requirer,
             "reason": reason})

    def _register_not_found(dep, requirer, dep_depth,
                            reason):
        # Register a dependency that will NOT be
        # located (package cap or depth limit) as a
        # not-found package, so it enters
        # all_packages / missing / cmake_package_deps
        # and the stage 2 verdict names it and its
        # requirer, instead of vanishing while
        # all_found stayed True.
        _add_missing_dep(dep, requirer, reason)
        if any(dep.lower() == pk2.lower()
               for pk2 in all_packages):
            return
        entries[dep] = {
            "package": dep, "found": False,
            "found_form": None, "found_file": None,
            "pkg_dir": None, "sdk_root": None,
            "cmake_prefix_path": None,
            "rel_dirs_checked": [str(d) for d in
                                 pkg_rel_dirs(dep)],
            "filenames_checked":
                pkg_all_filenames(dep),
            "searched": [], "sweeps": [],
            "required_by": requirer, "via": requirer,
            "closure_depth": dep_depth}
        all_packages.append(dep)
    frontier = [pk for pk in direct
                if entries[pk]["found"]]
    depth = 1
    while frontier and depth <= DEP_CLOSURE_MAX_DEPTH:
        to_locate = []
        requirer_of = {}
        for pkg in frontier:
            if pkg.lower() in parsed:
                continue
            parsed.add(pkg.lower())
            deps, rec = parse_config_dependencies(
                entries[pkg].get("found_file"), pkg)
            closure_steps.append(
                {"step": "parse", "package": pkg,
                 "depth": depth - 1, "record": rec})
            if rec.get("truncated"):
                # Aggregate per-file parse truncation
                # into the top-level flag: a config
                # cut off at the read cap may hide
                # find_dependency calls past the cap,
                # so its dependency set is unknown
                # and the closure is incomplete.
                truncated = True
                closure_steps.append(
                    {"step": "parse-truncated",
                     "package": pkg,
                     "depth": depth - 1,
                     "limit": CONFIG_READ_MAX_BYTES})
            for dep in deps:
                closure_steps.append(
                    {"step": "requires",
                     "package": dep,
                     "required_by": pkg,
                     "depth": depth})
                if any(dep.lower() == pk2.lower()
                       for pk2 in all_packages):
                    continue
                if dep.lower() in [t.lower()
                                   for t in to_locate]:
                    continue
                if len(all_packages) + len(to_locate) \
                        >= DEP_CLOSURE_MAX_PACKAGES:
                    truncated = True
                    closure_steps.append(
                        {"step": "closure-limit",
                         "package": dep,
                         "required_by": pkg,
                         "depth": depth,
                         "limit":
                             DEP_CLOSURE_MAX_PACKAGES})
                    _register_not_found(
                        dep, pkg, depth,
                        "closure package limit reached")
                    continue
                to_locate.append(dep)
                requirer_of[dep.lower()] = pkg
        if not to_locate:
            break
        dep_info = _locate_packages_core(candidates,
                                         to_locate)
        next_frontier = []
        for dep in to_locate:
            entry = dep_info["packages"][dep]
            entry["required_by"] = \
                requirer_of[dep.lower()]
            entry["via"] = requirer_of[dep.lower()]
            entry["closure_depth"] = depth
            entries[dep] = entry
            all_packages.append(dep)
            closure_steps.append(
                {"step": "locate", "package": dep,
                 "required_by":
                     requirer_of[dep.lower()],
                 "depth": depth,
                 "found": entry["found"],
                 "found_file": entry["found_file"],
                 "found_form": entry["found_form"]})
            if entry["found"]:
                next_frontier.append(dep)
            else:
                _add_missing_dep(
                    dep, requirer_of[dep.lower()],
                    "dependency config not located")
                log("  dependency closure: MISSING "
                    "dependency %s required by %s; "
                    "stage 2 will fail closed before "
                    "configure" % (dep,
                                   requirer_of[
                                       dep.lower()]))
        frontier = next_frontier
        depth += 1
    if frontier and depth > DEP_CLOSURE_MAX_DEPTH:
        # Depth-limit frontier: these packages were
        # located at the maximum depth but the loop
        # never parsed their configs, so their
        # dependencies were silently undiscovered.
        # Parse them now (parse-but-do-not-locate
        # beyond the depth limit): every deeper
        # dependency they name is registered as a
        # not-found entry in missing_dependencies,
        # so stage 2 fails closed naming it and its
        # requirer. A frontier package that names
        # no new dependency completes the closure
        # honestly (no truncation is claimed for it).
        for pkg in frontier:
            if pkg.lower() in parsed:
                continue
            parsed.add(pkg.lower())
            deps, rec = parse_config_dependencies(
                entries[pkg].get("found_file"), pkg)
            closure_steps.append(
                {"step": "parse", "package": pkg,
                 "depth": depth - 1, "record": rec})
            if rec.get("truncated"):
                truncated = True
                closure_steps.append(
                    {"step": "parse-truncated",
                     "package": pkg,
                     "depth": depth - 1,
                     "limit": CONFIG_READ_MAX_BYTES})
            for dep in deps:
                closure_steps.append(
                    {"step": "requires",
                     "package": dep,
                     "required_by": pkg,
                     "depth": depth})
                known = next(
                    (pk2 for pk2 in all_packages
                     if dep.lower() == pk2.lower()),
                    None)
                if known is not None:
                    if not entries[known]["found"]:
                        _add_missing_dep(
                            dep, pkg,
                            "dependency beyond "
                            "closure depth limit, "
                            "not located")
                    continue
                truncated = True
                closure_steps.append(
                    {"step": "closure-limit",
                     "package": dep,
                     "required_by": pkg,
                     "depth": depth,
                     "limit": "max depth %d"
                              % DEP_CLOSURE_MAX_DEPTH})
                _register_not_found(
                    dep, pkg, depth,
                    "dependency beyond closure "
                    "depth limit, not located")
                log("  dependency closure: BEYOND "
                    "DEPTH LIMIT dependency %s "
                    "required by %s; stage 2 will "
                    "fail closed before configure"
                    % (dep, pkg))
    # Recompute union prefixes / missing over the
    # FULL set (direct + dependencies), stable
    # order, and annotate the _DIR each package
    # will pass (cmake form only).
    prefixes = []
    seen = set()
    for pkg in all_packages:
        entry = entries[pkg]
        if entry["found"] \
                and entry["found_form"] == "cmake" \
                and entry.get("pkg_dir"):
            entry["cmake_dir_arg"] = cmake_define_arg(
                "%s_DIR" % pkg, entry["pkg_dir"])
        else:
            entry["cmake_dir_arg"] = None
        root = entry.get("sdk_root")
        if entry["found"] and root \
                and root.lower() not in seen:
            seen.add(root.lower())
            prefixes.append(root)
    missing = [pk for pk in all_packages
               if not entries[pk]["found"]]
    info["all_packages"] = all_packages
    info["prefixes"] = prefixes
    info["cmake_prefix_path"] = \
        ";".join(prefixes) if prefixes else None
    info["missing"] = missing
    # Fail closed on ANY incomplete closure: a
    # located-missing package, a named missing
    # dependency (unlocatable, cap-blocked or
    # beyond the depth limit), or a truncated
    # closure (cap/depth limit hit, or a config
    # truncated at the read cap whose dependency
    # set is unknown).
    info["all_found"] = (not missing
                         and not missing_deps
                         and not truncated)
    info["closure_steps"] = closure_steps
    info["missing_dependencies"] = missing_deps
    info["closure_truncated"] = truncated
    info["closure_limits"] = {
        "max_depth": DEP_CLOSURE_MAX_DEPTH,
        "max_packages": DEP_CLOSURE_MAX_PACKAGES,
        "config_read_max_bytes":
            CONFIG_READ_MAX_BYTES}
    info["cmake_package_deps"] = [
        {"name": pk,
         "required_by": entries[pk].get(
             "required_by"),
         "via": entries[pk].get("via"),
         "closure_depth": entries[pk].get(
             "closure_depth"),
         "found": entries[pk]["found"],
         "found_form": entries[pk].get(
             "found_form"),
         "found_file": entries[pk].get(
             "found_file"),
         "pkg_dir": entries[pk].get("pkg_dir"),
         "sdk_root": entries[pk].get("sdk_root"),
         "dir_arg": entries[pk].get(
             "cmake_dir_arg"),
         "prefix_only": bool(
             entries[pk]["found"]
             and entries[pk].get("found_form")
             == "cps")}
        for pk in all_packages]
    log("  dependency closure: packages=%s "
        "missing=%s missing_deps=%s prefixes=%s"
        % (all_packages, missing, missing_deps,
           prefixes))
    return info


def locate_all_packages(hipcc_path,
                        hipcc_version_text,
                        extra_roots=None):
    """hip_cmake_candidates + locate_cmake_packages.
    Returns (info, hip_entry): hip_entry is the
    'hip' package entry (back-compat for the
    stage 2b/2c flow and res["hip_cmake"])."""
    candidates, _inst, _notes = \
        hip_cmake_candidates(hipcc_path,
                             hipcc_version_text,
                             extra_roots=extra_roots)
    info = locate_cmake_packages(candidates)
    info["candidate_notes"] = _notes
    info["installed_dir"] = _inst
    return info, info["packages"]["hip"]


def package_configure_args(info):
    """CMake args for a locate_cmake_packages
    result: -D<pkg>_DIR per cmake-form package
    (CPS-only contributes NO _DIR) plus ONE
    -DCMAKE_PREFIX_PATH with the union of found
    sdk roots (';'-joined, stable order)."""
    args = []
    for pkg in info.get("all_packages") \
            or info["required_packages"]:
        entry = info["packages"][pkg]
        if entry["found"] \
                and entry["found_form"] == "cmake":
            args.append(cmake_define_arg(
                "%s_DIR" % pkg, entry["pkg_dir"]))
    if info.get("cmake_prefix_path"):
        args.append(cmake_define_arg(
            "CMAKE_PREFIX_PATH",
            info["cmake_prefix_path"]))
    return args


def synthetic_package_locator_test():
    """Offline synthetic test (temp dirs only;
    never called during a build). Proves:
    (1) all packages found -> union prefix +
        per-package _DIR args;
    (2) one missing package -> all_found False
        and missing names it;
    (3) a CPS-only package contributes its
        prefix but NO _DIR arg;
    (4) dependency closure finds a transitive dep
        two levels deep (hipblas ->
        hipblas-common -> deep-transitive),
        modelled on the real _rocm_sdk_devel
        lib/cmake/<pkg>/ layout, with _DIR +
        union prefix for both levels and
        required_by recorded;
    (5) a missing transitive dep fails closed,
        naming the dep and its requirer;
    (6) a CPS-only transitive dep gets its
        prefix but NO invented _DIR;
    (7) a package-cap-blocked dependency fails
        closed, named in missing and
        missing_dependencies with its requirer;
    (8) a depth-limit frontier dependency is
        named in missing_dependencies (and
        missing) with its requirer and fails
        closed;
    (9) an oversized config (>256 KiB) has its
        parse truncation aggregated into
        closure_truncated and fails closed.
    Returns (ok, details)."""
    import tempfile
    details = {}
    ok = True
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        devel = base / "devel"
        libs = base / "libraries"
        for pkg, root, fname in [
                ("hip", devel, "hip-config.cmake"),
                ("hipblas", libs,
                 "hipblasConfig.cmake"),
                ("rocblas", libs,
                 "rocblasConfig.cmake")]:
            d = root / "lib" / "cmake" / pkg
            d.mkdir(parents=True, exist_ok=True)
            (d / fname).write_text("# fake\n")
        cands = [{"root": str(devel),
                  "origin": "synthetic"},
                 {"root": str(libs),
                  "origin": "synthetic"}]
        info = locate_cmake_packages(cands)
        args = package_configure_args(info)
        details["all_found"] = info["all_found"]
        details["prefixes"] = info["prefixes"]
        details["args"] = args
        if not info["all_found"]:
            ok = False
        if set(info["prefixes"]) != {str(devel),
                                     str(libs)}:
            ok = False
        for pkg in GGML_HIP_REQUIRED_PACKAGES:
            want = "-D%s_DIR=" % pkg
            if not any(a.startswith(want)
                       for a in args):
                ok = False
        # (2) missing package fails closed by name
        (libs / "lib" / "cmake" / "rocblas"
         / "rocblasConfig.cmake").unlink()
        info2 = locate_cmake_packages(cands)
        details["missing"] = info2["missing"]
        if info2["all_found"] \
                or info2["missing"] != ["rocblas"]:
            ok = False
        # (3) CPS-only: prefix only, no _DIR
        d = libs / "lib" / "cmake" / "rocblas"
        (d / "rocblas.cps").write_text("{}\n")
        info3 = locate_cmake_packages(cands)
        args3 = package_configure_args(info3)
        details["cps_found"] = \
            info3["packages"]["rocblas"]["found"]
        details["cps_args"] = args3
        if not info3["all_found"]:
            ok = False
        if any(a.startswith("-Drocblas_DIR=")
               for a in args3):
            ok = False
        if str(libs) not in info3["prefixes"]:
            ok = False
    # (4)-(6) dependency closure, modelled on the
    # real layout: every config under one devel
    # root at lib/cmake/<pkg>/<pkg>-config.cmake.
    def _mk_pkg(root, pkg, body):
        d = root / "lib" / "cmake" / pkg
        d.mkdir(parents=True, exist_ok=True)
        (d / (pkg + "-config.cmake")).write_text(
            body)
        return d
    with tempfile.TemporaryDirectory() as td:
        devel = Path(td) / "_rocm_sdk_devel"
        _mk_pkg(devel, "hip", "# fake\n")
        _mk_pkg(devel, "hipblas",
                "include(CMakeFindDependencyMacro)\n"
                "find_dependency(hipblas-common)\n")
        _mk_pkg(devel, "rocblas", "# fake\n")
        _mk_pkg(devel, "hipblas-common",
                "find_dependency(deep-transitive)\n")
        _mk_pkg(devel, "deep-transitive", "# fake\n")
        cands = [{"root": str(devel),
                  "origin": "synthetic-closure"}]
        info = locate_cmake_packages(cands)
        args = package_configure_args(info)
        details["closure_all"] = info["all_packages"]
        details["closure_args"] = args
        details["closure_deps"] = \
            info["cmake_package_deps"]
        if not info["all_found"]:
            ok = False
        for dep in ("hipblas-common",
                    "deep-transitive"):
            if dep not in info["all_packages"]:
                ok = False
            if not any(a.startswith("-D%s_DIR=" % dep)
                       for a in args):
                ok = False
        by_name = {d["name"]: d
                   for d in info["cmake_package_deps"]}
        if by_name.get("hipblas-common", {}).get(
                "required_by") != "hipblas":
            ok = False
        if by_name.get("deep-transitive", {}).get(
                "required_by") != "hipblas-common":
            ok = False
        if by_name.get("hip", {}).get(
                "required_by") != \
                "direct: ggml-hip CMakeLists":
            ok = False
        if str(devel) not in info["prefixes"]:
            ok = False
        # (5) missing transitive dep fails closed
        (devel / "lib" / "cmake" / "deep-transitive"
         / "deep-transitive-config.cmake").unlink()
        info5 = locate_cmake_packages(cands)
        details["closure_missing"] = \
            info5["missing"]
        details["closure_missing_deps"] = \
            info5["missing_dependencies"]
        if info5["all_found"]:
            ok = False
        if "deep-transitive" not in \
                info5["missing"]:
            ok = False
        if not any(d["package"] == "deep-transitive"
                   and d["required_by"]
                   == "hipblas-common"
                   for d in
                   info5["missing_dependencies"]):
            ok = False
    with tempfile.TemporaryDirectory() as td:
        devel = Path(td) / "_rocm_sdk_devel"
        _mk_pkg(devel, "hip", "# fake\n")
        _mk_pkg(devel, "hipblas",
                "find_dependency(cps-transitive)\n")
        _mk_pkg(devel, "rocblas", "# fake\n")
        d = devel / "lib" / "cmake" / "cps-transitive"
        d.mkdir(parents=True, exist_ok=True)
        (d / "cps-transitive.cps").write_text("{}\n")
        cands = [{"root": str(devel),
                  "origin": "synthetic-closure-cps"}]
        info6 = locate_cmake_packages(cands)
        args6 = package_configure_args(info6)
        details["cps_dep_found"] = \
            info6["packages"].get(
                "cps-transitive", {}).get("found")
        details["cps_dep_args"] = args6
        if not info6["all_found"]:
            ok = False
        if any(a.startswith("-Dcps-transitive_DIR=")
               for a in args6):
            ok = False
        if str(devel) not in info6["prefixes"]:
            ok = False
        by_name = {d["name"]: d
                   for d in info6["cmake_package_deps"]}
        if not by_name.get("cps-transitive", {}).get(
                "prefix_only"):
            ok = False
    # (7) package-cap-blocked dep fails closed,
    # named with its requirer. hip names 20 deps;
    # the 16-package cap admits the direct 3 plus
    # the first 13, so capdep14..capdep20 are
    # cap-blocked even though their configs exist.
    with tempfile.TemporaryDirectory() as td:
        devel = Path(td) / "_rocm_sdk_devel"
        cap_deps = ["capdep%02d" % i
                    for i in range(1, 21)]
        hip_body = "".join(
            "find_dependency(%s)\n" % d
            for d in cap_deps)
        _mk_pkg(devel, "hip", hip_body)
        _mk_pkg(devel, "hipblas", "# fake\n")
        _mk_pkg(devel, "rocblas", "# fake\n")
        for d in cap_deps:
            _mk_pkg(devel, d, "# fake\n")
        cands = [{"root": str(devel),
                  "origin": "synthetic-cap"}]
        info7 = locate_cmake_packages(cands)
        details["cap_all_found"] = info7["all_found"]
        details["cap_missing"] = info7["missing"]
        details["cap_missing_deps"] = \
            info7["missing_dependencies"]
        details["cap_truncated"] = \
            info7["closure_truncated"]
        if info7["all_found"]:
            ok = False
        if not info7["closure_truncated"]:
            ok = False
        for blocked in cap_deps[13:]:
            if blocked not in info7["missing"]:
                ok = False
            if not any(
                    d["package"] == blocked
                    and d["required_by"] == "hip"
                    for d in
                    info7["missing_dependencies"]):
                ok = False
        # Dedupe: no (package, required_by) pair
        # may appear twice in missing_dependencies.
        pairs = [(d["package"], d["required_by"])
                 for d in
                 info7["missing_dependencies"]]
        if len(pairs) != len(set(pairs)):
            ok = False
    # (8) depth-limit frontier dep is named and
    # fails closed: hip -> depth-a (depth 1) ->
    # depth-b (depth 2) -> depth-c (depth 3,
    # frontier) -> depth-d (beyond the limit;
    # its config exists but is never located).
    with tempfile.TemporaryDirectory() as td:
        devel = Path(td) / "_rocm_sdk_devel"
        _mk_pkg(devel, "hip",
                "find_dependency(depth-a)\n")
        _mk_pkg(devel, "hipblas", "# fake\n")
        _mk_pkg(devel, "rocblas", "# fake\n")
        _mk_pkg(devel, "depth-a",
                "find_dependency(depth-b)\n")
        _mk_pkg(devel, "depth-b",
                "find_dependency(depth-c)\n")
        _mk_pkg(devel, "depth-c",
                "find_dependency(depth-d)\n")
        _mk_pkg(devel, "depth-d", "# fake\n")
        cands = [{"root": str(devel),
                  "origin": "synthetic-depth"}]
        info8 = locate_cmake_packages(cands)
        details["depth_all_found"] = \
            info8["all_found"]
        details["depth_missing"] = info8["missing"]
        details["depth_missing_deps"] = \
            info8["missing_dependencies"]
        details["depth_truncated"] = \
            info8["closure_truncated"]
        if info8["all_found"]:
            ok = False
        if not info8["closure_truncated"]:
            ok = False
        if "depth-d" not in info8["missing"]:
            ok = False
        if not any(d["package"] == "depth-d"
                   and d["required_by"] == "depth-c"
                   for d in
                   info8["missing_dependencies"]):
            ok = False
        if info8["packages"].get(
                "depth-d", {}).get("found"):
            ok = False
    # (9) oversized config: hipblas's config is
    # padded past the 256 KiB read cap, with a
    # find_dependency past the cap that the
    # bounded read can never see. The per-file
    # truncation must aggregate into
    # closure_truncated and fail closed (the
    # dependency set of a truncated config is
    # unknown), even though every located
    # package was found.
    with tempfile.TemporaryDirectory() as td:
        devel = Path(td) / "_rocm_sdk_devel"
        _mk_pkg(devel, "hip", "# fake\n")
        big_body = ("# " + "x" * (300 * 1024)
                    + "\nfind_dependency("
                    "hidden-dep)\n")
        _mk_pkg(devel, "hipblas", big_body)
        _mk_pkg(devel, "rocblas", "# fake\n")
        _mk_pkg(devel, "hidden-dep", "# fake\n")
        cands = [{"root": str(devel),
                  "origin": "synthetic-truncated"}]
        info9 = locate_cmake_packages(cands)
        details["trunc_all_found"] = \
            info9["all_found"]
        details["trunc_closure_truncated"] = \
            info9["closure_truncated"]
        details["trunc_missing"] = info9["missing"]
        parse_recs = [s["record"] for s in
                      info9["closure_steps"]
                      if s.get("step") == "parse"
                      and s.get("package")
                      == "hipblas"]
        details["trunc_parse_record"] = bool(
            parse_recs and parse_recs[0].get(
                "truncated"))
        if info9["all_found"]:
            ok = False
        if not info9["closure_truncated"]:
            ok = False
        if not details["trunc_parse_record"]:
            ok = False
        if "hidden-dep" in info9["all_packages"]:
            ok = False
    details["ok"] = ok
    log("  synthetic_package_locator_test: %s %s"
        % ("PASS" if ok else "FAIL", details))
    return ok, details


# Minimum soft-deadline budget (s) that must
# remain before stage 2b (the read-only ROCm SDK
# package inventory) may start; the stage itself
# is seconds of single-level listings, so this
# bound is never the reason it is skipped in
# practice -- it exists so the stage can never
# eat time reserved for RESULT_JSON emission.
SDK_INVENTORY_MIN_REMAINING_S = 900


def _dist_info_name_version(dist_info_dir):
    """Read (name, version) from one .dist-info
    directory's METADATA file: the first Name: and
    Version: header lines, read bounded (at most
    64 KiB, first 200 lines). Read-only. Returns
    (name, version, error): name/version are None
    when unreadable, with error saying why."""
    meta = Path(dist_info_dir) / "METADATA"
    try:
        with open(str(meta), "r", encoding="utf-8",
                  errors="replace") as fh:
            head = fh.read(65536)
    except Exception as e:
        return None, None, "METADATA unreadable: %r" % (e,)
    name = None
    version = None
    for ln in head.splitlines()[:200]:
        low = ln.lower()
        if name is None and low.startswith("name:"):
            name = ln.split(":", 1)[1].strip()
        elif version is None \
                and low.startswith("version:"):
            version = ln.split(":", 1)[1].strip()
        if name is not None and version is not None:
            break
    if name is None and version is None:
        return None, None, "no Name/Version in METADATA head"
    return name, version, None


def inventory_rocm_sdk_packages(hipcc_path):
    """Stage 2b: READ-ONLY inventory of the ROCm
    SDK pip packages actually installed, run only
    when the stage 2 HIP-config locator found
    nothing (see the Stage 2b header note for the
    research and why no install is attempted).
    Site-packages roots inventoried, each with a
    single-level listing capped at 512 entries:
      (a) the Python312 site-packages -- the
          Python root derived from the hipcc path
          (<Python312>/Scripts/hipcc) plus the
          default per-user Python312 install under
          the current user's home (the same roots
          hip_cmake_candidates derives);
      (b) each project venv's site-packages
          (CANDIDATE_VENVS).
    Per root, records: every top-level directory
    whose name starts with _rocm_sdk (an installed
    SDK tree), and every rocm* distribution's
    name + version from its .dist-info METADATA.
    Nothing is installed, downloaded, written, or
    modified. Returns the inventory dict (it
    lands in RESULT_JSON as
    res["rocm_sdk_inventory"]), whose
    'conclusion' states whether the
    config-providing package (rocm-sdk-devel,
    tree _rocm_sdk_devel) is present anywhere
    inventoried."""
    python_roots = []
    if hipcc_path:
        hipcc_p = PureWindowsPath(hipcc_path)
        if hipcc_p.parent.name.lower() == "scripts":
            python_roots.append(
                str(hipcc_p.parent.parent))
    default_py = str(
        PureWindowsPath(str(Path.home()))
        / "AppData" / "Local" / "Programs"
        / "Python" / "Python312")
    if all(r.lower() != default_py.lower()
           for r in python_roots):
        python_roots.append(default_py)
    sites = []
    for py_root in python_roots:
        sites.append({
            "site_packages": str(
                PureWindowsPath(py_root) / "Lib"
                / "site-packages"),
            "origin": "python312"})
    for venv in CANDIDATE_VENVS:
        sites.append({
            "site_packages": str(
                venv / "Lib" / "site-packages"),
            "origin": "project-venv:" + str(venv)})
    inv = {"sites": [], "devel_tree_present": False,
           "devel_dist_present": False,
           "conclusion": None}
    for site in sites:
        rec = {"site_packages": site["site_packages"],
               "origin": site["origin"],
               "exists": False, "sdk_trees": [],
               "distributions": [], "error": None}
        sp = Path(site["site_packages"])
        try:
            exists = sp.is_dir()
        except Exception as e:
            rec["error"] = "is_dir check failed: %r" % (e,)
            inv["sites"].append(rec)
            continue
        rec["exists"] = bool(exists)
        if not exists:
            rec["error"] = "site-packages not present"
            inv["sites"].append(rec)
            continue
        try:
            entries = sorted(sp.iterdir(),
                             key=lambda e: e.name)
        except Exception as e:
            rec["error"] = ("single-level listing "
                            "failed: %r" % (e,))
            inv["sites"].append(rec)
            continue
        for entry in entries[:512]:
            try:
                if not entry.is_dir():
                    continue
            except Exception:
                continue
            lname = entry.name.lower()
            if lname.startswith("_rocm_sdk"):
                rec["sdk_trees"].append(entry.name)
                if lname == "_rocm_sdk_devel":
                    inv["devel_tree_present"] = True
            elif lname.startswith("rocm") \
                    and lname.endswith(".dist-info"):
                name, version, err = \
                    _dist_info_name_version(entry)
                rec["distributions"].append(
                    {"dist_info": entry.name,
                     "name": name, "version": version,
                     "error": err})
                norm = (name or "").lower().replace(
                    "_", "-")
                if norm == "rocm-sdk-devel":
                    inv["devel_dist_present"] = True
        inv["sites"].append(rec)
        log("  sdk inventory [%s] %s: exists=%s "
            "trees=%s dists=%s"
            % (rec["origin"], rec["site_packages"],
               rec["exists"],
               rec["sdk_trees"] or "none",
               [(d["name"], d["version"])
                for d in rec["distributions"]]
               or "none"))
    if inv["devel_tree_present"] \
            or inv["devel_dist_present"]:
        inv["conclusion"] = (
            "rocm-sdk-devel IS present in at least "
            "one inventoried site-packages (tree "
            "present=%s, distribution present=%s) "
            "yet the stage 2 locator found no HIP "
            "CMake config -- the devel tree there "
            "is uninitialized (its .devel_links "
            "payload was never expanded by rocm-sdk "
            "init) or its config lives outside the "
            "locator's searched locations; either "
            "way stage 2 fails closed this run and "
            "this inventory is the lead for the "
            "next fix"
            % (inv["devel_tree_present"],
               inv["devel_dist_present"]))
    else:
        inv["conclusion"] = (
            "the config-providing package "
            "rocm-sdk-devel (tree _rocm_sdk_devel) "
            "is ABSENT from every inventoried "
            "site-packages: only the trees and "
            "distributions recorded above are "
            "installed, and none of them ships "
            "lib/cmake/hip/hipConfig.cmake -- this "
            "absence, not a locator miss, is the "
            "documented wall for the HIP build")
    log("  sdk inventory conclusion: %s"
        % inv["conclusion"])
    return inv


# Stage 2c bounds: the rocm-sdk init child may
# run at most ROCM_INIT_TIMEOUT_S, and the stage
# may start only when at least
# ROCM_INIT_MIN_REMAINING_S remain under the soft
# deadline (the init timeout plus a full
# configure timeout plus margin), so a successful
# init can still be followed by the configure it
# exists to unblock. Both are counted inside the
# existing 6000 s soft deadline; nothing about
# the deadline arithmetic changes.
ROCM_INIT_TIMEOUT_S = 600
ROCM_INIT_MIN_REMAINING_S = 1800


def _devel_dist_version(site_rec):
    """The rocm-sdk-devel version recorded in one
    inventory site record's distributions, or
    None. The name match is
    normalization-insensitive (rocm_sdk_devel
    counts as rocm-sdk-devel)."""
    for dist in site_rec.get("distributions") or []:
        norm = (dist.get("name") or "").lower() \
            .replace("_", "-")
        if norm == "rocm-sdk-devel":
            return dist.get("version")
    return None


def choose_rocm_init_env(inv):
    """Stage 2c environment selection, BY RULE
    from the stage 2b inventory (no hardcoded
    environment, no version guessing): the unique
    inventoried site-packages that has BOTH the
    _rocm_sdk_devel tree present AND the
    rocm-sdk-devel distribution installed -- the
    only kind of environment in which `rocm-sdk
    init` has link records to expand (see the
    Stage 2c header note; an environment with the
    distribution but no tree, like Python312, has
    no .devel_links payload anywhere for init to
    materialize from). Returns (chosen, reason):
    chosen is None, with reason saying why, when
    there is not exactly one match. chosen
    carries the site-packages path, the
    environment root (two levels up from
    <root>/Lib/site-packages), the devel root,
    and the recorded distribution versions."""
    matches = []
    for site in (inv or {}).get("sites") or []:
        trees = [t.lower() for t in
                 site.get("sdk_trees") or []]
        version = _devel_dist_version(site)
        if "_rocm_sdk_devel" in trees \
                and version is not None:
            matches.append((site, version))
    if len(matches) != 1:
        return None, (
            "expected exactly one inventoried "
            "site-packages with both the "
            "_rocm_sdk_devel tree and the "
            "rocm-sdk-devel distribution; found %d"
            % len(matches))
    site, version = matches[0]
    sp = PureWindowsPath(site["site_packages"])
    env_root = sp.parent.parent
    chosen = {
        "origin": site.get("origin"),
        "site_packages": site["site_packages"],
        "env_root": str(env_root),
        "devel_root": str(sp / "_rocm_sdk_devel"),
        "sdk_trees": list(site.get("sdk_trees")
                          or []),
        "rocm_sdk_devel_version": version,
        "distributions": [
            {"name": d.get("name"),
             "version": d.get("version")}
            for d in site.get("distributions")
            or []],
    }
    return chosen, None


def attempt_rocm_sdk_init(inv):
    """Stage 2c: run `rocm-sdk init` in the ONE
    inventoried environment that can support it
    (see choose_rocm_init_env and the Stage 2c
    header note), then verify a consistent HIP
    compiler from that same environment. The
    init child runs via run_capture (argv-form,
    DEVNULL stdin, ROCM_INIT_TIMEOUT_S bound);
    the caller gates the stage on the soft
    deadline. Returns (info, hipcc_path,
    hipcc_version_text): info lands in
    RESULT_JSON as res["rocm_sdk_init"];
    hipcc_path / hipcc_version_text describe the
    chosen environment's verified hipcc and are
    both None unless init ran rc=0 AND such a
    hipcc was verified -- a caller must not
    configure any other hipcc against this
    environment's SDK prefix."""
    info = {"attempted": False, "reason": None,
            "chosen_env": None,
            "rocm_sdk_exe": None, "argv": None,
            "rc": None, "output_tail": None,
            "devel_root_after": None,
            "hipcc_switch": None}
    chosen, why_not = choose_rocm_init_env(inv)
    info["chosen_env"] = chosen
    if chosen is None:
        info["reason"] = why_not
        log("  stage 2c: no init attempt: %s"
            % why_not)
        return info, None, None
    log("  stage 2c: chosen SDK environment: %s "
        "(site-packages %s; rocm-sdk-devel %s)"
        % (chosen["env_root"],
           chosen["site_packages"],
           chosen["rocm_sdk_devel_version"]))
    exe = Path(chosen["env_root"]) / "Scripts" \
        / "rocm-sdk.exe"
    info["rocm_sdk_exe"] = str(exe)
    if not exe.is_file():
        info["reason"] = (
            "rocm-sdk console script NOT FOUND at "
            "%s; it is the only documented entry "
            "point for init (the rocm package "
            "installs it into its own "
            "environment's Scripts dir) and no "
            "other entry point is guessed" % exe)
        log("  stage 2c: %s" % info["reason"])
        return info, None, None
    info["attempted"] = True
    info["argv"] = [str(exe), "init"]
    progress("rocm-sdk-init", 0, 1,
             "env=%s" % chosen["env_root"])
    rc, out = run_capture(exe, ["init"],
                          ROCM_INIT_TIMEOUT_S)
    info["rc"] = rc
    info["output_tail"] = tail_text(out)
    log("  rocm-sdk init rc=%s (env: %s)"
        % (rc, chosen["env_root"]))
    log_tail(out, 40)
    progress("rocm-sdk-init",
             1 if rc == 0 else 0, 1, "rc=%s" % rc)
    if rc != 0:
        info["reason"] = (
            "rocm-sdk init failed (rc=%s; None "
            "means timeout after %ds or a spawn "
            "error); the init output tail is "
            "recorded in rocm_sdk_init.output_tail"
            % (rc, ROCM_INIT_TIMEOUT_S))
        return info, None, None
    devel = Path(chosen["devel_root"])
    try:
        devel_present = devel.is_dir()
    except Exception:
        devel_present = False
    info["devel_root_after"] = {
        "path": chosen["devel_root"],
        "is_dir": bool(devel_present)}
    # Consistent-compiler verification: the HIP
    # compiler used for configure must come from
    # the SAME environment whose SDK was just
    # initialized -- never the Python312 hipcc
    # (a different ROCm version) against this
    # env's prefix. Candidates, in order: the
    # environment's Scripts\hipcc.exe (the core
    # wheel's compiler trampoline), then the
    # initialized devel tree's bin\hipcc.exe.
    hipcc_candidates = [
        str(Path(chosen["env_root"]) / "Scripts"
            / "hipcc.exe"),
        str(devel / "bin" / "hipcc.exe")]
    switch = {"candidates": hipcc_candidates,
              "chosen": None, "rc": None,
              "version_head": None}
    for cand in hipcc_candidates:
        if not Path(cand).is_file():
            continue
        vrc, vout = run_capture(
            cand, ["--version"], TOOL_TIMEOUT_S)
        switch["chosen"] = cand
        switch["rc"] = vrc
        switch["version_head"] = (vout or "") \
            .strip()[:500]
        log("  chosen-env hipcc: %s (--version "
            "rc=%s: %s)"
            % (cand, vrc, first_line(vout)))
        break
    info["hipcc_switch"] = switch
    if switch["chosen"] is not None \
            and switch["rc"] == 0:
        return info, switch["chosen"], \
            switch["version_head"]
    info["reason"] = (
        "rocm-sdk init ran rc=0 but no HIP "
        "compiler from the chosen environment "
        "could be verified (candidates: %s; "
        "verified candidate: %s, rc=%s); refusing "
        "to configure the Python312 hipcc against "
        "this environment's SDK prefix (mixed "
        "versions)"
        % (hipcc_candidates, switch["chosen"],
           switch["rc"]))
    log("  stage 2c: %s" % info["reason"])
    return info, None, None


# ---------------- HIP compiler routing (attempt 10) ----
# Upstream evidence (see the Attempt 10 header note):
# docs/build.md's Windows HIP route compiles with
# clang / clang++ as CMAKE_C_COMPILER /
# CMAKE_CXX_COMPILER, and ggml-hip/CMakeLists.txt
# compiles the HIP sources AS CXX on Windows
# (WIN32 -> CXX_IS_HIPCC TRUE; enable_language(HIP)
# is the non-Windows branch only). The compilers
# must therefore be the ROCm LLVM clang pair from
# the SAME SDK environment the packages were found
# in -- located and probed here, never guessed.

# Candidate compiler directories under one SDK root,
# in preference order. Attempt 9 evidence: the
# chosen env's hipcc InstalledDir was
# <devel>/lib/llvm/bin (the ROCm LLVM tree) and its
# hipcc lived at <devel>/bin/hipcc.exe.
HIP_COMPILER_REL_DIRS = [Path("lib") / "llvm" / "bin",
                         Path("bin")]


def hip_compiler_candidate_roots(chosen_devel_root,
                                 hip_sdk_root,
                                 hipcc_path):
    """Ordered, de-duplicated SDK roots the HIP
    compiler may be located under: the stage 2c
    chosen env's devel root first (the environment
    the build switched to wholesale), then the SDK
    root the package locator found hip under, then
    any _rocm_sdk_devel root derivable from the
    hipcc path itself (truncation at that path
    component). No other root is ever searched."""
    roots = []
    seen = set()

    def _add(root, origin):
        if root is None:
            return
        text = str(root).strip()
        if not text:
            return
        key = text.lower()
        if key in seen:
            return
        seen.add(key)
        roots.append({"root": text, "origin": origin})

    _add(chosen_devel_root, "stage2c-chosen-env-devel")
    _add(hip_sdk_root, "hip-package-sdk-root")
    if hipcc_path:
        _add(_truncate_at_part(hipcc_path,
                               "_rocm_sdk_devel"),
             "hipcc-path-devel-root")
        _add(_truncate_at_part(hipcc_path,
                               "_rocm_sdk_core"),
             "hipcc-path-core-root")
    return roots


def select_hip_compiler(roots, probe_fn=None):
    """Locate AND verify the ROCm clang pair under
    the candidate roots. A candidate directory
    counts ONLY as a verified pair: clang.exe AND
    clang++.exe present in the SAME directory and
    BOTH answering --version rc=0 (via run_capture,
    or via the injected probe_fn(exe) -> (rc, out)
    used by the offline synthetic test). Returns an
    info dict for RESULT_JSON: found, the C / CXX /
    HIP compiler paths (HIP = the clang++ path; see
    the header note), the winning root/dir, both
    --version first lines, and EVERY candidate
    checked with its existence + probe record."""
    info = {"found": False, "c_compiler": None,
            "cxx_compiler": None, "hip_compiler": None,
            "compiler_dir": None, "sdk_root": None,
            "root_origin": None,
            "c_version": None, "cxx_version": None,
            "candidates": []}
    for cand_root in roots or []:
        root = Path(cand_root["root"])
        for rel in HIP_COMPILER_REL_DIRS:
            cdir = root / rel
            c_exe = cdir / "clang.exe"
            cxx_exe = cdir / "clang++.exe"
            rec = {"root": str(root),
                   "origin": cand_root.get("origin"),
                   "dir": str(cdir),
                   "clang_present": c_exe.is_file(),
                   "clangxx_present": cxx_exe.is_file(),
                   "clang_rc": None, "clangxx_rc": None,
                   "chosen": False}
            info["candidates"].append(rec)
            if not (rec["clang_present"]
                    and rec["clangxx_present"]):
                continue
            if probe_fn is not None:
                crc, cout = probe_fn(str(c_exe))
                xrc, xout = probe_fn(str(cxx_exe))
            else:
                crc, cout = run_capture(
                    str(c_exe), ["--version"],
                    TOOL_TIMEOUT_S)
                xrc, xout = run_capture(
                    str(cxx_exe), ["--version"],
                    TOOL_TIMEOUT_S)
            rec["clang_rc"] = crc
            rec["clangxx_rc"] = xrc
            rec["clang_version"] = first_line(cout)
            rec["clangxx_version"] = first_line(xout)
            log("  HIP compiler candidate %s: "
                "clang --version rc=%s (%s); "
                "clang++ --version rc=%s (%s)"
                % (cdir, crc, rec["clang_version"],
                   xrc, rec["clangxx_version"]))
            if crc == 0 and xrc == 0:
                rec["chosen"] = True
                info.update({
                    "found": True,
                    "c_compiler": str(c_exe),
                    "cxx_compiler": str(cxx_exe),
                    "hip_compiler": str(cxx_exe),
                    "compiler_dir": str(cdir),
                    "sdk_root": str(root),
                    "root_origin": cand_root.get(
                        "origin"),
                    "c_version": rec["clang_version"],
                    "cxx_version": rec["clangxx_version"]})
                return info
    return info


def _norm_compiler_path(text):
    """Normalize a compiler path for cache
    comparison: forward slashes, no trailing
    slash, case-insensitive (Windows)."""
    return (text or "").strip().strip('"') \
        .replace("\\", "/").rstrip("/").lower()


def read_cached_cmake_value(build_dir, var_name):
    """The <var_name> value recorded in a build
    tree's CMakeCache.txt (VAR:TYPE=value form),
    or None. Read-only."""
    cache = Path(build_dir) / "CMakeCache.txt"
    if not cache.is_file():
        return None
    try:
        text = cache.read_text(encoding="utf-8",
                               errors="replace")
    except Exception as e:
        log("  CMakeCache.txt unreadable in %s: %r"
            % (build_dir, e))
        return None
    for ln in text.splitlines():
        if ln.startswith(var_name + ":") \
                or ln.startswith(var_name + "="):
            return ln.partition("=")[2].strip() \
                .strip('"')
    return None


def read_cached_cxx_compiler(build_dir):
    """The CMAKE_CXX_COMPILER value recorded in a
    build tree's CMakeCache.txt, or None when there
    is no cache or no such entry. Read-only."""
    return read_cached_cmake_value(
        build_dir, "CMAKE_CXX_COMPILER")


def read_cached_compiler_tool(build_dir, var_name):
    """The stored <var_name> (CMAKE_MT /
    CMAKE_RC_COMPILER) for the build-dir decision:
    CMakeCache.txt first, then the generated
    CMakeFiles/*/CMake*Compiler.cmake files
    (set(VAR "...") form) -- attempt 10's poisoned
    backslash CMAKE_MT landed in the latter, not
    in CMakeCache.txt. Read-only; None if absent
    everywhere searched."""
    val = read_cached_cmake_value(build_dir, var_name)
    if val is not None:
        return val
    files_dir = Path(build_dir) / "CMakeFiles"
    if not files_dir.is_dir():
        return None
    try:
        cands = sorted(files_dir.glob(
            "*/CMake*Compiler.cmake"))
    except Exception as e:
        log("  CMakeFiles listing failed in %s: %r"
            % (build_dir, e))
        return None
    pat = re.compile(
        r'set\(\s*' + re.escape(var_name)
        + r'\s+(?:"([^"]+)"|([^)\s]+))')
    for cand in cands:
        try:
            text = cand.read_text(encoding="utf-8",
                                  errors="replace")
        except Exception:
            continue
        m = pat.search(text)
        if m:
            return (m.group(1) or m.group(2)).strip()
    return None


def hip_build_dir_decision(cache_exists, cached_cxx,
                           expected_cxx,
                           cached_mt=None,
                           expected_mt=None,
                           cached_rc=None,
                           expected_rc=None):
    """Pure build-dir choice for the clang-routed
    tree (attempt 10; MT/RC check attempt 11):
    no cache -> ("fresh", ...); a cache whose
    recorded CMAKE_CXX_COMPILER matches the
    verified clang++ (case/slash-insensitive) AND
    whose stored CMAKE_MT / CMAKE_RC_COMPILER are
    EXACTLY the forward-slash forms this run would
    pass -> ("reuse", ...); any other cache
    (including one with no recorded CXX compiler,
    a backslash MT/RC value, or a missing MT/RC
    value when one is expected) -> ("fail", ...)
    -- "fail" here is PER-CANDIDATE (attempt 12):
    this tree is never wiped and a poisoned cache
    is never silently reused; the caller
    (hip_build_dir_selection) skips a failed
    candidate and tries the next deterministic
    fresh directory name, failing the build
    closed only when every candidate mismatches.
    MT/RC are compared EXACTLY
    (not slash-normalized): a raw-backslash stored
    value is the attempt-10 poison even though it
    names the same file. When expected_mt /
    expected_rc is None that check is skipped
    (back-compat for the pure synthetic cases)."""
    if not cache_exists:
        return "fresh", ("no CMakeCache.txt in the "
                         "HIP build tree; configuring "
                         "fresh")
    if not (cached_cxx and _norm_compiler_path(cached_cxx)
            == _norm_compiler_path(expected_cxx)):
        return "fail", ("existing CMakeCache.txt records "
                        "CMAKE_CXX_COMPILER=%r, which does "
                        "not match the verified clang++ %r; "
                        "refusing to reconfigure against a "
                        "mismatched cache (nothing is "
                        "deleted)"
                        % (cached_cxx, expected_cxx))
    for label, cached, expected in (
            ("CMAKE_MT", cached_mt, expected_mt),
            ("CMAKE_RC_COMPILER", cached_rc, expected_rc)):
        if expected is None:
            continue
        want = cmake_fwd_path(expected)
        if cached != want:
            return "fail", (
                "existing cache records %s=%r, which "
                "is not the forward-slash form this "
                "run would pass (%r); refusing to "
                "reuse a cache poisoned by a raw-"
                "backslash path (nothing is deleted)"
                % (label, cached, want))
    return "reuse", ("existing cache records the "
                     "same verified clang++ (%s) and "
                     "forward-slash CMAKE_MT / "
                     "CMAKE_RC_COMPILER forms; "
                     "reusing the tree" % cached_cxx)


def hip_build_dir_candidate_paths(build_root=None):
    """Attempt 12: the deterministic candidate
    sequence for the clang-routed build tree, in
    order: build-rocm-hip first, then
    build-rocm-hip-fwd1 .. -fwd7 (HIP_BUILD_DIR_
    MAX_CANDIDATES entries total). Pure: builds
    the Path list only, touches nothing."""
    root = BUILD_ROOT if build_root is None \
        else Path(build_root)
    paths = [root / "build-rocm-hip"]
    for i in range(1, HIP_BUILD_DIR_MAX_CANDIDATES):
        paths.append(root / ("build-rocm-hip-fwd%d" % i))
    return paths


def hip_build_dir_selection(candidate_infos,
                            expected_cxx,
                            expected_mt=None,
                            expected_rc=None):
    """Attempt 12: choose the build directory from
    pre-read candidate records, in sequence order.
    Each candidate_infos entry is a dict with
    keys: path, cache_exists, cached_cxx,
    cached_mt, cached_rc. The per-candidate test
    is hip_build_dir_decision() unchanged: 'fresh'
    (no cache) or 'reuse' (full match, including
    the exact forward-slash MT/RC forms) selects
    that candidate immediately; a 'fail' candidate
    is SKIPPED -- never deleted or wiped -- and
    the walk moves to the next fresh name. Returns
    a dict: action ('fresh' / 'reuse' / 'fail'),
    chosen (the selected path string, or None),
    reason, skipped (every mismatching candidate
    tried before the choice, with its reason),
    and candidates (every candidate examined,
    with its individual action + reason). 'fail'
    is returned ONLY when every candidate
    mismatched, and its reason names every
    candidate tried and why."""
    skipped = []
    examined = []
    for info in candidate_infos:
        path = str(info.get("path"))
        action, why = hip_build_dir_decision(
            bool(info.get("cache_exists")),
            info.get("cached_cxx"), expected_cxx,
            cached_mt=info.get("cached_mt"),
            expected_mt=expected_mt,
            cached_rc=info.get("cached_rc"),
            expected_rc=expected_rc)
        examined.append({"path": path,
                         "action": action,
                         "reason": why})
        if action in ("fresh", "reuse"):
            return {"action": action, "chosen": path,
                    "reason": why, "skipped": skipped,
                    "candidates": examined}
        skipped.append({"path": path, "action": action,
                        "reason": why})
    detail = "; ".join(
        "%s: %s" % (s["path"], s["reason"])
        for s in skipped) or "no candidates supplied"
    return {"action": "fail", "chosen": None,
            "reason": ("all %d build-dir candidate(s) "
                       "exhausted, each with a cache "
                       "mismatch: %s"
                       % (len(skipped), detail)),
            "skipped": skipped, "candidates": examined}


def synthetic_hip_compiler_test():
    """Offline synthetic test (temp dirs only;
    never called during a build). Proves:
    (1) a verified clang/clang++ pair under
        lib/llvm/bin of a fake _rocm_sdk_devel root
        is selected, with both probes rc=0;
    (2) clang.exe WITHOUT clang++.exe in the same
        directory is NOT a pair and is not chosen
        (the search falls through to a later root
        that has the pair);
    (3) a pair whose --version probe fails is not
        chosen;
    (4) no pair anywhere -> found False;
    (5) build-dir decision: no cache -> fresh;
        cache matching the verified clang++
        (case/slash-insensitive) -> reuse; cache
        recording cl.exe -> fail; cache with no
        recorded compiler -> fail;
    (6) attempt 11: cmake_define_arg /
        normalize_cmake_define_arg / package_
        configure_args normalize backslash+space
        paths for CMAKE_MT, CMAKE_RC_COMPILER,
        CMAKE_C_COMPILER, CMAKE_CXX_COMPILER,
        CMAKE_HIP_COMPILER, HIP_COMPILER, hip_DIR,
        a per-package *_DIR and CMAKE_PREFIX_PATH
        (per entry) -- no backslash survives and
        spaces are preserved -- while exempt
        non-path defines pass through unchanged;
    (7) attempt 11: build-dir decision with MT/RC
        -- matching CXX + forward-slash MT/RC ->
        reuse; a cache with a BACKSLASH MT entry
        (the attempt-10 poison) -> fail; backslash
        RC -> fail; missing MT -> fail;
    (8) attempt 12: build-dir SELECTION over the
        deterministic candidate sequence -- a
        poisoned build-rocm-hip (backslash MT) is
        skipped and the next candidate, with no
        cache, is chosen FRESH; a candidate later
        in the sequence whose cache already fully
        matches is chosen REUSE; and when every
        candidate is poisoned the selection fails
        closed, naming all candidates tried.
    The probe is injected, so no real compiler is
    ever executed. Returns (ok, details)."""
    import tempfile
    details = {}
    ok = True

    def good_probe(exe):
        return 0, "clang version 99.0 (synthetic)"

    def bad_probe(exe):
        return 1, ""

    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        devel = base / "_rocm_sdk_devel"
        llvm_bin = devel / "lib" / "llvm" / "bin"
        llvm_bin.mkdir(parents=True)
        (llvm_bin / "clang.exe").write_text("x")
        (llvm_bin / "clang++.exe").write_text("x")
        roots = hip_compiler_candidate_roots(
            str(devel), None, None)
        sel = select_hip_compiler(roots,
                                  probe_fn=good_probe)
        details["pair_found"] = sel["found"]
        details["pair_cxx"] = sel["cxx_compiler"]
        if not sel["found"] or sel["cxx_compiler"] \
                != str(llvm_bin / "clang++.exe"):
            ok = False
        if sel["hip_compiler"] != sel["cxx_compiler"]:
            ok = False
        # (3) failing probe -> not chosen
        sel_bad = select_hip_compiler(
            roots, probe_fn=bad_probe)
        details["bad_probe_found"] = sel_bad["found"]
        if sel_bad["found"]:
            ok = False
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        half = base / "half-sdk"
        (half / "lib" / "llvm" / "bin").mkdir(
            parents=True)
        (half / "lib" / "llvm" / "bin"
         / "clang.exe").write_text("x")
        full = base / "full-sdk"
        (full / "bin").mkdir(parents=True)
        (full / "bin" / "clang.exe").write_text("x")
        (full / "bin" / "clang++.exe").write_text("x")
        roots = [{"root": str(half),
                  "origin": "synthetic-half"},
                 {"root": str(full),
                  "origin": "synthetic-full"}]
        sel = select_hip_compiler(roots,
                                  probe_fn=good_probe)
        details["fallthrough_cxx"] = sel["cxx_compiler"]
        if not sel["found"] or sel["cxx_compiler"] \
                != str(full / "bin" / "clang++.exe"):
            ok = False
        # (4) no pair anywhere
        sel_none = select_hip_compiler(
            [{"root": str(half),
              "origin": "synthetic-half"}],
            probe_fn=good_probe)
        details["none_found"] = sel_none["found"]
        if sel_none["found"]:
            ok = False
    # (5) build-dir decisions (pure)
    want = r"D:\sdk\_rocm_sdk_devel\lib\llvm\bin\clang++.exe"
    cases = [
        ((False, None, want), "fresh"),
        ((True, want, want), "reuse"),
        ((True, want.replace("\\", "/").upper(), want),
         "reuse"),
        ((True, r"C:\VS\VC\Tools\MSVC\14.0\bin\cl.exe",
          want), "fail"),
        ((True, None, want), "fail"),
    ]
    got = []
    for (args, expect) in cases:
        action, _why = hip_build_dir_decision(*args)
        got.append(action)
        if action != expect:
            ok = False
    details["dir_decisions"] = got
    # (6) attempt 11 path normalization
    mt_bs = (r"C:\Program Files (x86)\Windows Kits"
             r"\10\bin\10.0.28000.0\x64\mt.exe")
    rc_bs = (r"C:\Program Files (x86)\Windows Kits"
             r"\10\bin\10.0.28000.0\x64\rc.exe")
    norm_cases = [
        ("CMAKE_MT", mt_bs),
        ("CMAKE_RC_COMPILER", rc_bs),
        ("CMAKE_C_COMPILER",
         r"D:\sdk dir\lib\llvm\bin\clang.exe"),
        ("CMAKE_CXX_COMPILER",
         r"D:\sdk dir\lib\llvm\bin\clang++.exe"),
        ("CMAKE_HIP_COMPILER",
         r"D:\sdk dir\lib\llvm\bin\clang++.exe"),
        ("HIP_COMPILER", r"D:\sdk\bin\hipcc.exe"),
        ("hip_DIR", r"D:\sdk dir\lib\cmake\hip"),
        ("hipblas-common_DIR",
         r"D:\sdk dir\lib\cmake\hipblas-common"),
    ]
    norm_args = []
    for name, val in norm_cases:
        arg = cmake_define_arg(name, val)
        norm_args.append(arg)
        if "\\" in arg or not arg.startswith(
                "-D%s=" % name):
            ok = False
        if " " in val and " " not in arg:
            ok = False
        if normalize_cmake_define_arg(
                "-D%s=%s" % (name, val)) != arg:
            ok = False
    details["norm_args"] = norm_args
    if cmake_define_arg("CMAKE_MT", mt_bs) != (
            "-DCMAKE_MT=C:/Program Files (x86)/"
            "Windows Kits/10/bin/10.0.28000.0/x64/"
            "mt.exe"):
        ok = False
    prefix_arg = cmake_define_arg(
        "CMAKE_PREFIX_PATH",
        r"D:\sdk dir\devel" + ";" + r"C:\sdk\libs")
    details["prefix_arg"] = prefix_arg
    if prefix_arg != ("-DCMAKE_PREFIX_PATH="
                      "D:/sdk dir/devel;C:/sdk/libs"):
        ok = False
    for exempt in ("-DGGML_HIP=ON",
                   "-DCMAKE_BUILD_TYPE=Release",
                   "-DLLAMA_CURL=OFF",
                   "-DGPU_TARGETS=gfx1201;gfx1010",
                   "-DCMAKE_HIP_ARCHITECTURES="
                   "gfx1201;gfx1010"):
        if normalize_cmake_define_arg(exempt) != exempt:
            ok = False
    fake_info = {
        "all_packages": ["hip"],
        "required_packages": ["hip"],
        "packages": {"hip": {
            "found": True, "found_form": "cmake",
            "pkg_dir": r"D:\sdk dir\lib\cmake\hip"}},
        "cmake_prefix_path":
            r"D:\sdk dir" + ";" + r"C:\sdk libs"}
    pargs = package_configure_args(fake_info)
    details["package_args"] = pargs
    if pargs != ["-Dhip_DIR=D:/sdk dir/lib/cmake/hip",
                 "-DCMAKE_PREFIX_PATH="
                 "D:/sdk dir;C:/sdk libs"]:
        ok = False
    # (7) attempt 11 build-dir MT/RC decisions
    mt_fwd = cmake_fwd_path(mt_bs)
    rc_fwd = cmake_fwd_path(rc_bs)
    a_reuse, _w = hip_build_dir_decision(
        True, want, want, cached_mt=mt_fwd,
        expected_mt=mt_bs, cached_rc=rc_fwd,
        expected_rc=rc_bs)
    a_mt_bs, _w = hip_build_dir_decision(
        True, want, want, cached_mt=mt_bs,
        expected_mt=mt_bs, cached_rc=rc_fwd,
        expected_rc=rc_bs)
    a_rc_bs, _w = hip_build_dir_decision(
        True, want, want, cached_mt=mt_fwd,
        expected_mt=mt_bs, cached_rc=rc_bs,
        expected_rc=rc_bs)
    a_mt_missing, _w = hip_build_dir_decision(
        True, want, want, cached_mt=None,
        expected_mt=mt_bs, cached_rc=rc_fwd,
        expected_rc=rc_bs)
    details["mt_rc_decisions"] = [
        a_reuse, a_mt_bs, a_rc_bs, a_mt_missing]
    if [a_reuse, a_mt_bs, a_rc_bs, a_mt_missing] != [
            "reuse", "fail", "fail", "fail"]:
        ok = False
    # (8) attempt 12 build-dir selection
    cand_paths = hip_build_dir_candidate_paths(
        r"D:\build-root")
    details["candidate_names"] = [
        PureWindowsPath(str(p)).name for p in cand_paths]
    if details["candidate_names"] != (
            ["build-rocm-hip"]
            + ["build-rocm-hip-fwd%d" % i
               for i in range(1, 8)]):
        ok = False

    def cand(idx, cache_exists, cxx, mt, rc):
        return {"path": str(cand_paths[idx]),
                "cache_exists": cache_exists,
                "cached_cxx": cxx, "cached_mt": mt,
                "cached_rc": rc}

    poisoned = cand(0, True, want, mt_bs, rc_fwd)
    fresh1 = cand(1, False, None, None, None)
    sel_fresh = hip_build_dir_selection(
        [poisoned, fresh1], want, expected_mt=mt_bs,
        expected_rc=rc_bs)
    details["sel_poisoned_then_fresh"] = {
        "action": sel_fresh["action"],
        "chosen": sel_fresh["chosen"],
        "skipped": [s["path"]
                    for s in sel_fresh["skipped"]]}
    if sel_fresh["action"] != "fresh" \
            or sel_fresh["chosen"] != str(cand_paths[1]) \
            or [s["path"] for s in sel_fresh["skipped"]] \
            != [str(cand_paths[0])]:
        ok = False
    matching2 = cand(2, True, want, mt_fwd, rc_fwd)
    sel_reuse = hip_build_dir_selection(
        [poisoned, cand(1, True, want, mt_bs, rc_fwd),
         matching2], want, expected_mt=mt_bs,
        expected_rc=rc_bs)
    details["sel_fresh_dir_matching"] = {
        "action": sel_reuse["action"],
        "chosen": sel_reuse["chosen"],
        "skipped": [s["path"]
                    for s in sel_reuse["skipped"]]}
    if sel_reuse["action"] != "reuse" \
            or sel_reuse["chosen"] != str(cand_paths[2]) \
            or len(sel_reuse["skipped"]) != 2:
        ok = False
    all_poisoned = [
        cand(i, True, want, mt_bs, rc_fwd)
        for i in range(len(cand_paths))]
    sel_fail = hip_build_dir_selection(
        all_poisoned, want, expected_mt=mt_bs,
        expected_rc=rc_bs)
    details["sel_all_poisoned"] = {
        "action": sel_fail["action"],
        "chosen": sel_fail["chosen"],
        "skipped_count": len(sel_fail["skipped"]),
        "reason_names_all": all(
            str(p) in sel_fail["reason"]
            for p in cand_paths)}
    if sel_fail["action"] != "fail" \
            or sel_fail["chosen"] is not None \
            or len(sel_fail["skipped"]) \
            != len(cand_paths) \
            or not details["sel_all_poisoned"][
                "reason_names_all"]:
        ok = False
    details["ok"] = ok
    log("  synthetic_hip_compiler_test: %s %s"
        % ("PASS" if ok else "FAIL", details))
    return ok, details


def stage_build(adapters, hipcc_path, hipcc_info=None):
    """Configure + build. Returns a result dict;
    'ok' is True only when cmake configure AND the
    build both ran rc=0. Partial target existence is
    always recorded, including on timeout."""
    log("=== STAGE 2: cmake configure + build "
        "(HIP/ROCm, Ninja) ===")
    res = {"ok": False, "stage_reached": "preflight",
           "detail": None, "generator": None,
           "build_dir": str(BUILD_DIR_HIP),
           "build_dir_legacy": str(BUILD_DIR),
           "hip_compiler": None,
           "build_dir_decision": None,
           "msvc_cl": None, "dev_env": None,
           "toolchain_probe": None,
           "hip_cmake": None,
           "cmake_packages": None,
           "cmake_prefix_path": None,
           "cmake_packages_after_init": None,
           "rocm_sdk_inventory": None,
           "rocm_sdk_init": None,
           "hip_cmake_after_init": None,
           "hip_archs_passed": None,
           "hip_archs_derivation": [],
           "arch_evidence": [],
           "configure_rc": None, "build_rc": None,
           "build_timeout_s": None,
           "binaries": existing_targets()}

    # Runtime generator verification: Ninja must be
    # on PATH and answer --version rc=0, else fail
    # closed with the reason (spec: no silent
    # fallback to another generator).
    ninja_path = shutil.which("ninja")
    if not ninja_path:
        res["detail"] = ("Ninja NOT FOUND on PATH at "
                         "runtime; failing closed "
                         "(no generator fallback)")
        log("  %s" % res["detail"])
        return res
    rc, out = run_capture(ninja_path, ["--version"],
                          TOOL_TIMEOUT_S)
    log("  ninja: %s (--version rc=%s: %s)"
        % (ninja_path, rc, first_line(out)))
    if rc != 0:
        res["detail"] = ("ninja --version failed "
                         "(rc=%s); failing closed" % rc)
        log("  %s" % res["detail"])
        return res
    res["generator"] = "Ninja"
    cmake_path = shutil.which("cmake")
    if not cmake_path:
        res["detail"] = ("cmake NOT FOUND on PATH at "
                         "runtime; failing closed")
        log("  %s" % res["detail"])
        return res
    rc, out = run_capture(cmake_path, ["--version"],
                          TOOL_TIMEOUT_S)
    log("  cmake: %s (--version rc=%s: %s)"
        % (cmake_path, rc, first_line(out)))
    if rc != 0:
        res["detail"] = ("cmake --version failed "
                         "(rc=%s); failing closed" % rc)
        log("  %s" % res["detail"])
        return res

    archs, derivation = derive_hip_archs(adapters)
    res["hip_archs_derivation"] = derivation
    log("  HIP arch derivation from adapters present: "
        "%s" % (derivation or "no known card named"))
    if not archs:
        res["detail"] = (
            "no known GPU adapter name (9070 / 5700) "
            "in the registry adapter list %s; cannot "
            "derive HIP targets by name, failing "
            "closed rather than guessing an arch list"
            % [a.get("name") for a in adapters])
        log("  %s" % res["detail"])
        return res
    res["hip_archs_passed"] = archs

    # Attempt 10: configure into the NEW tree
    # build-rocm-hip. The legacy build-rocm tree
    # holds the cl.exe-configured cache and is left
    # completely untouched (no delete, no
    # reconfigure). Whether an existing cache in
    # the NEW tree may be reused is decided later,
    # once the verified clang++ is known (see
    # hip_build_dir_decision below).
    try:
        BUILD_DIR_HIP.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        res["detail"] = ("cannot create build dir "
                         "%s: %r" % (BUILD_DIR_HIP, e))
        log("  %s" % res["detail"])
        return res
    if (BUILD_DIR_HIP / "CMakeCache.txt").is_file():
        log("  HIP build tree already has a cache; "
            "its recorded compiler will be checked "
            "against the verified clang++ before "
            "any reuse (nothing is wiped)")
    if (BUILD_DIR / "CMakeCache.txt").is_file():
        log("  legacy build tree %s has its own "
            "cache; it is left untouched"
            % BUILD_DIR)

    # Locate + probe MSVC cl.exe BEFORE configure.
    # Attempt 10 changes cl.exe's ROLE, not its
    # necessity: upstream's Windows HIP route runs
    # inside the VS Native Tools environment but
    # compiles with ROCm clang (see the Attempt 10
    # header note), so cl.exe is no longer handed
    # to CMake as the compiler -- it anchors the
    # vcvars-equivalent developer environment
    # (INCLUDE / LIB / rc / mt, via build_dev_env
    # below) that clang needs for the host parts,
    # and the toolchain probe still proves that
    # env end-to-end. The original reason stands:
    # with the Ninja generator outside vcvars,
    # configure failed with "The C compiler
    # identification is unknown / No
    # CMAKE_C_COMPILER could be found" (job
    # 20261209-130807), and the toolchain check
    # (job 20261209-125346) proved cl.exe exists
    # under the VS installs. No probed cl.exe =
    # fail stage 2 closed; there is NO fallback.
    cl_path, cl_probe = locate_probed_cl()
    res["msvc_cl"] = {"path": cl_path,
                      "probe": cl_probe}
    if not cl_path:
        res["detail"] = (
            "no probed MSVC cl.exe found (vswhere + "
            "VC Tools MSVC tree search; candidates "
            "probed: %s); failing stage 2 closed -- "
            "with the Ninja generator CMake cannot "
            "auto-discover MSVC outside a vcvars "
            "environment"
            % (cl_probe["candidates"] or "none"))
        log("  %s" % res["detail"])
        return res
    log("  MSVC cl.exe (probed, rc=%s): %s"
        % (cl_probe["rc"], cl_path))
    log("  cl banner: %s" % cl_probe["banner"])

    # Construct the vcvars-equivalent developer
    # environment deterministically (see
    # build_dev_env: attempt 2's test LINK failed on
    # the missing SDK `rc`; CMAKE_MT was NOTFOUND).
    # Fail stage 2 closed on ANY missing component --
    # no partial env, no vcvars/cmd invocation, and
    # the generator stays Ninja.
    dev_env, dev_env_info, dev_env_err = \
        build_dev_env(cl_path)
    res["dev_env"] = dev_env_info
    if dev_env_err:
        res["detail"] = (
            "developer environment construction "
            "failed: %s" % dev_env_err)
        log("  %s" % res["detail"])
        return res
    sdk_info = dev_env_info["sdk"]
    rc_exe = sdk_info["rc_exe"]
    mt_exe = sdk_info["mt_exe"]

    # Pre-configure toolchain probe: compile+link a
    # trivial C file with cl + the constructed env
    # BEFORE cmake runs; failure fails stage 2
    # closed with the probe output.
    probe_ok, probe_info = probe_toolchain(cl_path,
                                           dev_env)
    res["toolchain_probe"] = probe_info
    if not probe_ok:
        res["detail"] = (
            "toolchain probe FAILED (rc=%s, exe "
            "produced=%s); failing stage 2 closed "
            "before configure. Probe output tail: %s"
            % (probe_info["rc"],
               Path(probe_info["exe"]).is_file()
               if probe_info.get("exe") else False,
               probe_info.get("output_tail")))
        log("  %s" % res["detail"])
        return res
    log("  toolchain probe: PASS (rc=0, exe produced)")

    # Locate the HIP CMake package config BEFORE
    # configure (attempt 3: find_package(hip)
    # failed because CMake was never told where
    # hipConfig.cmake lives). The hipcc --version
    # text collected in the env header carries the
    # InstalledDir evidence; when stage_build is
    # called without it, re-collect it here with
    # the same bounded --version run. NO config
    # found in any searched location = fail stage
    # 2 closed BEFORE configure, with every
    # searched location recorded in
    # res["hip_cmake"] -- no guessing.
    hip_version_text = None
    if hipcc_info:
        hip_version_text = hipcc_info.get(
            "version_head")
    if hip_version_text is None and hipcc_path:
        _hrc, _hout = run_capture(
            hipcc_path, ["--version"], TOOL_TIMEOUT_S)
        hip_version_text = (_hout or "")[:500]
        log("  hipcc --version re-collected for the "
            "HIP config locator (rc=%s)" % _hrc)
    # Attempt 10: the devel root of the SDK env
    # the build ends up using (set by the stage 2c
    # switch below; None on the direct-find path).
    # The HIP compiler must come from THIS env.
    chosen_devel_root = None
    pkg_info, hip_entry = locate_all_packages(
        hipcc_path, hip_version_text)
    res["cmake_packages"] = pkg_info
    res["cmake_prefix_path"] = \
        pkg_info.get("cmake_prefix_path")
    hip_cmake_info = hip_entry
    res["hip_cmake"] = hip_entry
    hip_dir = hip_entry.get("pkg_dir")
    hip_sdk_root = hip_entry.get("sdk_root")
    hip_found_form = hip_entry.get("found_form")
    progress("hip-config",
             1 if pkg_info["all_found"] else 0, 1,
             "packages_found=%s missing=%s "
             "prefix=%s"
             % ([pk for pk in
                 pkg_info["required_packages"]
                 if pkg_info["packages"][pk]
                 ["found"]],
                pkg_info["missing"],
                pkg_info.get("cmake_prefix_path")))
    if not pkg_info["all_found"]:
        # Stage 2b: read-only ROCm SDK package
        # inventory (see the header research note:
        # Routes A and B were both rejected on the
        # evidence, so no install is attempted --
        # this inventory documents exactly which
        # _rocm_sdk_* packages ARE installed, and
        # where the config-providing one is
        # present-but-uninitialized vs absent; it
        # is also the input to stage 2c below).
        # Skipped, with the skip recorded, when the
        # soft-deadline budget left is under the
        # stage's minimum-remaining bound.
        remaining_s = SOFT_DEADLINE_S - elapsed()
        inv = None
        if remaining_s >= SDK_INVENTORY_MIN_REMAINING_S:
            log("  stage 2b: ROCm SDK package "
                "inventory (read-only)")
            inv = inventory_rocm_sdk_packages(
                hipcc_path)
            res["rocm_sdk_inventory"] = inv
            progress("sdk-inventory", 1, 1,
                     "devel_present=%s"
                     % (inv["devel_tree_present"]
                        or inv["devel_dist_present"]))
            inv_note = (" SDK inventory conclusion: "
                        "%s" % inv["conclusion"])
        else:
            res["rocm_sdk_inventory"] = {
                "skipped": True,
                "reason": ("only %ds remain under "
                           "the soft deadline, below "
                           "the %ds minimum for stage "
                           "2b"
                           % (int(remaining_s),
                              SDK_INVENTORY_MIN_REMAINING_S))}
            progress("sdk-inventory", 0, 1,
                     "skipped-deadline")
            inv_note = (" SDK inventory SKIPPED: "
                        "%s"
                        % res["rocm_sdk_inventory"]
                        ["reason"])
        # Stage 2c: rocm-sdk init attempt in the
        # one inventoried environment that has a
        # devel tree to initialize (see the Stage
        # 2c header note), then a re-run of the
        # locator against that environment. Runs
        # only when the stage 2b inventory actually
        # ran and enough soft-deadline budget
        # remains for init plus a configure after
        # it. On a verified post-init find, the
        # locals below are switched to the chosen
        # environment (its hipcc, its config, its
        # SDK root) and control falls through to
        # configure; res["hip_cmake"] still
        # records the ORIGINAL pre-init search.
        init_note = ""
        if inv is not None:
            remaining_s = SOFT_DEADLINE_S - elapsed()
            if remaining_s >= ROCM_INIT_MIN_REMAINING_S:
                init_info, init_hipcc, \
                    init_hipcc_text = \
                    attempt_rocm_sdk_init(inv)
                res["rocm_sdk_init"] = init_info
                if init_info.get("attempted") \
                        and init_info.get("rc") == 0 \
                        and init_hipcc:
                    chosen = init_info["chosen_env"]
                    sp = PureWindowsPath(
                        chosen["site_packages"])
                    extra = [
                        (str(sp / pkg),
                         "stage2c-chosen-env:" + pkg)
                        for pkg in POST_INIT_SDK_TREES]
                    pkg_info2, hip_entry2 = \
                        locate_all_packages(
                            init_hipcc,
                            init_hipcc_text,
                            extra_roots=extra)
                    info2 = hip_entry2
                    hip_dir2 = hip_entry2.get(
                        "pkg_dir")
                    root2 = hip_entry2.get(
                        "sdk_root")
                    res["hip_cmake_after_init"] = \
                        info2
                    res["cmake_packages_after_init"] = \
                        pkg_info2
                    progress(
                        "hip-config-after-init",
                        1 if pkg_info2["all_found"]
                        else 0, 1,
                        "missing=%s prefix=%s"
                        % (pkg_info2["missing"],
                           pkg_info2.get(
                               "cmake_prefix_path")))
                    if pkg_info2["all_found"]:
                        log("  stage 2c: HIP config "
                            "FOUND after rocm-sdk "
                            "init; switching the "
                            "build to the chosen "
                            "environment "
                            "consistently (hipcc "
                            "%s, SDK prefix %s)"
                            % (init_hipcc, root2))
                        hip_cmake_info = info2
                        pkg_info = pkg_info2
                        res["cmake_packages"] = \
                            pkg_info2
                        res["cmake_prefix_path"] = \
                            pkg_info2.get(
                                "cmake_prefix_path")
                        hip_dir = hip_dir2
                        hip_sdk_root = root2
                        hip_found_form = info2.get(
                            "found_form")
                        hipcc_path = init_hipcc
                        chosen_devel_root = \
                            chosen["devel_root"]
                    else:
                        init_note = (
                            " Stage 2c: rocm-sdk "
                            "init ran rc=0 in %s but "
                            "the re-run locator "
                            "still did not find the complete "
                            "required package set (searched "
                            "recorded in "
                            "hip_cmake_after_init); "
                            "failing stage 2 closed."
                            % chosen["env_root"])
                else:
                    init_note = (
                        " Stage 2c: no usable init "
                        "result: %s"
                        % (init_info.get("reason")
                           or "init not attempted"))
            else:
                res["rocm_sdk_init"] = {
                    "attempted": False,
                    "reason": (
                        "only %ds remain under the "
                        "soft deadline, below the "
                        "%ds minimum for stage 2c"
                        % (int(remaining_s),
                           ROCM_INIT_MIN_REMAINING_S)),
                    "chosen_env": None, "rc": None}
                init_note = (" Stage 2c SKIPPED: %s"
                             % res["rocm_sdk_init"]
                             ["reason"])
        if not pkg_info["all_found"]:
            res["detail"] = (
                "CMake package config(s) NOT FOUND "
                "for required package(s): %s -- no "
                "<pkg>Config.cmake / <pkg>-config.cmake "
                "/ <pkg>.cps for those packages in any "
                "searched location (candidate roots: "
                "%s; per-package searched/sweeps "
                "recorded in cmake_packages); failing "
                "stage 2 closed BEFORE configure -- "
                "no guessed _DIR is passed"
                % (", ".join(pkg_info["missing"]),
                   [c["root"] for c in
                    pkg_info["candidate_roots"]]))
            if pkg_info.get("missing_dependencies"):
                res["detail"] += (
                    " Missing transitive "
                    "dependencies: %s"
                    % "; ".join(
                        "%s (required by %s)"
                        % (d["package"],
                           d["required_by"])
                        for d in pkg_info[
                            "missing_dependencies"]))
            res["detail"] += inv_note
            res["detail"] += init_note
            log("  %s" % res["detail"])
            return res

    # Attempt 10: select + verify the HIP compiler
    # (the ROCm clang pair) from the SAME SDK env
    # the packages were found in. Fail closed
    # BEFORE configure when no verified pair
    # exists -- MSVC is never substituted back in.
    comp_roots = hip_compiler_candidate_roots(
        chosen_devel_root, hip_sdk_root, hipcc_path)
    hip_compiler = select_hip_compiler(comp_roots)
    res["hip_compiler"] = hip_compiler
    progress("hip-compiler",
             1 if hip_compiler["found"] else 0, 1,
             "cxx=%s" % hip_compiler["cxx_compiler"])
    if not hip_compiler["found"]:
        res["detail"] = (
            "no verified ROCm clang pair (clang.exe "
            "+ clang++.exe in the same directory, "
            "both --version rc=0) under any candidate "
            "SDK root %s (per-candidate existence + "
            "probe record in hip_compiler); failing "
            "stage 2 closed BEFORE configure -- the "
            "HIP sources must not be compiled by "
            "MSVC (attempt 9's failure)"
            % [c["root"] for c in comp_roots])
        log("  %s" % res["detail"])
        return res
    clang_path = hip_compiler["c_compiler"]
    clangxx_path = hip_compiler["cxx_compiler"]
    log("  HIP C compiler (ROCm clang): %s"
        % clang_path)
    log("  HIP CXX compiler (ROCm clang++): %s"
        % clangxx_path)
    # Build-dir decision (attempt 12): walk the
    # deterministic candidate sequence
    # (build-rocm-hip, -fwd1, ..., -fwd7), applying
    # the per-candidate reuse/mismatch test to
    # each. A mismatching candidate is SKIPPED --
    # never deleted, wiped, or reconfigured -- and
    # the first fresh (no cache) or fully matching
    # (reuse) candidate is CHOSEN. Fail closed
    # only when every candidate mismatches.
    candidate_paths = hip_build_dir_candidate_paths()
    candidate_infos = []
    for cand_dir in candidate_paths:
        cand_cache = cand_dir / "CMakeCache.txt"
        cand_info = {
            "path": str(cand_dir),
            "cache_exists": cand_cache.is_file(),
            "cached_cxx": None, "cached_mt": None,
            "cached_rc": None}
        if cand_info["cache_exists"]:
            cand_info["cached_cxx"] = \
                read_cached_cxx_compiler(cand_dir)
            cand_info["cached_mt"] = \
                read_cached_compiler_tool(
                    cand_dir, "CMAKE_MT")
            cand_info["cached_rc"] = \
                read_cached_compiler_tool(
                    cand_dir, "CMAKE_RC_COMPILER")
        candidate_infos.append(cand_info)
    selection = hip_build_dir_selection(
        candidate_infos, clangxx_path,
        expected_mt=mt_exe, expected_rc=rc_exe)
    dir_action = selection["action"]
    dir_why = selection["reason"]
    chosen_info = None
    for cand_info in candidate_infos:
        if cand_info["path"] == selection["chosen"]:
            chosen_info = cand_info
            break
    if chosen_info is None:
        chosen_info = candidate_infos[0]
    res["build_dir_decision"] = {
        "action": dir_action, "reason": dir_why,
        "build_dir": selection["chosen"]
        or str(BUILD_DIR_HIP),
        "chosen_build_dir": selection["chosen"],
        "fresh": dir_action == "fresh",
        "reuse": dir_action == "reuse",
        "base_build_dir": str(BUILD_DIR_HIP),
        "candidates": selection["candidates"],
        "candidates_tried": [
            c["path"] for c in selection["candidates"]],
        "skipped": selection["skipped"],
        "cached_cxx_compiler":
            chosen_info.get("cached_cxx"),
        "expected_cxx_compiler": clangxx_path,
        "cached_mt": chosen_info.get("cached_mt"),
        "expected_mt": mt_exe,
        "expected_mt_fwd": cmake_fwd_path(mt_exe),
        "cached_rc_compiler":
            chosen_info.get("cached_rc"),
        "expected_rc_compiler": rc_exe,
        "expected_rc_fwd": cmake_fwd_path(rc_exe)}
    for cand_rec in selection["candidates"]:
        log("  build dir candidate %s: %s -- %s"
            % (cand_rec["path"], cand_rec["action"],
               cand_rec["reason"]))
    log("  build dir decision: %s -- %s (chosen: %s)"
        % (dir_action, dir_why, selection["chosen"]))
    if dir_action == "fail":
        res["detail"] = (
            "HIP build tree cache mismatch on every "
            "candidate: %s; failing stage 2 closed "
            "BEFORE configure (nothing is deleted or "
            "reconfigured)" % dir_why)
        log("  %s" % res["detail"])
        return res
    chosen_build_dir = Path(selection["chosen"])
    res["build_dir"] = str(chosen_build_dir)
    try:
        chosen_build_dir.mkdir(parents=True,
                               exist_ok=True)
    except Exception as e:
        res["detail"] = ("cannot create chosen build "
                         "dir %s: %r"
                         % (chosen_build_dir, e))
        log("  %s" % res["detail"])
        return res
    res["binaries"] = existing_targets(
        chosen_build_dir)
    # The compiler's own dir goes first on the
    # child PATH (the docs route puts the HIP bin
    # dir on PATH), ahead of the MSVC/SDK dirs the
    # dev env already prepends.
    if dev_env is not None:
        dev_env["PATH"] = ";".join(
            [hip_compiler["compiler_dir"],
             dev_env.get("PATH", "")])
        res["hip_compiler"]["path_prepend"] = \
            hip_compiler["compiler_dir"]
        log("  dev env PATH prepend (HIP compiler "
            "dir): %s" % hip_compiler["compiler_dir"])

    cfg_args = ["-S", str(SRC_DIR), "-B",
                str(chosen_build_dir),
                "-G", "Ninja",
                "-DGGML_HIP=ON",
                "-DCMAKE_BUILD_TYPE=Release",
                "-DCMAKE_HIP_ARCHITECTURES="
                + ";".join(archs),
                # docs/build.md's Windows HIP example
                # spells the arch selection as
                # GPU_TARGETS; ggml-hip forwards it
                # to CMAKE_HIP_ARCHITECTURES on the
                # native-HIP branch. Passed alongside
                # (same value), exactly as documented.
                "-DGPU_TARGETS=" + ";".join(archs),
                # llama-cli/server do not need libcurl
                # for anything this queue runs; OFF
                # removes an unneeded Windows build
                # dependency. Recorded here so the
                # choice is visible, not silent.
                "-DLLAMA_CURL=OFF"]
    # Attempt 10: the compilers are the verified
    # ROCm clang pair selected above -- upstream's
    # Windows HIP route (docs/build.md) passes
    # clang / clang++ for BOTH languages, and
    # ggml-hip compiles the HIP sources AS CXX on
    # Windows, so CMAKE_CXX_COMPILER decides
    # whether device code reaches a HIP-capable
    # compiler or MSVC (attempt 9). cl.exe is NOT
    # passed as a compiler anymore; it remains
    # recorded in res["msvc_cl"] as the dev-env
    # anchor.
    cfg_args.append(cmake_define_arg(
        "CMAKE_C_COMPILER", clang_path))
    cfg_args.append(cmake_define_arg(
        "CMAKE_CXX_COMPILER", clangxx_path))
    log("  CMAKE_C_COMPILER=%s"
        % cmake_fwd_path(clang_path))
    log("  CMAKE_CXX_COMPILER=%s"
        % cmake_fwd_path(clangxx_path))
    # Belt and suspenders alongside the env PATH:
    # name the SDK resource compiler and manifest
    # tool explicitly so CMake never records them
    # NOTFOUND (attempt 2's exact failure).
    cfg_args.append(cmake_define_arg(
        "CMAKE_RC_COMPILER", rc_exe))
    cfg_args.append(cmake_define_arg(
        "CMAKE_MT", mt_exe))
    log("  CMAKE_RC_COMPILER=%s"
        % cmake_fwd_path(rc_exe))
    log("  CMAKE_MT=%s" % cmake_fwd_path(mt_exe))
    # CMAKE_HIP_COMPILER names the verified ROCm
    # clang++ -- NOT hipcc. ROCm's CMake guidance
    # specifies ROCm clang for this variable, and
    # ggml-hip on Windows never enables the HIP
    # language (the sources compile as CXX through
    # CMAKE_CXX_COMPILER above), so attempt 9's
    # hipcc value here was inert; the clang++ value
    # is at least the correct one if any part of
    # the tree reads it, and it keeps the cache
    # honest about which compiler family builds
    # the HIP sources.
    cfg_args.append(cmake_define_arg(
        "CMAKE_HIP_COMPILER", clangxx_path))
    log("  CMAKE_HIP_COMPILER=%s"
        % cmake_fwd_path(clangxx_path))
    # Tell find_package(hip) where the HIP package
    # config lives (attempt 3's failure). A .cmake
    # find passes hip_DIR (the directory containing
    # the found hipConfig.cmake / hip-config.cmake)
    # plus the candidate SDK root it was found
    # under as CMAKE_PREFIX_PATH. A CPS-only find
    # (hip.cps, found_form == 'cps') passes
    # CMAKE_PREFIX_PATH=<sdk root> ALONE: hip_DIR
    # names a directory of .cmake config files, so
    # pointing it at a .cps file's directory would
    # be inventing a config that does not exist in
    # that form -- CMake's CPS search works off
    # the prefix path.
    # Multi-package wiring (attempt 8): one
    # -D<pkg>_DIR per cmake-form package found
    # (CPS-only packages contribute NO _DIR --
    # their prefix alone is passed), plus ONE
    # CMAKE_PREFIX_PATH holding the UNION of all
    # found packages' sdk roots. Attempt 9: the
    # loop runs over the full dependency closure
    # (all_packages: direct + transitive deps),
    # so a transitive dep such as hipblas-common
    # gets its _DIR and prefix exactly like a
    # direct package.
    for pkg in pkg_info.get("all_packages") \
            or pkg_info["required_packages"]:
        entry = pkg_info["packages"][pkg]
        if not entry["found"]:
            continue
        if entry["found_form"] == "cps":
            log("  package %s form is CPS (%s): "
                "prefix only, NO %s_DIR"
                % (pkg, entry.get("found_file"), pkg))
        else:
            cfg_args.append(cmake_define_arg(
                "%s_DIR" % pkg, entry["pkg_dir"]))
            log("  %s_DIR=%s"
                % (pkg, cmake_fwd_path(
                    entry["pkg_dir"])))
    cfg_args.append(cmake_define_arg(
        "CMAKE_PREFIX_PATH",
        pkg_info["cmake_prefix_path"]))
    log("  CMAKE_PREFIX_PATH=%s"
        % cmake_fwd_prefix(
            pkg_info["cmake_prefix_path"]))
    log("  configure: cmake %s" % " ".join(cfg_args))
    progress("configure", 0, 1, "cmake-configure")
    res["stage_reached"] = "configure"
    rc, out = run_capture(cmake_path, cfg_args,
                          CONFIGURE_TIMEOUT_S,
                          env=dev_env)
    res["configure_rc"] = rc
    log("  configure rc=%s" % rc)
    log_tail(out, 40)
    res["arch_evidence"] += arch_evidence_from(
        out, "configure output")
    res["arch_evidence"] += read_cmake_cache_archs(
        chosen_build_dir)
    res["configure_output_tail"] = tail_text(out)
    if rc != 0:
        res["detail"] = ("cmake configure failed "
                         "(rc=%s); build not attempted"
                         % rc)
        log("  %s" % res["detail"])
        return res
    progress("configure", 1, 1, "ok")
    if deadline_hit():
        res["detail"] = ("soft deadline %ds reached "
                         "after configure; build not "
                         "attempted" % SOFT_DEADLINE_S)
        log("  %s" % res["detail"])
        return res

    cores = os.cpu_count() or 1
    build_args = ["--build", str(chosen_build_dir),
                  "--target"] + TARGETS + ["-j", str(cores)]
    # Cap the build timeout so the build ends no
    # later than the soft overall deadline: what
    # remains until SOFT_DEADLINE_S already
    # reserves VERIFY_RESERVE_S for stage 3 and
    # GPU_STATE_BUDGET_S for the end sample in
    # finish(), keeping RESULT_JSON emission
    # safely under the agent hard cap.
    remaining = SOFT_DEADLINE_S - elapsed()
    build_timeout = int(max(60, min(BUILD_TIMEOUT_S,
                                    remaining)))
    res["build_timeout_s"] = build_timeout
    if build_timeout < 300:
        res["detail"] = (
            "only %ds of build budget remains under "
            "the soft deadline bound; build not "
            "attempted rather than starting a build "
            "that cannot finish" % build_timeout)
        log("  %s" % res["detail"])
        return res
    log("  build: cmake %s (timeout %ds, -j %d)"
        % (" ".join(build_args), build_timeout, cores))
    progress("build", 0, len(TARGETS), "cmake-build")
    res["stage_reached"] = "build"
    rc, out = run_capture(cmake_path, build_args,
                          build_timeout, env=dev_env)
    res["build_rc"] = rc
    log("  build rc=%s" % rc)
    log_tail(out, 40)
    res["arch_evidence"] += arch_evidence_from(
        out, "build output")
    res["build_output_tail"] = tail_text(out)
    res["binaries"] = existing_targets(chosen_build_dir)
    built = [t for t, p in res["binaries"].items() if p]
    log("  binaries present after build: %s"
        % (built or "none"))
    progress("build", len(built), len(TARGETS),
             "built=%d" % len(built))
    if rc is None:
        res["detail"] = (
            "build TIMED OUT after %ds; partial "
            "progress: binaries present = %s; NOT a "
            "success" % (build_timeout, built or "none"))
        log("  %s" % res["detail"])
        return res
    if rc != 0:
        res["detail"] = (
            "cmake --build failed (rc=%s); binaries "
            "present = %s" % (rc, built or "none"))
        log("  %s" % res["detail"])
        return res
    res["ok"] = True
    res["detail"] = ("configure + build rc=0; "
                      "binaries present = %s" % built)
    return res


# ---------------- stage 3: verify ----------------

# Attempt 13: nominal probe chain per binary, in
# order; the first rc=0 probe is that binary's
# successful run evidence and stops its chain.
VERIFY_PROBE_PLAN = {
    "llama-cli": [
        ("--help", VERIFY_HELP_TIMEOUT_S),
        ("--version", VERIFY_VERSION_TIMEOUT_S),
        ("--list-devices",
         VERIFY_LIST_DEVICES_TIMEOUT_S)],
    "llama-speculative": [
        ("--help", VERIFY_HELP_TIMEOUT_S),
        ("--version", VERIFY_VERSION_TIMEOUT_S)],
    "llama-server": [
        ("--help", VERIFY_HELP_TIMEOUT_S),
        ("--version", VERIFY_VERSION_TIMEOUT_S)],
    "llama-bench": [
        ("--help", VERIFY_HELP_TIMEOUT_S),
        ("--version", VERIFY_VERSION_TIMEOUT_S),
        ("--list-devices",
         VERIFY_LIST_DEVICES_TIMEOUT_S)],
}
# Binaries probed for the device listing, in
# order, when no per-binary chain produced one.
VERIFY_DEVICE_PROBE_ORDER = ["llama-cli",
                             "llama-bench"]


def verify_probe_plan(target):
    """The ordered [(flag, nominal_timeout_s)]
    probe plan for one target (pure)."""
    return list(VERIFY_PROBE_PLAN.get(
        target, [("--help", VERIFY_HELP_TIMEOUT_S),
                 ("--version",
                  VERIFY_VERSION_TIMEOUT_S)]))


def _verify_sdk_roots(build_res):
    """Ordered, de-duplicated SDK roots stage 2
    recorded (pure extraction from build_res):
    the verified HIP compiler's SDK root first,
    then every package prefix / package sdk_root
    from cmake_packages and
    cmake_packages_after_init."""
    roots = []
    seen = set()

    def _add(root):
        if not root:
            return
        text = str(root).strip()
        if not text:
            return
        key = text.lower()
        if key in seen:
            return
        seen.add(key)
        roots.append(text)

    hip_compiler = build_res.get("hip_compiler") \
        or {}
    _add(hip_compiler.get("sdk_root"))
    for key in ("cmake_packages_after_init",
                "cmake_packages"):
        pkg_info = build_res.get(key) or {}
        for prefix in pkg_info.get("prefixes") or []:
            _add(prefix)
        packages = pkg_info.get("packages") or {}
        for entry in packages.values():
            if isinstance(entry, dict):
                _add(entry.get("sdk_root"))
    hip_cmake = build_res.get("hip_cmake") or {}
    _add(hip_cmake.get("sdk_root"))
    return roots


def build_verify_env(build_res, bin_dir):
    """Attempt 13: construct the environment the
    stage 3 probes run under. Attempt 12's stage
    3 inherited the agent's environment, which
    has no ROCm SDK bin dir on PATH, so the built
    exes could not resolve the HIP/ROCm runtime
    DLLs that live in the SDK trees. Returns
    (env, info): env starts from os.environ and
    prepends, in order, existence-checked and
    de-duplicated: the build bin dir, the verified
    HIP compiler dir, each recorded SDK root's
    bin and lib/llvm/bin, the bin and
    lib/llvm/bin of every sibling _rocm_sdk_*
    tree beside each recorded root (the runtime
    DLLs ship split across the core / libraries /
    devel trees of one site-packages parent), and
    the dev env's recorded PATH prepend (MSVC /
    Windows SDK bin dirs). HIP_PATH / ROCM_PATH
    are set to the primary (first) SDK root when
    one is recorded. info records every candidate
    checked with its presence, the prepend list
    actually used, and the HIP_PATH / ROCM_PATH
    values set -- the next run's output shows
    exactly what the probes were given."""
    info = {"candidates": [], "path_prepend": [],
            "sdk_roots": [], "compiler_dir": None,
            "hip_path_set": None,
            "rocm_path_set": None}
    candidates = []
    seen = set()

    def _add(path, origin):
        if path is None:
            return
        text = str(path)
        key = text.lower()
        if key in seen:
            return
        seen.add(key)
        candidates.append((text, origin))

    _add(bin_dir, "build-bin-dir")
    hip_compiler = build_res.get("hip_compiler") \
        or {}
    compiler_dir = hip_compiler.get("compiler_dir")
    info["compiler_dir"] = compiler_dir
    _add(compiler_dir, "hip-compiler-dir")
    roots = _verify_sdk_roots(build_res)
    info["sdk_roots"] = roots
    for root in roots:
        rpath = Path(root)
        _add(rpath / "bin", "sdk-root-bin")
        _add(rpath / "lib" / "llvm" / "bin",
             "sdk-root-llvm-bin")
        for tree in POST_INIT_SDK_TREES:
            sibling = rpath.parent / tree
            _add(sibling / "bin",
                 "sdk-sibling-bin:" + tree)
            _add(sibling / "lib" / "llvm" / "bin",
                 "sdk-sibling-llvm-bin:" + tree)
    dev_env_info = build_res.get("dev_env") or {}
    for entry in dev_env_info.get("path_prepend") \
            or []:
        _add(entry, "dev-env-path-prepend")
    prepend = []
    for text, origin in candidates:
        present = Path(text).is_dir()
        info["candidates"].append(
            {"dir": text, "origin": origin,
             "present": bool(present)})
        if present:
            prepend.append(text)
    info["path_prepend"] = prepend
    env = dict(os.environ)
    old_path = env.get("PATH", "")
    env["PATH"] = ";".join(
        prepend + ([old_path] if old_path else []))
    if roots:
        info["hip_path_set"] = roots[0]
        info["rocm_path_set"] = roots[0]
        env["HIP_PATH"] = roots[0]
        env["ROCM_PATH"] = roots[0]
    log("  verify env PATH prepend (%d of %d "
        "candidates present): %s"
        % (len(prepend), len(candidates), prepend))
    log("  verify env HIP_PATH/ROCM_PATH set to: "
        "%s" % info["hip_path_set"])
    return env, info


def parse_device_lines(out):
    """Parse --list-devices output text into
    {device_id_token: name} (pure; the line shape
    is documented on list_devices)."""
    devs = {}
    for line in (out or "").splitlines():
        m = re.match(r"\s*([A-Za-z]+\d+):\s*(.+)",
                     line)
        if m and ("Radeon" in m.group(2)
                  or "Graphics" in m.group(2)):
            devs[m.group(1)] = m.group(2).strip()
    return devs


def successful_probe(attempts):
    """The first attempt with rc=0, or None
    (pure). File existence is not an attempt and
    never counts here."""
    for att in attempts or []:
        if att.get("rc") == 0:
            return att
    return None


def evaluate_verify_evidence(run_evidence,
                             devices):
    """Attempt 13 gate (pure): (ok, detail). ok
    ONLY when every target has a successful run
    probe (run_evidence[target] is an attempt
    dict with rc=0) AND devices names BOTH cards.
    A target whose probes all failed -- or that
    was never probed -- fails by name, with its
    per-probe rc / timed_out summary in the
    detail; a device listing missing a card fails
    naming the card. Nothing here can be
    satisfied by file existence."""
    no_run = []
    for t in TARGETS:
        ev = (run_evidence or {}).get(t)
        if not ev or ev.get("rc") != 0:
            no_run.append(t)
    dev_9070, name_9070 = find_device(
        devices or {}, "9070")
    dev_5700, name_5700 = find_device(
        devices or {}, "5700")
    if no_run:
        return False, (
            "no successful run probe (every probe "
            "rc!=0 / timed out / spawn error) for: "
            "%s; a binary that produces no "
            "successful run evidence fails "
            "verification -- file existence is not "
            "evidence" % ", ".join(no_run))
    if dev_9070 is None or dev_5700 is None:
        missing_cards = []
        if dev_9070 is None:
            missing_cards.append("9070 XT")
        if dev_5700 is None:
            missing_cards.append("5700 XT")
        return False, (
            "--list-devices does not name: %s "
            "(devices seen: %s); both cards must be "
            "named for a pass"
            % (", ".join(missing_cards), devices))
    return True, (
        "all 4 binaries exist, every binary has a "
        "successful run probe rc=0, and "
        "--list-devices names both cards: 9070 "
        "XT=%s (%s), 5700 XT=%s (%s)"
        % (dev_9070, name_9070, dev_5700, name_5700))


def synthetic_verify_test():
    """Offline synthetic test (temp dirs only;
    never called during a build). Proves:
    (1) build_verify_env: the build bin dir comes
        first, the compiler dir / SDK root bin /
        sibling _rocm_sdk_core and
        _rocm_sdk_libraries bin dirs recorded by
        stage 2 are included when present, absent
        candidates are recorded present=False and
        excluded, duplicates collapse, and
        HIP_PATH / ROCM_PATH are set to the
        primary SDK root;
    (2) the probe plan order is --help ->
        --version -> --list-devices for llama-cli
        / llama-bench and --help -> --version for
        the other two;
    (3) the gate: all-run + both cards -> pass;
        one binary with no successful probe ->
        fail naming it (even with both cards
        named); both cards missing -> fail; no
        probes at all (file existence only) ->
        fail for every binary;
    (4) successful_probe picks the FIRST rc=0
        attempt and returns None when none ran
        rc=0 (a timed-out attempt is not a pass).
    Returns (ok, details)."""
    import tempfile
    details = {}
    ok = True
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        bin_dir = base / "build" / "bin"
        bin_dir.mkdir(parents=True)
        sp = base / "site-packages"
        devel = sp / "_rocm_sdk_devel"
        llvm_bin = devel / "lib" / "llvm" / "bin"
        llvm_bin.mkdir(parents=True)
        (devel / "bin").mkdir(parents=True)
        core_bin = sp / "_rocm_sdk_core" / "bin"
        core_bin.mkdir(parents=True)
        libs_bin = (sp / "_rocm_sdk_libraries"
                    / "bin")
        libs_bin.mkdir(parents=True)
        fake_res = {
            "hip_compiler": {
                "sdk_root": str(devel),
                "compiler_dir": str(llvm_bin)},
            "cmake_packages": {
                "prefixes": [str(devel)],
                "packages": {"hip": {
                    "sdk_root": str(devel)}}},
            "dev_env": {"path_prepend": []}}
        env, info = build_verify_env(fake_res,
                                     bin_dir)
        details["prepend"] = info["path_prepend"]
        path_parts = env["PATH"].split(";")
        if not path_parts or path_parts[0] \
                != str(bin_dir):
            ok = False
        for want in (str(llvm_bin),
                     str(devel / "bin"),
                     str(core_bin), str(libs_bin)):
            if want not in info["path_prepend"]:
                ok = False
        if len(info["path_prepend"]) != len(
                set(p.lower() for p
                    in info["path_prepend"])):
            ok = False
        absent = [c for c in info["candidates"]
                  if not c["present"]]
        details["absent_candidates"] = absent
        if not absent:
            ok = False
        if any(c["dir"] in info["path_prepend"]
               for c in absent):
            ok = False
        if env.get("HIP_PATH") != str(devel) \
                or env.get("ROCM_PATH") \
                != str(devel):
            ok = False
        details["hip_path"] = env.get("HIP_PATH")
    plans = {t: [flag for flag, _tmo
                 in verify_probe_plan(t)]
             for t in TARGETS}
    details["plans"] = plans
    if plans["llama-cli"] != ["--help", "--version",
                              "--list-devices"]:
        ok = False
    if plans["llama-bench"] != ["--help",
                                "--version",
                                "--list-devices"]:
        ok = False
    if plans["llama-server"] != ["--help",
                                 "--version"]:
        ok = False
    if plans["llama-speculative"] != ["--help",
                                      "--version"]:
        ok = False
    both = {"ROCm0": "AMD Radeon RX 9070 XT "
                     "(16304 MiB)",
            "ROCm1": "AMD Radeon RX 5700 XT "
                     "(8176 MiB)"}
    good_run = {t: {"probe": "--help", "rc": 0}
                for t in TARGETS}
    gate_ok, _d = evaluate_verify_evidence(
        good_run, both)
    details["gate_all_run_both_cards"] = gate_ok
    if not gate_ok:
        ok = False
    one_bad = dict(good_run)
    one_bad["llama-server"] = None
    gate_bad, detail_bad = \
        evaluate_verify_evidence(one_bad, both)
    details["gate_one_no_run"] = gate_bad
    if gate_bad or "llama-server" not in detail_bad:
        ok = False
    gate_nodev, _d = evaluate_verify_evidence(
        good_run, {})
    details["gate_no_devices"] = gate_nodev
    if gate_nodev:
        ok = False
    gate_fileonly, detail_fileonly = \
        evaluate_verify_evidence({}, both)
    details["gate_file_existence_only"] = \
        gate_fileonly
    if gate_fileonly:
        ok = False
    attempts = [{"probe": "--help", "rc": None,
                 "timed_out": True},
                {"probe": "--version", "rc": 0},
                {"probe": "--list-devices",
                 "rc": 0}]
    first = successful_probe(attempts)
    details["first_success"] = (first or {}).get(
        "probe")
    if not first or first["probe"] != "--version":
        ok = False
    if successful_probe(attempts[:1]) is not None:
        ok = False
    return ok, details


def flag_in_help(help_text, spelling):
    """True if `spelling` appears in the help text as
    a standalone token (start-of-token boundary on
    the left, non-word char or end on the right), so
    e.g. '-m' does not match inside '--model'."""
    pat = r"(?<![\w-])" + re.escape(spelling) + r"(?![\w-])"
    return re.search(pat, help_text) is not None


def pick_flag(help_text, candidates):
    """First candidate spelling verified in the help
    text (token-boundary), or None."""
    for cand in candidates:
        if flag_in_help(help_text, cand):
            return cand
    return None


def list_devices(exe, env=None, timeout_s=None):
    """Parse llama-cli --list-devices into
    {device_id_token: name}. Lines look like
    'ROCm0: AMD Radeon RX 9070 XT (16304 MiB)'.
    Attempt 13: runs under the verify env via
    run_probe (the attempt record is logged);
    returns (rc, devs) as before."""
    if timeout_s is None:
        timeout_s = VERIFY_LIST_DEVICES_TIMEOUT_S
    rec = run_probe(exe, ["--list-devices"],
                    timeout_s, cwd=exe.parent,
                    env=env)
    out = rec["output"]
    log("--- %s --list-devices rc=%s timed_out=%s"
        % (exe.name, rec["rc"], rec["timed_out"]))
    for line in out.splitlines():
        if line.strip():
            log("    %s" % line.rstrip())
    return rec["rc"], parse_device_lines(out)


def find_device(devs, needle):
    for dev_id, name in devs.items():
        if needle in name:
            return dev_id, name
    return None, None


def stage_verify(build_res):
    """Verify the built binaries. Returns a result
    dict; 'ok' follows the verdict rule exactly
    (attempt 13): all 4 binaries exist, EVERY
    binary produces at least one successful run
    probe rc=0 under the verify env (probe chain
    --help -> --version -> --list-devices where
    supported; file existence alone NEVER
    passes), and a --list-devices run names BOTH
    cards. Every probe attempt is recorded with
    rc / timed_out / spawn_error / output tail in
    res["probes"], and the successful probe per
    binary in res["run_evidence"]. All probes
    together are hard-capped at VERIFY_RESERVE_S
    (see the Attempt 13 header note)."""
    log("=== STAGE 3: verify built binaries ===")
    res = {"ok": False, "detail": None,
           "help_rc": {}, "devices": {},
           "spec_flags": {}, "spec_help_lines": [],
           "verify_env": None, "probes": {},
           "run_evidence": {},
           "list_devices_attempts": [],
           "verify_budget_s": VERIFY_RESERVE_S,
           "verify_elapsed_s": 0.0}
    # Attempt 12: binaries are read from the build
    # dir CHOSEN in stage 2 (recorded on build_res),
    # which may be a fresh -fwdN tree, not the base
    # build-rocm-hip tree.
    chosen_dir = Path(build_res.get("build_dir")
                      or BUILD_DIR_HIP)
    res["build_dir"] = str(chosen_dir)
    log("  stage 3 build dir (chosen in stage 2): %s"
        % chosen_dir)
    binaries = {}
    missing = []
    for t in TARGETS:
        p = find_binary(t, chosen_dir)
        if p is None:
            missing.append(t)
        else:
            binaries[t] = p
    log("  binaries: %s"
        % {t: str(p) for t, p in binaries.items()})
    if missing:
        res["detail"] = ("missing binaries: %s; "
                         "verification cannot pass"
                         % ", ".join(missing))
        log("  %s" % res["detail"])
        return res

    # Attempt 13: every probe runs under the
    # constructed verify env (dev-env PATH +
    # ROCm SDK bin dirs), never the agent's bare
    # inherited environment (attempt 12's bug).
    bin_dir = binaries[TARGETS[0]].parent
    verify_env, verify_env_info = build_verify_env(
        build_res, bin_dir)
    res["verify_env"] = verify_env_info

    verify_started = time.time()
    outputs = {}

    def _budget_left():
        return VERIFY_RESERVE_S - (
            time.time() - verify_started)

    def _run_one(target, flag, nominal_timeout,
                 purpose):
        """One budgeted probe; returns the stored
        attempt dict (its full output is also kept
        in `outputs` under (target, flag))."""
        attempts = res["probes"].setdefault(
            target, [])
        left = _budget_left()
        if left < 1:
            att = {"probe": flag, "purpose": purpose,
                   "rc": None, "timed_out": False,
                   "spawn_error": None,
                   "skipped": True,
                   "skip_reason": (
                       "stage 3 budget of %ds spent"
                       % VERIFY_RESERVE_S),
                   "timeout_s": 0, "elapsed_s": 0.0,
                   "output_chars": 0,
                   "output_tail": ""}
            attempts.append(att)
            log("  %s %s SKIPPED (stage 3 budget "
                "spent)" % (target, flag))
            return att
        eff_timeout = int(min(nominal_timeout,
                              max(1, left)))
        rec = run_probe(binaries[target], [flag],
                        eff_timeout,
                        cwd=binaries[target].parent,
                        env=verify_env)
        att = {"probe": flag, "purpose": purpose,
               "rc": rec["rc"],
               "timed_out": rec["timed_out"],
               "spawn_error": rec["spawn_error"],
               "skipped": False,
               "timeout_s": eff_timeout,
               "elapsed_s": rec["elapsed_s"],
               "output_chars": rec["output_chars"],
               "output_tail": tail_text(
                   rec["output"], 1200)}
        attempts.append(att)
        outputs[(target, flag)] = rec["output"]
        log("  %s %s rc=%s timed_out=%s "
            "spawn_error=%s (%d chars, %.2fs of "
            "%ds)"
            % (target, flag, rec["rc"],
               rec["timed_out"], rec["spawn_error"],
               rec["output_chars"], rec["elapsed_s"],
               eff_timeout))
        log_tail(rec["output"], 12)
        return att

    progress("verify", 0, len(TARGETS) + 2, "probes")
    help_texts = {}
    run_evidence = {}
    for i, t in enumerate(TARGETS):
        for flag, nominal in verify_probe_plan(t):
            att = _run_one(t, flag, nominal, "chain")
            if flag == "--help":
                res["help_rc"][t] = att["rc"]
                help_texts[t] = outputs.get(
                    (t, flag), "")
            if att["rc"] == 0:
                break
        ev = successful_probe(res["probes"][t])
        run_evidence[t] = (
            {"probe": ev["probe"], "rc": ev["rc"],
             "timed_out": ev["timed_out"],
             "output_chars": ev["output_chars"]}
            if ev else None)
        progress("verify", i + 1, len(TARGETS) + 2,
                 "%s-run-evidence=%s"
                 % (t, run_evidence[t]["probe"]
                    if run_evidence[t] else "none"))
    res["run_evidence"] = run_evidence

    # Device mapping BY NAME from a --list-devices
    # run (llama-cli first, then llama-bench);
    # indexes are never assumed. A chain may
    # already have produced one; otherwise run the
    # dedicated device probes now. A listing that
    # does not name BOTH cards falls through to
    # the next binary.
    devs = {}
    for t in VERIFY_DEVICE_PROBE_ORDER:
        prior = [a for a in res["probes"].get(t, [])
                 if a["probe"] == "--list-devices"]
        if prior:
            # The chain already ran --list-devices
            # for this binary (as its last fallback);
            # re-running the identical probe would
            # only spend budget twice. Reuse its
            # recorded outcome and fall through to
            # the next binary if it named nothing.
            if prior[-1]["rc"] == 0:
                devs = parse_device_lines(
                    outputs.get((t, "--list-devices"),
                                ""))
            res["list_devices_attempts"].append(
                {"target": t, "source": "chain",
                 "rc": prior[-1]["rc"],
                 "timed_out": prior[-1]["timed_out"],
                 "devices": devs})
        else:
            att = _run_one(
                t, "--list-devices",
                VERIFY_LIST_DEVICES_TIMEOUT_S,
                "devices")
            res["list_devices_attempts"].append(
                {"target": t, "source": "dedicated",
                 "rc": att["rc"],
                 "timed_out": att["timed_out"]})
            if att["rc"] == 0:
                devs = parse_device_lines(
                    outputs.get(
                        (t, "--list-devices"), ""))
                res["list_devices_attempts"][-1][
                    "devices"] = devs
        if devs:
            for line in outputs.get(
                    (t, "--list-devices"),
                    "").splitlines():
                if line.strip():
                    log("    %s" % line.rstrip())
        d9070, _n = find_device(devs, "9070")
        d5700, _n = find_device(devs, "5700")
        if d9070 is not None and d5700 is not None:
            break
    res["devices"] = devs
    dev_9070, name_9070 = find_device(devs, "9070")
    dev_5700, name_5700 = find_device(devs, "5700")
    res["device_9070"] = [dev_9070, name_9070]
    res["device_5700"] = [dev_5700, name_5700]
    log("  9070 XT device (by name): %s (%s)"
        % (dev_9070, name_9070))
    log("  5700 XT device (by name): %s (%s)"
        % (dev_5700, name_5700))
    progress("verify", len(TARGETS) + 1,
             len(TARGETS) + 2, "list-devices")

    # llama-speculative flag spellings for the MTP
    # retry item: token-boundary checked against
    # the built binary's own --help (recorded when
    # a --help run produced text; empty when no
    # --help probe succeeded -- that absence is
    # itself recorded, not hidden), plus the raw
    # spec/draft help lines as direct evidence.
    spec_help = help_texts.get("llama-speculative",
                               "")
    for key, candidates in SPEC_FLAG_CANDIDATES.items():
        found = pick_flag(spec_help, candidates)
        res["spec_flags"][key] = found
        log("  spec flag %-26s -> %s (candidates: %s)"
            % (key, found, ", ".join(candidates)))
    spec_lines = []
    for ln in spec_help.splitlines():
        low = ln.lower()
        if "spec" in low or "draft" in low:
            spec_lines.append(ln.rstrip()[:300])
        if len(spec_lines) >= 60:
            break
    res["spec_help_lines"] = spec_lines
    if spec_lines:
        log("  llama-speculative --help lines "
            "mentioning spec/draft:")
        for ln in spec_lines:
            log("    %s" % ln)
    progress("verify", len(TARGETS) + 2,
             len(TARGETS) + 2, "spec-flags")

    res["verify_elapsed_s"] = round(
        time.time() - verify_started, 2)
    gate_ok, gate_detail = \
        evaluate_verify_evidence(run_evidence, devs)
    res["ok"] = gate_ok
    if gate_ok:
        res["detail"] = gate_detail
    else:
        # Name the failing probes distinctly so
        # the next run's evidence says WHY: per
        # binary, each probe's rc / timed_out /
        # spawn_error, in order.
        summaries = []
        for t in TARGETS:
            if run_evidence.get(t):
                continue
            parts = []
            for a in res["probes"].get(t, []):
                if a.get("skipped"):
                    parts.append("%s skipped "
                                 "(budget)"
                                 % a["probe"])
                else:
                    parts.append(
                        "%s rc=%s timed_out=%s "
                        "spawn_error=%s"
                        % (a["probe"], a["rc"],
                           a["timed_out"],
                           a["spawn_error"]))
            summaries.append("%s [%s]"
                             % (t, "; ".join(parts)))
        res["detail"] = gate_detail
        if summaries:
            res["detail"] += ("; probe evidence: "
                              + " | ".join(summaries))
    log("  %s" % res["detail"])
    return res


# ---------------- main ----------------

def main():
    log("=== LLAMA.CPP FROM-SOURCE BUILD: item 10, "
        "ROCm/HIP backend (build + verify only; no "
        "bench, no MTP run) ===")
    summary = {"item": "10-llama-cpp-build-rocm",
               "status": "not-run", "verdict": None,
               "repo": REPO_URL,
               "src_dir": str(SRC_DIR),
               "build_dir": str(BUILD_DIR_HIP),
               "build_dir_legacy": str(BUILD_DIR),
               "targets": TARGETS,
               "date": time.strftime("%Y-%m-%d")}

    # ---- stage 0a: LM Studio gate (fail-closed) ----
    progress("gate", 0, TOTAL_STEPS, "lm-studio-gate")
    lm_status, lm_detail = lm_loaded_models()
    if lm_status != "clear":
        summary["status"] = ("aborted"
                             if lm_status == "loaded"
                             else "blocked")
        summary["verdict"] = (
            "not-built: LM Studio gate: %s: %s"
            % (lm_status, lm_detail))
        log("ABORT: %s" % summary["verdict"])
        summary["gpu_state_start"] = None
        summary["gpu_state_end"] = None
        summary["elapsed_s"] = round(elapsed(), 1)
        emit_result(summary)
        return 0
    log("  LM Studio gate: clear (no model loaded)")
    progress("gate", 1, TOTAL_STEPS, "lm-gate-clear")

    # ---- stage 0b: env header + GPU state start ----
    adapters = registry_display_adapters()
    env = print_env_header(adapters)
    summary["env_adapters"] = adapters
    summary["hipcc"] = env["hipcc"]
    summary["torch_probes"] = env["torch_probes"]
    summary["disk_free_gb"] = env["disk_free_gb"]
    summary["cpu_cores"] = env["cpu_cores"]
    gpu_start = log_gpu_state("start")
    progress("env", 2, TOTAL_STEPS, "env-header-done")

    git_exe = shutil.which("git")
    if not git_exe:
        summary["status"] = "blocked"
        summary["verdict"] = ("not-built: git NOT "
                              "FOUND on PATH at runtime")
        log("ABORT: %s" % summary["verdict"])
        return finish(summary, gpu_start)
    rc, out = run_capture(git_exe, ["--version"],
                          TOOL_TIMEOUT_S)
    summary["git"] = {"path": git_exe, "rc": rc,
                      "version_line": first_line(out)}
    log("  git: %s (--version rc=%s: %s)"
        % (git_exe, rc, first_line(out)))
    if rc != 0:
        summary["status"] = "blocked"
        summary["verdict"] = ("not-built: git "
                              "--version failed (rc=%s)"
                              % rc)
        log("ABORT: %s" % summary["verdict"])
        return finish(summary, gpu_start)

    # ---- stage 1: clone / reuse ----
    ok, clone_info = stage_clone(git_exe)
    summary["clone"] = clone_info
    progress("clone", 3, TOTAL_STEPS,
             "commit=%s" % clone_info.get("commit"))
    if not ok:
        summary["status"] = "blocked"
        summary["verdict"] = ("not-built: stage 1 "
                              "failed closed: %s"
                              % clone_info.get("detail"))
        log("ABORT: %s" % summary["verdict"])
        return finish(summary, gpu_start)
    if deadline_hit():
        summary["status"] = "blocked"
        summary["verdict"] = (
            "not-built: soft deadline %ds reached "
            "after clone (commit %s); configure/build "
            "not attempted"
            % (SOFT_DEADLINE_S, clone_info.get("commit")))
        log("ABORT: %s" % summary["verdict"])
        return finish(summary, gpu_start)

    # ---- stage 2: configure + build ----
    build_res = stage_build(adapters,
                            env["hipcc"].get("path"),
                            env["hipcc"])
    summary["build"] = build_res
    # Attempt 12: the top-level build_dir follows
    # the directory actually chosen in stage 2.
    if build_res.get("build_dir"):
        summary["build_dir"] = build_res["build_dir"]
    progress("build", 4, TOTAL_STEPS,
             "build-ok=%s" % build_res["ok"])
    if not build_res["ok"]:
        summary["status"] = "partial"
        summary["verdict"] = ("not-built: stage 2: %s"
                              % build_res.get("detail"))
        log("ABORT: %s" % summary["verdict"])
        return finish(summary, gpu_start)
    if deadline_hit():
        present = [t for t, p in
                   build_res.get("binaries", {}).items()
                   if p]
        summary["status"] = "partial"
        summary["verdict"] = (
            "partial: built but NOT verified: soft "
            "deadline %ds reached after build; "
            "verification skipped; binaries present "
            "= %s" % (SOFT_DEADLINE_S,
                      present or "none"))
        log("ABORT: %s" % summary["verdict"])
        return finish(summary, gpu_start)

    # ---- stage 3: verify ----
    verify_res = stage_verify(build_res)
    summary["verify"] = verify_res
    progress("verify", 5, TOTAL_STEPS,
             "verify-ok=%s" % verify_res["ok"])
    if verify_res["ok"]:
        summary["status"] = "done"
        summary["verdict"] = (
            "built + verified: llama.cpp %s built "
            "from source (HIP/ROCm, Ninja, archs %s) "
            "at commit %s; %s. Speculative flag "
            "spellings recorded for the MTP retry: "
            "--spec-type=%s, draft-mtp value=%s, "
            "--model-draft=%s / -md=%s"
            % (", ".join(TARGETS),
               build_res.get("hip_archs_passed"),
               clone_info.get("commit"),
               verify_res["detail"],
               verify_res["spec_flags"].get("spec_type"),
               verify_res["spec_flags"].get(
                   "spec_type_value_draft_mtp"),
               verify_res["spec_flags"].get(
                   "model_draft_long"),
               verify_res["spec_flags"].get(
                   "model_draft_short")))
    else:
        summary["status"] = "partial"
        summary["verdict"] = ("partial: built but "
                              "NOT verified: %s"
                              % verify_res.get("detail"))
    progress("done", 6, TOTAL_STEPS, summary["status"])
    return finish(summary, gpu_start)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        import traceback
        traceback.print_exc()
        try:
            emit_result({
                "item": "10-llama-cpp-build-rocm",
                "status": "blocked",
                "verdict": ("not-built: unhandled "
                            "exception in main; see "
                            "traceback in the log")})
        except Exception:
            print("RESULT_JSON status=blocked "
                  "verdict=not-built: unhandled "
                  "exception and emit failed",
                  flush=True)
        sys.exit(0)
