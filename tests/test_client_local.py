"""Local execution spine tests: lf.run / LocalClient.run isomorphism, in-memory
SimulationSpec relative-path resolution (zero /tmp leaks), numba thread clamping
and restore, and real port_parallel > 1 CPU subprocess fan-out."""

from __future__ import annotations

import glob
import inspect
import os
import tempfile

import numba
import pytest

import lightening_fdtd as lf
from lightening_fdtd.client.local import LocalClient
from lightening_fdtd.config import ExecutionConfig, load_spec
from lightening_fdtd.engine import doctor, runner


@pytest.fixture()
def tiny_spec(tmp_path):
    return doctor._selftest_spec(str(tmp_path))


def _tmp_leaks():
    root = tempfile.gettempdir()
    return set(glob.glob(os.path.join(root, "lfdtd_spec_*"))) | set(
        glob.glob(os.path.join(root, "lfdtd_exec_*"))
    )


def test_run_signatures_isomorphic():
    sig_lf = inspect.signature(lf.run)
    sig_lc = inspect.signature(LocalClient().run)
    assert list(sig_lf.parameters) == list(sig_lc.parameters)
    for name, p in sig_lf.parameters.items():
        q = sig_lc.parameters[name]
        assert p.kind == q.kind and p.default == q.default, name


def test_in_memory_spec_relative_paths_zero_temp(tmp_path, monkeypatch):
    spec_path = doctor._selftest_spec(str(tmp_path / "model"))
    spec = load_spec(spec_path)
    assert spec.base_dir == str(tmp_path / "model")
    monkeypatch.chdir(tmp_path)  # cwd != spec dir
    before = _tmp_leaks()
    out = str(tmp_path / "runs")
    res = lf.run(
        spec,
        out,
        ports=["p1"],
        execution=ExecutionConfig(threads=1),
        allow_unconverged=True,
        verbose=lambda *a: None,
    )
    assert len(res) == 1 and res[0]["injected"] == "p1"
    assert os.path.isfile(os.path.join(out, "r10_p1", "result.json"))
    assert _tmp_leaks() == before  # zero temp spec writes


def test_in_memory_spec_default_base_dir_is_cwd(tmp_path, monkeypatch):
    spec_path = doctor._selftest_spec(str(tmp_path))
    spec = load_spec(spec_path)
    fresh = lf.SimulationSpec.model_validate(spec.model_dump(by_alias=True))
    assert fresh.base_dir == os.getcwd()
    monkeypatch.chdir(tmp_path)
    assert fresh.resolve("layout/straight.gds") == str(tmp_path / "layout" / "straight.gds")
    explicit = lf.SimulationSpec(base_dir=str(tmp_path), **spec.model_dump(by_alias=True))
    assert explicit.base_dir == str(tmp_path)


@pytest.mark.parametrize("entry", ["sdk", "client"])
def test_port_parallel_fanout_real_subprocesses(tiny_spec, tmp_path, entry):
    spec = load_spec(tiny_spec)
    before = _tmp_leaks()
    out = str(tmp_path / f"runs_{entry}")
    execution = ExecutionConfig(threads=2, port_parallel=2)
    run = lf.run if entry == "sdk" else LocalClient().run
    res = run(spec, out, execution=execution, allow_unconverged=True, verbose=lambda *a: None)
    assert isinstance(res, list) and len(res) == 2
    assert {d["injected"] for d in res} == {"p1", "p2"}
    assert os.path.isfile(os.path.join(out, "summary.json"))
    for pid in ("p1", "p2"):
        assert os.path.isfile(os.path.join(out, f"r10_{pid}", "result.json"))
    assert _tmp_leaks() == before  # fan-out temp spec auto-cleaned


def test_port_parallel_clamped_to_port_count(tiny_spec, tmp_path):
    out = str(tmp_path / "runs")
    res = lf.run(
        tiny_spec,
        out,
        ports=["p1"],
        execution=ExecutionConfig(threads=1, port_parallel=8),
        allow_unconverged=True,
        verbose=lambda *a: None,
    )
    assert len(res) == 1  # 1 port -> in-process, no fan-out


def _under_converged_spec(tmp_path):
    """Tiny spec whose fields cannot decay in t_after -> E6002 without allow_unconverged."""
    import json

    path = doctor._selftest_spec(str(tmp_path))
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    d["numerics"]["t_after"] = 0.5
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f)
    return path


@pytest.mark.parametrize("par", [1, 2])
def test_strict_convergence_guard_identical_in_both_modes(tmp_path, par):
    path = _under_converged_spec(tmp_path / f"m{par}")
    with pytest.raises(lf.LfdtdError) as ei:
        lf.run(
            path,
            str(tmp_path / f"runs{par}"),
            execution=ExecutionConfig(threads=2, port_parallel=par),
            strict=True,
            verbose=lambda *a: None,
        )
    assert ei.value.code == "E6002"


@pytest.mark.parametrize(
    "mutate,code",
    [
        (lambda d: None, "E1003"),  # unknown port via ports=['nope']
        (lambda d: d["grid"]["mesh"].update(res=7.0), "E3004"),  # illegal res
        # off-grid port: explain() rejects the res before check_ports, so E3004
        (lambda d: d["ports"][0].update(pos=-1.987), "E3004"),
    ],
)
def test_input_error_code_parity_across_modes(tmp_path, mutate, code):
    import json

    base = doctor._selftest_spec(str(tmp_path / "base"))
    with open(base, encoding="utf-8") as f:
        d = json.load(f)
    mutate(d)
    bad = str(tmp_path / "bad.json")
    with open(bad, "w", encoding="utf-8") as f:
        json.dump(d, f)
    ports = ["nope"] if code == "E1003" else None
    for par in (1, 2):
        out = str(tmp_path / f"runs_{code}_{par}")
        with pytest.raises(lf.LfdtdError) as ei:
            lf.run(
                bad,
                out,
                ports=ports,
                execution=ExecutionConfig(threads=2, port_parallel=par),
                verbose=lambda *a: None,
            )
        assert ei.value.code == code, (par, ei.value.code)
        # fan-out must fail in the parent before any port is simulated
        assert not os.path.isdir(out) or not any(n.startswith("r10_") for n in os.listdir(out))


def test_fanout_children_speak_the_parent_language(tmp_path):
    path = _under_converged_spec(tmp_path)
    lines = []
    with lf.use_locale("zh-CN"), pytest.raises(lf.LfdtdError) as ei:
        lf.run(
            path,
            str(tmp_path / "runs"),
            execution=ExecutionConfig(threads=2, port_parallel=2),
            strict=True,
            verbose=lambda *a: lines.append(" ".join(str(x) for x in a)),
        )
    assert ei.value.code == "E6002"
    assert any("\u4e00" <= ch <= "\u9fff" for ch in ei.value.message)
    # child console output (pumped with [port] prefixes) is Chinese too
    assert any("\u4e00" <= ch <= "\u9fff" for line in lines for ch in line), lines


def _provenance(out, pid="p1"):
    import json

    job = os.path.join(out, f"r10_{pid}")
    with open(os.path.join(job, "result.json"), encoding="utf-8") as f:
        res = json.load(f)
    with open(os.path.join(job, "spec.json"), encoding="utf-8") as f:
        frozen = f.read()
    return res["provenance"]["project_sha256"], frozen


def test_fanout_provenance_matches_inprocess_file_spec(tmp_path):
    path = doctor._selftest_spec(str(tmp_path))
    out1 = str(tmp_path / "runs1")
    out2 = str(tmp_path / "runs2")
    lf.run(
        path,
        out1,
        ports=["p1"],
        execution=ExecutionConfig(threads=1),
        allow_unconverged=True,
        verbose=lambda *a: None,
    )
    lf.run(
        path,
        out2,
        execution=ExecutionConfig(threads=2, port_parallel=2),
        allow_unconverged=True,
        verbose=lambda *a: None,
    )
    sha1, frozen1 = _provenance(out1)
    sha2, frozen2 = _provenance(out2)
    assert sha1 == sha2 and sha1  # hash of the user's file, not a temp rewrite
    assert frozen1 == frozen2
    assert "layout/straight.gds" in frozen2  # relative paths preserved


def test_fanout_provenance_matches_inprocess_memory_spec(tmp_path, monkeypatch):
    import json

    path = doctor._selftest_spec(str(tmp_path / "model"))
    with open(path, encoding="utf-8") as f:
        spec_dict = json.load(f)
    # truly file-less spec: no source path, base_dir defaults to cwd
    spec = lf.SimulationSpec.model_validate(spec_dict)
    monkeypatch.chdir(tmp_path / "model")
    out1 = str(tmp_path / "runs1")
    out2 = str(tmp_path / "runs2")
    lf.run(
        spec,
        out1,
        ports=["p1"],
        execution=ExecutionConfig(threads=1),
        allow_unconverged=True,
        verbose=lambda *a: None,
    )
    lf.run(
        spec,
        out2,
        execution=ExecutionConfig(threads=2, port_parallel=2),
        allow_unconverged=True,
        verbose=lambda *a: None,
    )
    sha1, frozen1 = _provenance(out1)
    sha2, frozen2 = _provenance(out2)
    assert sha1 == sha2 == ""  # in-memory specs have no source-file hash in either mode
    assert frozen1 == frozen2


def test_worker_args_builder_forwards_every_run_flag():
    from lightening_fdtd.config import KernelConfig
    from lightening_fdtd.engine.executor import worker_args

    execution = ExecutionConfig(
        backend="cpu", threads=4, port_parallel=2, mode_procs=2, plots=["s_parameters"]
    )
    kernel = KernelConfig(precision="float64", dft_decim=2)
    args = worker_args(
        "spec.json",
        "out",
        "p1",
        execution,
        kernel,
        allow_unconverged=True,
        strict=True,
        res=12.0,
        base_dir="/base",
    )
    joined = " ".join(args)
    assert "--strict" in args
    assert "--allow-unconverged" in args
    assert "--ports p1" in joined
    assert "--backend cpu" in joined
    assert "--precision float64" in joined
    assert "--mode-procs 2" in joined
    assert "--plots s_parameters" in joined
    assert "--res 12.0" in joined
    assert "--base-dir /base" in joined
    assert "--kernel" in args
    assert "--no-summary" in args
    # defaults: no flags leaked when unset
    plain = worker_args(
        "s", "o", "p1", ExecutionConfig(), KernelConfig(), allow_unconverged=False, strict=False
    )
    assert "--strict" not in plain
    assert "--allow-unconverged" not in plain
    assert "--res" not in plain
    assert "--base-dir" not in plain
    # F10: a default-reliant override forwards the FULL resolved kernel, so the
    # child cannot rebuild a different config from the spec (exclude_unset would
    # send {} for KernelConfig() and silently drop fast_mode etc.).
    import json

    full = worker_args(
        "s", "o", "p1", ExecutionConfig(), KernelConfig(), allow_unconverged=False, strict=False
    )
    payload = json.loads(full[full.index("--kernel") + 1])
    assert "fast_mode" in payload
    assert payload == KernelConfig().model_dump(mode="json")


def test_fanout_default_reliant_kernel_override_parity(tmp_path):
    # spec sets fast_mode=False; caller passes KernelConfig() (fast_mode default
    # True). Both modes must run the override's fast_mode=True, not the spec's.
    import json

    path = doctor._selftest_spec(str(tmp_path))
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    d["numerics"]["fast_mode"] = False
    d["numerics"]["t_after"] = 5.0
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f)
    override = lf.KernelConfig()  # fast_mode=True by default, nothing explicitly set
    modes = {}
    for par in (1, 2):
        out = str(tmp_path / f"runs{par}")
        lf.run(
            path,
            out,
            ports=["p1"] if par == 1 else None,
            execution=ExecutionConfig(threads=2, port_parallel=par),
            kernel=override,
            allow_unconverged=True,
            verbose=lambda *a: None,
        )
        with open(os.path.join(out, "r10_p1", "result.json"), encoding="utf-8") as f:
            modes[par] = json.load(f)["provenance"]["config"]["kernel"]["fast_mode"]
    assert modes[1] is True and modes[2] is True, modes


@pytest.mark.parametrize("threads", [1, 64])
def test_run_enforces_and_restores_numba_threads(tiny_spec, tmp_path, monkeypatch, threads):
    calls = []
    seen = {}
    orig_set = numba.set_num_threads
    orig_job = runner.run_job

    def spy_set(n):
        calls.append(n)
        return orig_set(n)

    def spy_job(b, inject, job_dir, **kw):
        seen["during"] = numba.get_num_threads()
        return orig_job(b, inject, job_dir, **kw)

    monkeypatch.setattr(numba, "set_num_threads", spy_set)
    monkeypatch.setattr(runner, "run_job", spy_job)
    before = numba.get_num_threads()
    lf.run(
        tiny_spec,
        str(tmp_path / "runs"),
        ports=["p1"],
        execution=lf.ExecutionConfig(threads=threads),
        allow_unconverged=True,
        verbose=lambda *a: None,
    )
    enforced = max(1, min(threads, numba.config.NUMBA_NUM_THREADS))
    assert seen["during"] == enforced
    assert calls == [enforced, before]  # applied, then restored
    assert numba.get_num_threads() == before


def test_threads_restored_on_in_run_failure(tmp_path, monkeypatch):
    # E6002 is raised inside run_all (after numba threads are set): the finally
    # block must restore the caller's thread count.
    path = _under_converged_spec(tmp_path)
    calls = []
    orig_set = numba.set_num_threads
    monkeypatch.setattr(numba, "set_num_threads", lambda n: (calls.append(n), orig_set(n))[1])
    before = numba.get_num_threads()
    with pytest.raises(lf.LfdtdError) as ei:
        lf.run(
            path,
            str(tmp_path / "runs"),
            execution=lf.ExecutionConfig(threads=1),
            strict=True,
            verbose=lambda *a: None,
        )
    assert ei.value.code == "E6002"
    assert numba.get_num_threads() == before
    assert calls == [1, before]


def test_unknown_port_fails_fast_before_thread_plumbing(tiny_spec, tmp_path, monkeypatch):
    # Parent pre-validation rejects unknown ports before runner.run_all engages
    # the numba pool: nothing is set, so nothing needs restoring.
    calls = []
    orig_set = numba.set_num_threads
    monkeypatch.setattr(numba, "set_num_threads", lambda n: (calls.append(n), orig_set(n))[1])
    before = numba.get_num_threads()
    with pytest.raises(lf.LfdtdError) as ei:
        lf.run(
            tiny_spec,
            str(tmp_path / "runs"),
            ports=["nope"],
            execution=lf.ExecutionConfig(threads=1),
            verbose=lambda *a: None,
        )
    assert ei.value.code == "E1003"
    assert numba.get_num_threads() == before
    assert calls == []


# ---- auto mode_procs (nf >= 8) ----------------------------------------------
def _prepared_selftest(tmp_path, exec_cfg):
    from lightening_fdtd.config import kernel_config_from_spec
    from lightening_fdtd.model import assembler

    spec = load_spec(doctor._selftest_spec(str(tmp_path)))
    return assembler.prepare(
        spec, cfg=kernel_config_from_spec(spec), exec=exec_cfg, warn=lambda s: None
    )


def test_auto_mode_procs_multiprocessing_nf8_fast(tmp_path, monkeypatch):
    # selftest band has nf=9 >= 8 and fast_mode=True: with mode_procs=None the
    # runner must fan the port-mode solve out to >1 process.
    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    b = _prepared_selftest(tmp_path / "auto", lf.ExecutionConfig(mode_procs=None))
    seen = []
    orig = runner._modes_solve

    def spy(plan, idx, nproc=1, **kw):
        seen.append(nproc)
        return orig(plan, idx, nproc=nproc, **kw)

    monkeypatch.setattr(runner, "_modes_solve", spy)
    runner._port_modes(b, str(tmp_path / "cache"), lambda *a: None)
    assert seen == [min(16, 16 // 4, 9)]
    assert seen[0] > 1
    assert b._mode_procs_effective == seen[0]


def test_explicit_mode_procs_1_stays_single_process(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    b = _prepared_selftest(tmp_path / "one", lf.ExecutionConfig(mode_procs=1))
    seen = []
    orig = runner._modes_solve

    def spy(plan, idx, nproc=1, **kw):
        seen.append(nproc)
        return orig(plan, idx, nproc=nproc, **kw)

    monkeypatch.setattr(runner, "_modes_solve", spy)
    runner._port_modes(b, str(tmp_path / "cache"), lambda *a: None)
    assert seen == [1]


def test_explicit_source_mode_procs_wins_over_auto(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    path = doctor._selftest_spec(str(tmp_path / "src3"))
    import json

    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    d["excitation"]["source"]["mode_procs"] = 3
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f)
    from lightening_fdtd.model import assembler

    spec = load_spec(path)
    b = assembler.prepare(spec, exec=lf.ExecutionConfig(mode_procs=None), warn=lambda s: None)
    seen = []
    orig = runner._modes_solve

    def spy(plan, idx, nproc=1, **kw):
        seen.append(nproc)
        return orig(plan, idx, nproc=nproc, **kw)

    monkeypatch.setattr(runner, "_modes_solve", spy)
    runner._port_modes(b, str(tmp_path / "cache"), lambda *a: None)
    assert seen == [3]


def test_worker_args_forwards_explicit_mode_procs_1():
    from lightening_fdtd.config import KernelConfig
    from lightening_fdtd.engine.executor import worker_args

    args = worker_args(
        "s",
        "o",
        "p1",
        ExecutionConfig(mode_procs=1),
        KernelConfig(),
        allow_unconverged=False,
        strict=False,
    )
    assert "--mode-procs 1" in " ".join(args)
    auto = worker_args(
        "s",
        "o",
        "p1",
        ExecutionConfig(),
        KernelConfig(),
        allow_unconverged=False,
        strict=False,
    )
    assert "--mode-procs" not in auto


# ---- effective runtime metadata ---------------------------------------------
def test_result_records_effective_precision_threads_mode_procs(tiny_spec, tmp_path):
    import json

    out = str(tmp_path / "runs")
    lf.run(
        tiny_spec,
        out,
        ports=["p1"],
        execution=ExecutionConfig(threads=64),
        allow_unconverged=True,
        verbose=lambda *a: None,
    )
    with open(os.path.join(out, "r10_p1", "result.json"), encoding="utf-8") as f:
        run = json.load(f)["run"]
    # CPU is float64-only regardless of the spec's float32 default
    assert run["precision"] == "float64"
    assert run["gpu_dtype"] is None
    # threads recorded as the clamped effective numba pool, not the request
    assert run["threads"] == str(max(1, min(64, numba.config.NUMBA_NUM_THREADS)))
    assert isinstance(run["mode_procs"], int) and run["mode_procs"] >= 1


# ---- pulse_mode default lumerical -------------------------------------------
def _pulse_spec(tmp_path, auto_shutoff, pulse_mode=None):
    import json

    path = doctor._selftest_spec(str(tmp_path))
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    d["numerics"]["auto_shutoff"] = auto_shutoff
    if pulse_mode is not None:
        d["excitation"]["source"]["pulse_mode"] = pulse_mode
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f)
    return load_spec(path)


def test_auto_shutoff_on_produces_exact_lumerical_pulse(tmp_path):
    import numpy as np

    from lightening_fdtd.model import assembler

    spec = _pulse_spec(tmp_path / "on", True)  # band [0.625, 2/3] reference
    b = assembler.prepare(spec, warn=lambda s: None)
    ov = getattr(b.pulse, "override", None)
    assert ov is not None and ov["from"] == "lumerical"
    # Lumerical relation: w = 7.14*(fmax-fmin)/df = 7.14, t0 = 33.71/7.14*w
    np.testing.assert_allclose(ov["w"], 7.14, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ov["t0"], 33.71, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(b.pulse.w, ov["w"], rtol=1e-12)
    np.testing.assert_allclose(b.pulse.t0, ov["t0"], rtol=1e-12)


def test_auto_shutoff_off_leaves_project_pulse_unchanged(tmp_path):
    import numpy as np

    from lightening_fdtd.engine._kernels.sources import GaussianPulse
    from lightening_fdtd.model import assembler

    spec = _pulse_spec(tmp_path / "off", 0.0)
    b = assembler.prepare(spec, warn=lambda s: None)
    assert getattr(b.pulse, "override", None) is None
    fcen = float(0.5 * (spec.band.f[0] + spec.band.f[1]))
    ref = GaussianPulse(fcen, spec.source.fwidth / (2 * np.pi), cutoff=spec.source.cutoff)
    np.testing.assert_allclose(b.pulse.w, ref.w, rtol=1e-14)
    np.testing.assert_allclose(b.pulse.t0, ref.t0, rtol=1e-14)
    t = np.linspace(0.0, float(ref.t_end), 64)
    np.testing.assert_allclose(b.pulse(t), ref(t), rtol=1e-14, atol=1e-14)


def test_pulse_mode_project_pins_envelope_even_with_shutoff(tmp_path):
    from lightening_fdtd.model import assembler

    spec = _pulse_spec(tmp_path / "pin", True, pulse_mode="project")
    b = assembler.prepare(spec, warn=lambda s: None)
    assert getattr(b.pulse, "override", None) is None


# ---- R4: run path skips the throwaway deep solve; source fan-out is pinned ----
def test_run_inprocess_prepares_deep_false(tmp_path, monkeypatch):
    from lightening_fdtd.model import assembler

    seen = {}
    orig = assembler.prepare

    def spy(proj, *a, **kw):
        seen["deep"] = kw.get("deep", True)
        return orig(proj, *a, **kw)

    monkeypatch.setattr(assembler, "prepare", spy)
    lf.run(
        doctor._selftest_spec(str(tmp_path)),
        str(tmp_path / "runs"),
        ports=["p1"],
        execution=ExecutionConfig(threads=1),
        allow_unconverged=True,
        verbose=lambda *a: None,
    )
    assert seen["deep"] is False
    # explicit validate --deep keeps the expensive hint
    rep = LocalClient().validate(doctor._selftest_spec(str(tmp_path / "v")), deep=True)
    assert rep["ok"] is True


def test_source_mode_procs_fanout_applies_blas_env_ctx(tmp_path, monkeypatch):
    import json

    from lightening_fdtd.engine._kernels import modes3d

    path = doctor._selftest_spec(str(tmp_path))
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    d["excitation"]["source"]["mode_procs"] = 2
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f)
    seen = {}
    orig = modes3d.mode_source_data

    def spy(*a, **kw):
        seen["env_ctx"] = kw.get("env_ctx")
        seen["bootstrap"] = kw.get("worker_bootstrap")
        return orig(*a, **kw)

    monkeypatch.setattr(modes3d, "mode_source_data", spy)
    lf.run(
        path,
        str(tmp_path / "runs"),
        ports=["p1"],
        execution=ExecutionConfig(threads=1),
        allow_unconverged=True,
        verbose=lambda *a: None,
    )
    assert seen["env_ctx"] is not None
    assert seen["bootstrap"] is not None
