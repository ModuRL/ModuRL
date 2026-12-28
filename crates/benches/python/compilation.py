"""Inductor compilation is allowed in warmup, never in a reported timing."""

import torch


class CompileUnavailable(RuntimeError):
    pass


class Compilation:
    def __init__(self):
        self.graphs = 0
        self.measuring = False

    def check_toolchain(self, device):
        from torch._inductor.cpp_builder import get_cpp_compiler
        from torch.utils._triton import has_triton

        if device.type == "cuda" and not has_triton():
            raise CompileUnavailable("PyTorch Inductor requires CUDA-compatible Triton")
        if device.type in ("cpu", "cuda"):
            try:
                get_cpp_compiler()
            except (OSError, RuntimeError) as error:
                raise CompileUnavailable(str(error)) from error

    def backend(self, graph, inputs):
        if self.measuring:
            raise CompileUnavailable("Inductor requested a new graph during measurement")
        self.graphs += 1
        return torch._inductor.compile(graph, inputs)

    def method(self, model, name="forward"):
        setattr(model, name, self.function(getattr(model, name)))

    def function(self, function):
        return torch.compile(function, backend=self.backend, fullgraph=True, dynamic=False)


def run_with_compilation(mode, device, run):
    if mode == "off":
        return run(None), dict(fusion="eager", python_compile=mode, compiled_graphs=0)

    from torch._dynamo import config as dynamo_config
    from torch._dynamo.exc import FailOnRecompileLimitHit, TorchDynamoException
    from torch._functorch import config as aot_config
    from torch._inductor.exc import CppCompileError, InvalidCxxCompiler

    compiler = Compilation()
    try:
        compiler.check_toolchain(device)
        with dynamo_config.patch(suppress_errors=False, fail_on_recompile_limit_hit=True), \
                aot_config.patch(force_non_lazy_backward_lowering=True):
            result = run(compiler)
        if not compiler.graphs:
            raise CompileUnavailable("warmup did not compile any graphs")
    except (CompileUnavailable, TorchDynamoException, FailOnRecompileLimitHit,
            CppCompileError, InvalidCxxCompiler) as error:
        reason = f"{type(error).__name__}: {error}"
    else:
        from torch._inductor import config as inductor_config

        return result, dict(fusion="torch.compile: inductor", python_compile=mode,
                            compiled_graphs=compiler.graphs, autotuning={
                                name: getattr(inductor_config, name)
                                for name in ("max_autotune", "max_autotune_gemm", "max_autotune_pointwise")
                            })
    return run(None), dict(fusion="eager (compile unavailable)", python_compile=mode,
                           compiled_graphs=0, compile_error=reason)


def configure_tf32(device, matmul):
    enabled = device.type == "cuda"
    torch.backends.cuda.matmul.allow_tf32 = enabled and matmul
    torch.backends.cudnn.allow_tf32 = enabled
    if not enabled:
        return None
    return dict(matmul=torch.backends.cuda.matmul.allow_tf32,
                convolution=torch.backends.cudnn.allow_tf32)
