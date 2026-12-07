import os
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from comfy_api.latest import io


def _split_args(value):
    args = shlex.split(value, posix=os.name != "nt")
    if os.name == "nt":
        args = [arg[1:-1] if len(arg) >= 2 and arg[0] == arg[-1] and arg[0] in "\"'" else arg for arg in args]
    return args


def _log_text(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value or ""


class CLIImageGenerator(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="CLIImageGenerator", display_name="CLI 图像生成器 (CLI Image Generator)", category="image",
            inputs=[
                io.String.Input("prompt", display_name="提示词", multiline=True),
                io.Int.Input("timeout", display_name="超时时间（秒）", default=180, min=1),
                io.Image.Input("reference_image", display_name="参考图", optional=True),
                io.String.Input("extra_args", display_name="附加参数", default="", optional=True),
                io.Boolean.Input("keep_temp", display_name="保留临时文件", default=False, optional=True),
            ],
            outputs=[io.Image.Output(display_name="图像"), io.String.Output(display_name="执行日志")],
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("nan")

    @classmethod
    def execute(cls, prompt, timeout, reference_image=None, extra_args="", keep_temp=False):
        executable = shutil.which("codex")
        if not executable:
            raise RuntimeError("Cannot find codex on PATH. Install Codex CLI and restart ComfyUI.")

        temp_dir = Path(tempfile.mkdtemp(prefix="comfyui_cli_imagegen_"))
        try:
            input_dir = temp_dir / "input"
            output_dir = temp_dir / "output"
            input_dir.mkdir()
            output_dir.mkdir()
            command = [executable, "exec", "--enable", "image_generation", "--skip-git-repo-check",
                       "--ephemeral", "-s", "workspace-write", "-C", str(output_dir)]
            command.extend(_split_args(extra_args))
            if reference_image is not None:
                for index, image in enumerate(reference_image):
                    pixels = np.clip(image.detach().cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
                    path = input_dir / f"reference_{index}.png"
                    Image.fromarray(pixels).save(path)
                    command.extend(["-i", str(path)])
            command.append("-")
            full_prompt = (f"{prompt}\n\nSave the final generated image as a PNG file "
                           "inside the current working directory.")
            try:
                result = subprocess.run(command, input=full_prompt, capture_output=True, text=True,
                                        encoding="utf-8", errors="replace", timeout=timeout, shell=False)
            except subprocess.TimeoutExpired as exc:
                log = _log_text(exc.stdout) + _log_text(exc.stderr)
                message = f"Codex timed out after {timeout} seconds.\n{log}"
                print(message, flush=True)
                raise RuntimeError(message) from exc
            except OSError as exc:
                raise RuntimeError(f"Could not start Codex: {exc}") from exc

            log = result.stdout + result.stderr
            if result.returncode:
                message = f"Codex exited with code {result.returncode}.\n{log}"
                print(message, flush=True)
                raise RuntimeError(message)
            images = [path for path in output_dir.rglob("*")
                      if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}]
            if not images:
                message = f"Codex exited successfully but generated no image in {output_dir}.\n{log}"
                print(message, flush=True)
                raise RuntimeError(message)
            with Image.open(max(images, key=lambda path: path.stat().st_mtime_ns)) as image:
                pixels = np.array(image.convert("RGB"), dtype=np.float32) / 255.0
            return io.NodeOutput(torch.from_numpy(pixels).unsqueeze(0), log)
        finally:
            if keep_temp:
                print(f"CLI Image Generator temporary directory: {temp_dir}", flush=True)
            else:
                shutil.rmtree(temp_dir)
