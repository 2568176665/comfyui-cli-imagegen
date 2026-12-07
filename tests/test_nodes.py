import contextlib
import io as stdio
import json
import math
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from nodes import CLIImageGenerator, _antigravity_artifact, _model_options, _split_args


class NodeTests(unittest.TestCase):
    def test_schema_and_cache(self):
        schema = CLIImageGenerator.GET_SCHEMA()
        self.assertEqual(schema.node_id, "CLIImageGenerator")
        self.assertEqual(schema.display_name, "CLI 图像生成器 (CLI Image Generator)")
        self.assertEqual([item.display_name for item in schema.inputs],
                         ["提示词", "超时时间（秒）", "参考图", "附加参数", "保留临时文件", "调用工具", "自定义代理模型名称", "选择代理模型"])
        self.assertEqual([item.display_name for item in schema.outputs], ["图像", "执行日志"])
        self.assertTrue(math.isnan(CLIImageGenerator.fingerprint_inputs()))

    @patch("nodes.shutil.which", return_value="codex.exe")
    @patch("nodes.subprocess.run")
    def test_batch_stdin_nested_output_and_cleanup(self, run, which):
        captured = {}

        def simulate(command, **kwargs):
            captured.update(command=command, kwargs=kwargs)
            output = Path(command[command.index("-C") + 1])
            captured["temp"] = output.parent
            references = [Path(command[i + 1]) for i, arg in enumerate(command) if arg == "-i"]
            self.assertEqual(len(references), 2)
            self.assertTrue(all(path.is_file() for path in references))
            self.assertEqual(Image.open(references[1]).getpixel((0, 0)), (255, 255, 255))
            (output / "nested").mkdir()
            Image.new("RGBA", (2, 3), (255, 128, 0, 255)).save(output / "nested" / "result.png")
            return subprocess.CompletedProcess(command, 0, "out", "err")

        run.side_effect = simulate
        references = torch.stack((torch.zeros((2, 2, 3)), torch.ones((2, 2, 3))))
        result = CLIImageGenerator.execute("line 1\n特殊 & text", 7, references, '-m "test model"')
        image, log = result.result
        self.assertEqual(tuple(image.shape), (1, 3, 2, 3))
        self.assertEqual(image.dtype, torch.float32)
        np.testing.assert_allclose(image[0, 0, 0].numpy(), [1, 128 / 255, 0])
        self.assertEqual(log, "outerr")
        self.assertEqual(captured["command"][-1], "-")
        self.assertIn("line 1\n特殊 & text", captured["kwargs"]["input"])
        self.assertEqual(captured["kwargs"]["timeout"], 7)
        self.assertFalse(captured["kwargs"]["shell"])
        self.assertFalse(captured["temp"].exists())

    @patch("nodes.shutil.which", return_value="codex.exe")
    @patch("nodes.subprocess.run")
    def test_failures_include_logs_and_cleanup(self, run, which):
        for failure, expected in [
            (subprocess.CompletedProcess([], 2, "stdout", "stderr"), "code 2"),
            (subprocess.CompletedProcess([], 0, "stdout", "stderr"), "no image"),
            (subprocess.TimeoutExpired([], 1, output=b"stdout", stderr=b"stderr"), "timed out"),
        ]:
            with self.subTest(expected=expected):
                paths = []
                def simulate(command, **kwargs):
                    paths.append(Path(command[command.index("-C") + 1]).parent)
                    if isinstance(failure, Exception):
                        raise failure
                    return failure
                run.side_effect = simulate
                with contextlib.redirect_stdout(stdio.StringIO()), self.assertRaises(RuntimeError) as error:
                    CLIImageGenerator.execute("test", 1)
                self.assertIn(expected, str(error.exception))
                self.assertIn("stdoutstderr", str(error.exception))
                self.assertFalse(paths[0].exists())

    def test_windows_extra_args_preserve_paths(self):
        with patch("nodes.os.name", "nt"):
            self.assertEqual(_split_args(r'-m "my model" --config "C:\some path\file"'),
                             ["-m", "my model", "--config", r"C:\some path\file"])

    @patch("nodes.shutil.which", return_value="agy.exe")
    @patch("nodes.subprocess.run")
    def test_antigravity_model_and_reference(self, run, which):
        def simulate(command, **kwargs):
            self.assertEqual(command[0:2], ["agy.exe", "--settings"])
            permissions = json.loads(command[2])["permissions"]["allow"]
            self.assertEqual(permissions, [f"read_file({(kwargs['cwd'].parent / 'input').as_posix()})",
                                           f"read_file({kwargs['cwd'].as_posix()})",
                                           f"write_file({kwargs['cwd'].as_posix()})"])
            self.assertEqual(kwargs["cwd"], kwargs["cwd"].resolve())
            self.assertEqual(command[3:6], ["--model", "chosen-model", "-p"])
            self.assertEqual(kwargs["stdin"], subprocess.DEVNULL)
            self.assertIn("特殊提示词", command[-1])
            reference = kwargs["cwd"].parent / "input" / "reference_0.png"
            self.assertTrue(reference.is_file())
            self.assertIn(str(reference), command[-1])
            Image.new("RGB", (1, 1)).save(kwargs["cwd"] / "result.png")
            return subprocess.CompletedProcess(command, 0, "ok", "")
        run.side_effect = simulate
        image, log = CLIImageGenerator.execute("特殊提示词", 10, torch.zeros((1, 1, 1, 3)),
                                               provider="antigravity", model="chosen-model").result
        which.assert_called_once_with("agy")
        self.assertEqual(tuple(image.shape), (1, 1, 1, 3))
        self.assertEqual(log, "ok")

    @patch("nodes.shutil.which", return_value="codex.exe")
    @patch("nodes.subprocess.run")
    def test_codex_model_argument(self, run, which):
        def simulate(command, **kwargs):
            self.assertEqual(command[command.index("--model") + 1], "chosen-model")
            Image.new("RGB", (1, 1)).save(kwargs["cwd"] / "result.png")
            return subprocess.CompletedProcess(command, 0, "", "")
        run.side_effect = simulate
        CLIImageGenerator.execute("test", 10, model="chosen-model")

    def test_model_options_exclude_codex_agent_models(self):
        options = _model_options()
        self.assertFalse(any(option.startswith("codex:") for option in options))
        self.assertIn("antigravity: gemini-4-hydrogen-low", options)

    @patch("nodes.shutil.which", return_value="codex.exe")
    @patch("nodes.subprocess.run")
    def test_model_selection_and_custom_override(self, run, which):
        def simulate(command, **kwargs):
            Image.new("RGB", (1, 1)).save(kwargs["cwd"] / "result.png")
            return subprocess.CompletedProcess(command, 0, "", "")
        run.side_effect = simulate
        CLIImageGenerator.execute("test", 10, model_choice="codex: selected")
        command = run.call_args.args[0]
        self.assertEqual(command[command.index("--model") + 1], "selected")
        CLIImageGenerator.execute("test", 10, model="custom", model_choice="antigravity: other")
        command = run.call_args.args[0]
        self.assertEqual(command[command.index("--model") + 1], "custom")
        with self.assertRaisesRegex(ValueError, "does not match"):
            CLIImageGenerator.execute("test", 10, model_choice="antigravity: other")
        with self.assertRaisesRegex(ValueError, "not the image generation model"):
            CLIImageGenerator.execute("test", 10, model="gpt-image-2")

    def test_antigravity_artifact_is_new_and_in_brain(self):
        with tempfile.TemporaryDirectory() as home, patch("nodes.Path.home", return_value=Path(home)):
            folder = Path(home) / ".gemini" / "antigravity-cli" / "brain" / "session"
            folder.mkdir(parents=True)
            artifact = folder / "generated image.jpg"
            Image.new("RGB", (2, 2)).save(artifact)
            uri = artifact.as_uri()
            self.assertEqual(_antigravity_artifact(f"![result]({uri})", artifact.stat().st_mtime_ns), artifact.resolve())
            self.assertIsNone(_antigravity_artifact(uri, artifact.stat().st_mtime_ns + 1))
            other = Path(home) / "other.jpg"
            Image.new("RGB", (1, 1)).save(other)
            self.assertIsNone(_antigravity_artifact(other.as_uri(), 0))
            second = folder / "second.jpg"
            Image.new("RGB", (1, 1)).save(second)
            self.assertIsNone(_antigravity_artifact(uri + " " + second.as_uri(), 0))

    @patch("nodes.shutil.which", return_value="codex.exe")
    @patch("nodes.subprocess.run")
    def test_inaccessible_output_uses_matching_session_original(self, run, which):
        thread_id = "01a24f53-7d4d-77d3-9ace-fb21ea4c511d"
        real_open = Image.open
        with tempfile.TemporaryDirectory() as home, patch.dict("os.environ", {"CODEX_HOME": home}):
            original_dir = Path(home) / "generated_images" / thread_id
            original_dir.mkdir(parents=True)
            original = original_dir / "original.png"
            Image.new("RGB", (2, 2), "red").save(original)

            def simulate(command, **kwargs):
                self.assertIn("--json", command)
                shutil.copyfile(original, kwargs["cwd"] / "result.png")
                return subprocess.CompletedProcess(command, 0,
                    '{"type":"thread.started","thread_id":"' + thread_id + '"}\n', "")

            def open_image(path, *args, **kwargs):
                if Path(path).name == "result.png":
                    raise PermissionError("sandbox file")
                return real_open(path, *args, **kwargs)

            run.side_effect = simulate
            with patch("nodes.Image.open", side_effect=open_image), contextlib.redirect_stdout(stdio.StringIO()) as printed:
                image, log = CLIImageGenerator.execute("test", 10).result
            self.assertEqual(tuple(image.shape), (1, 2, 2, 3))
            self.assertIn("using Codex original", printed.getvalue())
            self.assertIn(thread_id, log)

    @patch("nodes.shutil.which", return_value="codex.exe")
    @patch("nodes.subprocess.run")
    def test_inaccessible_output_without_session_match_fails(self, run, which):
        def simulate(command, **kwargs):
            Image.new("RGB", (1, 1)).save(kwargs["cwd"] / "result.png")
            return subprocess.CompletedProcess(command, 0, '{"type":"thread.started","thread_id":"../other"}', "")
        run.side_effect = simulate
        with patch("nodes.Image.open", side_effect=PermissionError("denied")), self.assertRaisesRegex(RuntimeError, "no uniquely matching"):
            CLIImageGenerator.execute("test", 10)

    @patch("nodes.shutil.which", return_value="codex.exe")
    @patch("nodes.subprocess.run")
    def test_keep_temp_on_failure(self, run, which):
        paths = []
        def simulate(command, **kwargs):
            paths.append(Path(command[command.index("-C") + 1]).parent)
            return subprocess.CompletedProcess(command, 1, "", "failure")
        run.side_effect = simulate
        try:
            with contextlib.redirect_stdout(stdio.StringIO()) as printed, self.assertRaises(RuntimeError):
                CLIImageGenerator.execute("test", 1, keep_temp=True)
            self.assertTrue(paths[0].is_dir())
            self.assertIn(str(paths[0]), printed.getvalue())
        finally:
            if paths:
                shutil.rmtree(paths[0])

    @patch("nodes.shutil.which", return_value="agy.exe")
    @patch("nodes.subprocess.run", return_value=subprocess.CompletedProcess([], 1, "", "invalid model"))
    def test_cleanup_failure_does_not_hide_cli_error(self, run, which):
        paths = []
        real_rmtree = shutil.rmtree
        def fail_cleanup(path):
            paths.append(path)
            raise PermissionError("directory in use")
        try:
            with patch("nodes.shutil.rmtree", side_effect=fail_cleanup), contextlib.redirect_stdout(stdio.StringIO()) as printed:
                with self.assertRaisesRegex(RuntimeError, "invalid model"):
                    CLIImageGenerator.execute("test", 1, provider="antigravity")
            self.assertIn("directory in use", printed.getvalue())
        finally:
            for path in paths:
                real_rmtree(path)


if __name__ == "__main__":
    unittest.main()
