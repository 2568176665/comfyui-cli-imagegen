from .nodes import CLIImageGenerator

NODE_CLASS_MAPPINGS = {"CLIImageGenerator": CLIImageGenerator}
NODE_DISPLAY_NAME_MAPPINGS = {"CLIImageGenerator": "CLI 图像生成器 (CLI Image Generator)"}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
