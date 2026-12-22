"""The workspace-scoped ``view_image`` capability for stock and Pax agents.

Composed only when the live engine reports a complete native vision encoder.
The tool reads through ``RunContext.workspace`` so read-only and workspace
policy is never bypassed, and it returns a real ``BinaryImage`` tool result.
"""

from __future__ import annotations

from typing import override

from pydantic_ai import Tool
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import BinaryImage
from pydantic_ai.tools import RunContext  # noqa: TC002 - Tool resolves the takes_ctx annotation via get_type_hints at runtime.
from pydantic_ai.toolsets import FunctionToolset

from ds4py.media import MAX_IMAGE_BYTES, media_type_for_path, validate_image_bytes


class ViewImage(AbstractCapability[object]):
    """A workspace-scoped ``view_image`` tool returning a real image result.

    Reads through ``RunContext.workspace`` so read-only and workspace-scoping
    policy holds; the file is only read when the model calls the tool.
    """

    async def _view_image(self, ctx: RunContext[object], path: str) -> BinaryImage:
        """Read a PNG or JPEG image file from the workspace for the model to see.

        The path is resolved and read through the harness workspace, so read-only
        and workspace-scoping policy holds. Only PNG and JPEG files are accepted.
        """
        media_type = media_type_for_path(path)
        data = await ctx.workspace.read_bytes(path)
        if not isinstance(data, bytes):
            raise TypeError("the workspace returned a non-bytes payload")
        if len(data) > MAX_IMAGE_BYTES:
            from ds4py.errors import VisionUnsupported  # noqa: PLC0415 - Local import keeps this module dependency-light.

            raise VisionUnsupported(f"image exceeds the {MAX_IMAGE_BYTES}-byte limit")
        validate_image_bytes(data, media_type)
        return BinaryImage(data=data, media_type=media_type)

    @override
    def get_toolset(self) -> FunctionToolset[object]:
        return FunctionToolset(
            [
                Tool(
                    self._view_image,
                    name="view_image",
                    description="Read a PNG or JPEG image file from the workspace and return it as an image the model can see.",
                    takes_ctx=True,
                )
            ],
            strict=True,
            id="view-image",
        )


__all__ = ["ViewImage"]
