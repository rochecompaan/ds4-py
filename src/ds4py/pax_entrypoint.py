"""Start Pax with ds4py branding before its first welcome is printed."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic_ai_pax.__main__ import main as pax_main
from pydantic_ai_pax.ui.rendering import theme, welcome
from pyfiglet import Figlet
from rich.text import Text

if TYPE_CHECKING:
    from rich.console import Console


def print_banner(console: Console) -> None:
    """Print ds4py with Pax's Figlet treatment and terminal-width fallback."""
    banner = Figlet(font="ansi_shadow", width=200).renderText("ds4py")
    with theme.branded():
        if console.width < max(map(len, banner.splitlines())):
            console.print("ds4py", style=theme.LOGO)
            return
        for index, line in enumerate(banner.splitlines()):
            console.print(Text(line, style=theme.BANNER[min(index // 2, 2)]))


def main() -> None:
    """Install ds4py branding, then run Pax's normal import-light entrypoint."""
    welcome.print_banner = print_banner  # ty: ignore[invalid-assignment] - Pax has no banner hook; replace it before startup.
    pax_main()


if __name__ == "__main__":
    main()
