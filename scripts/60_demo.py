"""Launch the local SafeDocument demo with installed model bundles.

Run from the repository root. Models and published metrics are loaded by
safedoc.app.models. Public sharing requires an explicit CLI opt-in.
"""

import argparse
from importlib.resources import files
from pathlib import Path

from safedoc.app.demo import build_app
from safedoc.app.models import load_choices


def main() -> int:
    """Launch Gradio with the local model menu and return its exit status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", default="minilm", choices=["minilm", "bge-small"])
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Create a public link")
    args = parser.parse_args()
    choices = load_choices(Path("models"), args.encoder)
    print("Available models:", ", ".join(choices))
    build_app(choices).launch(
        server_port=args.port,
        share=args.share,
        inbrowser=False,
        css=files("safedoc.app").joinpath("demo.css").read_text(encoding="utf-8"),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
