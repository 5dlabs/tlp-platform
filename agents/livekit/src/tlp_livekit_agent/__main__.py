"""CLI entrypoint for Contender A (LiveKit voice agent)."""

from livekit.agents import cli

from tlp_livekit_agent.agent import create_server


def main() -> None:
    cli.run_app(create_server())


if __name__ == "__main__":
    main()
