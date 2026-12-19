#!/home/manish/isoquant_agent/.venv/bin/python
"""Django management utility for the isoquant BANKNIFTY web backend."""
import os
import sys


def main():
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "isoquant_django.settings")
    try:
        from django.core.management import execute_from_command_line
    except ImportError as exc:
        raise ImportError(
            "Could not import Django. Activate the project venv "
            "(source /home/manish/isoquant_agent/.venv/bin/activate) first."
        ) from exc
    execute_from_command_line(sys.argv)


if __name__ == "__main__":
    main()
