#!/usr/bin/env python3
"""Manage WebUI users in the SQLite auth database."""

import argparse
import getpass
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from backend.config import Settings
from backend.security import Security


def password_arg(value):
    if value:
        return value
    first = getpass.getpass("password: ")
    second = getpass.getpass("repeat: ")
    if first != second:
        sys.exit("ERROR: passwords do not match")
    return first


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("add")
    p.add_argument("username")
    p.add_argument("--role", choices=["user", "admin"], default="user")
    p.add_argument("--password", help="omit to prompt")

    p = sub.add_parser("passwd")
    p.add_argument("username")
    p.add_argument("--password", help="omit to prompt")

    p = sub.add_parser("disable")
    p.add_argument("username")

    p = sub.add_parser("enable")
    p.add_argument("username")

    sub.add_parser("list")

    args = parser.parse_args()
    settings = Settings.from_env()
    security = Security(settings)

    try:
        if args.cmd == "add":
            user = security.create_user(args.username, password_arg(args.password), args.role)
            print(f"created {user.username} role={user.role} root={user.root}")
        elif args.cmd == "passwd":
            security.set_password(args.username, password_arg(args.password))
            print(f"password updated: {args.username}")
        elif args.cmd == "disable":
            security.set_disabled(args.username, True)
            print(f"disabled: {args.username}")
        elif args.cmd == "enable":
            security.set_disabled(args.username, False)
            print(f"enabled: {args.username}")
        elif args.cmd == "list":
            print(f"db: {settings.db_path}")
            for user in security.list_users():
                state = "disabled" if user["disabled"] else "active"
                print(
                    f"{user['username']:20s} {user['role']:5s} {state:8s} "
                    f"created={user['created_at']} last_login={user['last_login'] or '-'}"
                )
    except ValueError as exc:
        sys.exit(f"ERROR: {exc}")


if __name__ == "__main__":
    main()
