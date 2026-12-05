import argparse
import asyncio
from getpass import getpass

from sqlalchemy import select

from auth import hash_password
from database import AsyncSessionLocal, init_db
from models import User

ROLES = ("nurse", "doctor", "official")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a SENTINEL user with an interactively entered password."
    )
    parser.add_argument("--username", required=True)
    parser.add_argument("--full-name", required=True)
    parser.add_argument("--role", required=True, choices=ROLES)
    parser.add_argument("--facility")
    parser.add_argument("--county")
    return parser.parse_args()


async def create_user(args: argparse.Namespace, password: str) -> None:
    await init_db()
    async with AsyncSessionLocal() as db:
        existing = await db.execute(select(User).where(User.username == args.username))
        if existing.scalar_one_or_none() is not None:
            raise ValueError(f"Username already exists: {args.username}")

        db.add(
            User(
                username=args.username,
                password_hash=hash_password(password),
                full_name=args.full_name,
                role=args.role,
                facility=args.facility,
                county=args.county,
                is_active=True,
            )
        )
        await db.commit()


def main() -> None:
    args = parse_args()
    args.username = args.username.strip()
    args.full_name = args.full_name.strip()
    if not args.username or len(args.username) > 50:
        raise SystemExit("Username must contain 1 to 50 characters.")
    if not args.full_name or len(args.full_name) > 100:
        raise SystemExit("Full name must contain 1 to 100 characters.")
    if args.facility is not None and len(args.facility) > 100:
        raise SystemExit("Facility must not exceed 100 characters.")
    if args.county is not None and len(args.county) > 50:
        raise SystemExit("County must not exceed 50 characters.")

    password = getpass("Password (12-72 UTF-8 bytes): ")
    confirmation = getpass("Confirm password: ")
    if password != confirmation:
        raise SystemExit("Passwords do not match.")
    password_length = len(password.encode("utf-8"))
    if password_length < 12 or password_length > 72:
        raise SystemExit("Password must contain between 12 and 72 UTF-8 bytes.")

    asyncio.run(create_user(args, password))
    print(f"Created user: {args.username}")


if __name__ == "__main__":
    main()
