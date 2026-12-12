"""Create a public repository and push with the locally saved Git credential."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import urllib.request
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", default="szbaxl")
    parser.add_argument("--repository", default="brep-transformer-cad-demo")
    args = parser.parse_args()
    if not all(
        re.fullmatch(r"[A-Za-z0-9_.-]+", value)
        for value in [args.owner, args.repository]
    ):
        raise ValueError("Invalid repository destination")
    env = os.environ.copy()
    env.update(GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never")
    proxies = urllib.request.getproxies()
    http = requests.Session()
    http.trust_env = False
    http.proxies.update({k: v for k, v in proxies.items() if k in ("http", "https")})
    http.mount("https://", HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1)))
    for scheme in ["http", "https"]:
        if scheme in proxies:
            env[scheme.upper() + "_PROXY"] = proxies[scheme]

    def git(*commands, **kwargs):
        return subprocess.run(
            ["git", *commands], cwd=ROOT, env=env, text=True, **kwargs
        )

    if (
        Path(
            git(
                "rev-parse", "--show-toplevel", capture_output=True, check=True
            ).stdout.strip()
        ).resolve()
        != ROOT
    ):
        raise RuntimeError("The project must be an independent Git repository")
    if git("status", "--porcelain", capture_output=True, check=True).stdout.strip():
        raise RuntimeError("Commit the reviewed files before publishing")
    credential = git(
        "credential",
        "fill",
        input=f"protocol=https\nhost=github.com\nusername={args.owner}\n\n",
        capture_output=True,
        check=True,
        timeout=30,
    )
    values = dict(
        line.split("=", 1) for line in credential.stdout.splitlines() if "=" in line
    )
    token = values.get("password")
    if not token:
        raise RuntimeError("No saved GitHub credential found")

    def request(path, payload=None):
        response = http.request(
            "POST" if payload is not None else "GET",
            "https://api.github.com" + path,
            json=payload,
            headers={
                "Authorization": "Bearer " + token,
                "Accept": "application/vnd.github+json",
                "Content-Type": "application/json",
                "User-Agent": "cadseq-publisher",
            },
            timeout=40,
        )
        response.raise_for_status()
        return response.json()

    if request("/user")["login"].lower() != args.owner.lower():
        raise RuntimeError("Saved credential belongs to a different account")
    repo_path = f"/repos/{args.owner}/{args.repository}"
    try:
        repository = request(repo_path)
    except requests.HTTPError as error:
        if error.response.status_code != 404:
            raise
        repository = request(
            "/user/repos",
            {
                "name": args.repository,
                "private": False,
                "description": "B-Rep face graphs and Transformer CAD planning practice: executable sketch/extrude programs, controlled experiments and a real-data audit",
                "auto_init": False,
            },
        )
    expected = f"https://github.com/{args.owner}/{args.repository}.git"
    if repository["clone_url"].lower() != expected.lower() or repository["private"]:
        raise RuntimeError("Destination is not the expected public repository")
    origin = git("remote", "get-url", "origin", capture_output=True)
    if origin.returncode == 0 and origin.stdout.strip().lower() != expected.lower():
        raise RuntimeError("Existing origin differs from the requested destination")
    if origin.returncode != 0:
        git("remote", "add", "origin", expected, check=True)
    git("push", "-u", "origin", "main", check=True, timeout=180)
    local = git("rev-parse", "HEAD", capture_output=True, check=True).stdout.strip()
    commit = request(repo_path + "/commits/main")
    if local != commit["sha"]:
        raise RuntimeError("Remote commit differs from local HEAD")
    print(
        json.dumps(
            {
                "repository": repository["html_url"],
                "private": repository["private"],
                "verified_commit": local,
                "author_login": (commit.get("author") or {}).get("login"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
