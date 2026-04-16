import os
from pathlib import Path
from typing import Dict, List, Optional, Set

from dotenv import load_dotenv
from github import Auth, Github
from github.ContentFile import ContentFile
from github.GithubException import GithubException
from github.Repository import Repository

try:
    from src.embedder import embed_and_store_code_chunks, prepare_code_chunks_for_embedding
except ModuleNotFoundError:
    from embedder import embed_and_store_code_chunks, prepare_code_chunks_for_embedding


load_dotenv()


CODE_FILE_EXTENSIONS: Set[str] = {
    ".c",
    ".cpp",
    ".cs",
    ".css",
    ".go",
    ".hpp",
    ".h",
    ".html",
    ".java",
    ".js",
    ".jsx",
    ".kt",
    ".kts",
    ".php",
    ".py",
    ".rb",
    ".rs",
    ".scala",
    ".sh",
    ".sql",
    ".swift",
    ".ts",
    ".tsx",
    ".vue",
}


def _read_token_from_dotenv_file(dotenv_path: str = ".env") -> Optional[str]:
    """Support both standard KEY=value and KEY:\"value\" entries."""
    env_file = Path(dotenv_path)
    if not env_file.exists():
        return None

    for line in env_file.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        if stripped.startswith("GITHUB_ACCESS_TOKEN="):
            return stripped.split("=", 1)[1].strip().strip("\"'")

        if stripped.startswith("GITHUB_ACCESS_TOKEN:"):
            return stripped.split(":", 1)[1].strip().strip("\"'")

    return None


def get_github_client() -> Github:
    """Create an authenticated GitHub client for higher rate limits."""
    token = os.getenv("GITHUB_ACCESS_TOKEN") or _read_token_from_dotenv_file()
    if not token:
        raise ValueError(
            "Missing GITHUB_ACCESS_TOKEN. Add it to your .env file to access "
            "your GitHub account and use authenticated rate limits."
        )

    return Github(auth=Auth.Token(token))


def list_authenticated_user_repos() -> List[str]:
    """Return repos visible to the authenticated GitHub user."""
    github_client = get_github_client()
    return [repo.full_name for repo in github_client.get_user().get_repos()]


def _repo_full_name_from_input(repo_name_or_url: str) -> str:
    if repo_name_or_url.startswith("http://") or repo_name_or_url.startswith("https://"):
        cleaned = repo_name_or_url.rstrip("/")
        if cleaned.endswith(".git"):
            cleaned = cleaned[:-4]
        parts = cleaned.split("/")
        if len(parts) < 2:
            raise ValueError(f"Invalid GitHub repo URL: {repo_name_or_url}")
        return "/".join(parts[-2:])

    return repo_name_or_url


def _is_whitelisted_code_file(file_path: str) -> bool:
    return Path(file_path).suffix.lower() in CODE_FILE_EXTENSIONS


def _collect_code_files(
    repo: Repository,
    path: str = "",
) -> List[Dict[str, str]]:
    """Recursively download whitelisted code files as text via the GitHub API."""
    code_files: List[Dict[str, str]] = []
    contents = repo.get_contents(path)

    if not isinstance(contents, list):
        contents = [contents]

    for item in contents:
        if item.type == "dir":
            code_files.extend(_collect_code_files(repo, item.path))
            continue

        if item.type != "file" or not _is_whitelisted_code_file(item.path):
            continue

        file_item = repo.get_contents(item.path)
        if isinstance(file_item, list) or not isinstance(file_item, ContentFile):
            continue

        code_files.append(
            {
                "filename": item.path,
                "content": file_item.decoded_content.decode("utf-8", errors="replace"),
            }
        )

    return code_files


def filter_whitelisted_code_files(files: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """Keep only files whose extension appears in the code-file whitelist."""
    return [file_info for file_info in files if _is_whitelisted_code_file(file_info["filename"])]


def get_code_files_from_github_repo(repo_name_or_url: str) -> List[Dict[str, str]]:
    """Download whitelisted code files as text without cloning the repository."""
    github_client = get_github_client()
    repo_full_name = _repo_full_name_from_input(repo_name_or_url)

    try:
        repo = github_client.get_repo(repo_full_name)
    except GithubException as exc:
        raise ValueError(f"Could not access GitHub repository '{repo_full_name}'.") from exc

    return _collect_code_files(repo)


if __name__ == "__main__":
    target_repo = "https://github.com/lydtechconsulting/kafka-transactions"
    files = get_code_files_from_github_repo(target_repo)
    print(f"Whitelisted code file count: {len(files)}")
    chunks = prepare_code_chunks_for_embedding(files)
    print(f"Chunk count for embedding: {len(chunks)}")
    embedded_chunks = embed_and_store_code_chunks(files, repo_name=_repo_full_name_from_input(target_repo))
    print(f"Stored embedding count: {len(embedded_chunks)}")
