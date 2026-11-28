#!/usr/bin/env python3
"""공개 — 08_release/를 HuggingFace(모델)와 GitHub(코드)에 올린다. (과제 지시 PLAN_261127에 따라 에이전트가 실행, D-01)

순서(MANIFEST 권장): ① HF 모델 리포 생성·업로드 → ② 자리표시자 채우기(build_release.py 재실행) → ③ GitHub 리포 생성·푸시 → ④ HF 카드 갱신
인증: HF는 환경변수 HF_TOKEN, GitHub은 gh CLI 로그인. 토큰 값은 어디에도 기록하지 않는다.
사용: python scripts/publish.py --hf-repo shareit/Qnexa-Eval --gh-repo jdy-brf/Qnexa-Eval --version v2.3 [--note ...] [--tag v2.3 --release-notes notes.md] [--private]
--tag를 주면 GitHub 태그·릴리스와 HF 태그를 같은 이름으로 만든다(이미 있으면 건너뛴다).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from kocef.common import WORKDIR  # noqa: E402


def sh(*cmd, cwd=None, check=True):
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=cwd, check=check, text=True, capture_output=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-repo", required=True)
    ap.add_argument("--gh-repo", required=True)
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--author-name", default="Qnexa-Eval")
    ap.add_argument("--author-email", default="noreply@users.noreply.github.com")
    ap.add_argument("--version", default="v2", help="커밋 메시지에 적을 판정 모델 버전")
    ap.add_argument("--note", default="", help="커밋 메시지 본문(변경 요약)")
    ap.add_argument("--tag", default=None, help="GitHub 태그·릴리스와 HF 태그 이름(예: v2.3)")
    ap.add_argument("--release-notes", default=None, help="GitHub 릴리스 본문 파일(마크다운)")
    a = ap.parse_args()
    from huggingface_hub import HfApi
    api = HfApi()
    gh_url = f"https://github.com/{a.gh_repo}"
    # ②(먼저 채우고 올린다) 자리표시자 채운 패키지 다시 만들기
    r = subprocess.run([sys.executable, str(CODE / "scripts" / "build_release.py"), "--hf-repo", a.hf_repo, "--github-url", gh_url])
    if r.returncode != 0:
        sys.exit("공개 패키지 자동 검사 실패 — 올리지 않는다")
    rel = WORKDIR / "08_release"
    # ① HF 모델
    api.create_repo(a.hf_repo, repo_type="model", private=a.private, exist_ok=True)
    api.upload_folder(repo_id=a.hf_repo, folder_path=str(rel / "huggingface" / "model"), repo_type="model",
                      commit_message=f"Qnexa-Eval {a.version}: LoRA adapters (conv/doc, experiments/lodo), calibration, model card",
                      commit_description=a.note or None)
    print("HF:", f"https://huggingface.co/{a.hf_repo}")
    # ③ GitHub
    gh = rel / "github"
    if not (gh / ".git").exists():
        sh("git", "init", "-b", "main", cwd=gh)
    sh("git", "config", "user.name", a.author_name, cwd=gh)
    sh("git", "config", "user.email", a.author_email, cwd=gh)
    sh("git", "add", "-A", cwd=gh)
    msg = (f"Qnexa-Eval {a.version} — 한국어 상담 응대 4차원 평가 프레임워크\n\n" + (a.note + "\n\n" if a.note else "")
           + "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>")
    sh("git", "commit", "-m", msg, cwd=gh, check=False)
    exists = subprocess.run(["gh", "repo", "view", a.gh_repo], capture_output=True).returncode == 0
    if not exists:
        sh("gh", "repo", "create", a.gh_repo, "--private" if a.private else "--public", "--description",
           "Qnexa-Eval (KoCEF): 한국어 상담 응대를 정확도·관련성·일관성·근거성 4차원으로 채점하고, 채점기를 '우리 기관에서 믿어도 되는가'부터 진단하는 프레임워크")
    remotes = sh("git", "remote", cwd=gh).stdout.split()
    if "origin" not in remotes:
        sh("git", "remote", "add", "origin", f"https://github.com/{a.gh_repo}.git", cwd=gh)
    sh("gh", "auth", "setup-git")
    out = sh("git", "push", "-u", "origin", "main", cwd=gh, check=False)
    print(out.stdout[-2000:], out.stderr[-2000:])
    if out.returncode != 0:
        sys.exit("GitHub push 실패")
    print("GitHub:", gh_url)
    # ④ HF 카드 갱신(이미 GitHub 주소가 채워진 카드) — 변경이 없으면 HF가 무시
    api.upload_file(path_or_fileobj=str(rel / "huggingface" / "model" / "README.md"), path_in_repo="README.md", repo_id=a.hf_repo,
                    commit_message="model card: link GitHub")
    # ⑤ 태그·릴리스 — 같은 이름으로 GitHub(태그 + 릴리스)와 HF(태그)를 고정한다
    if a.tag:
        tags = sh("git", "tag", "--list", a.tag, cwd=gh).stdout.split()
        if a.tag not in tags:
            sh("git", "tag", "-a", a.tag, "-m", f"Qnexa-Eval {a.version}", cwd=gh)
        sh("git", "push", "origin", a.tag, cwd=gh, check=False)
        if subprocess.run(["gh", "release", "view", a.tag, "-R", a.gh_repo], capture_output=True).returncode != 0:
            cmd = ["gh", "release", "create", a.tag, "-R", a.gh_repo, "--title", f"Qnexa-Eval {a.version}", "--verify-tag"]
            cmd += ["--notes-file", a.release_notes] if a.release_notes else ["--notes", a.note or f"Qnexa-Eval {a.version}"]
            out = sh(*cmd, check=False)
            print(out.stdout[-1000:], out.stderr[-1000:])
        if a.tag not in [t.name for t in api.list_repo_refs(a.hf_repo).tags]:
            api.create_tag(a.hf_repo, tag=a.tag, tag_message=f"Qnexa-Eval {a.version}")
        print("tag:", a.tag)


if __name__ == "__main__":
    main()
